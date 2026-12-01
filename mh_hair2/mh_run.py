"""Stored hairstyles on MetaHuman heads: build once on the reference head, place on any head, render. chargen
mh_hair2, 2026-11-10. Runs inside Blender 5.2.3 (the array work is mh_store.py; the groom is mh_hair/mh_groom.py,
unchanged).

  BLENDER_USER_RESOURCES=<profile with the Poly Hammer converter> blender -b --factory-startup --offline-mode -t 6
      --python-exit-code 1 -P mh_hair2/mh_run.py -- --job build --char <reference character folder> --store-dir <dir>
      --styles a,b,c [--styles-file mh_hair2/styles2.json] --difflocks <pack dir> --body-dir <body_data>
      [--align-cache <json>] [--density 1.0]
  ... -P mh_hair2/mh_run.py -- --job place --char <character folder> --store-dir <dir> --out <dir>
      [--heads-file mh_hair2/heads.json] [--styles a,b,c] [--shots neutral_studio_judged,neutral_studio_close]
      [--bald] [--neutral-config] [--compare] [--mode field|frame] [--device GPU] [--res 1024] [--spp 128]
      [--no-render] [--tag NAME]
  ... -P mh_hair2/mh_run.py -- --job convert --char <reference character folder> --store-dir <dir>

build   imports the reference head once and, for every style, runs the full fit and groom of mh_hair/mh_groom.py on the
        BUILD scalp region (mh_store.BUILD_SCALP: the lowest hairline any head may ask for; no edge thinning, no baby
        hairs: both are per head), then the two build-time fixes of the first round's faults (mh_store.wobble_part on a
        detected parting, mh_store.soft_fringe in place of the bang trim's flat cut), binds every root to its scalp
        triangle, finds the points within `near` of the skin with their skin triangle (BVH), and writes
        <store-dir>/<style>.npz and <store-dir>/ref_head.npz (the reference head's vertices and frame).
place   imports one head, gives it lashes and brows (mh_hair, unchanged), and for the head's style (heads file) or
        for every style named: load the store file, trim it to this head's own hairline (mh_store.hairline_trim on the
        head's scalp region: parameters + irregular edge + thinning), place it by the heads' displacement
        (mh_store.place_points), grow baby hairs on the placed hairline, write curves with H1's material in the head's
        colour, tint the scalp from the placed roots (with a follicle-scale mottle: scalp_mottle), render the shots.
        The seconds of each step are in record_place_<head>.json ('timing'). --compare also runs the full per-head fit
        of the same style on this head (the same build code, no store) and writes the differences: nearest-point
        distances both ways next to their floor (one half of a groom against its other half), silhouette difference,
        contact and inside counts, lengths, floating and inside shares on the bust; renders the same shots with the
        full-fit hair (tags full_<style>__...); and does the same for the brow rule (mode 'frame', tags
        frame_<style>__...). --bald first renders the head as exported; --neutral-config ignores the heads file
        (style sheets on the reference head); --no-render places and measures only (timing passes).
convert rewrites store files that hold their anchors' triangles as vertex triplets with triangle rows (a third of the
        anchor bytes, and placement works from one frame per triangle).
Shots are expression_rig_framing as in mh_hair/mh_hair_render.py (judged, close, side, back, top; studio, hard).
Per-head parameters (heads file): style, fallback, colour (melanin, redness, grey_frac), scalp (hairline offsets, mm),
edge (irregular hairline), thin (crown / top / all), brows, baby, mottle, scalp_tint, shots, seed.
"""
import argparse
import json
import math
import os
import sys
import time
import traceback

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TRIAL = os.path.join(ROOT, 'mh_trial')
for _p in (HERE, os.path.join(ROOT, 'mh_hair'), os.path.join(TRIAL, 'blender'), TRIAL, os.path.join(TRIAL, 'ue'),
           os.path.join(ROOT, 'harness'), os.path.join(ROOT, 'photoreal'), os.path.join(ROOT, 'h1'),
           os.path.join(ROOT, 'h1c'), os.path.join(ROOT, 'hair')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bpy  # noqa: E402
import numpy as np  # noqa: E402

import envrender  # noqa: E402
import photostyle  # noqa: E402
import mh_head  # noqa: E402
import mh_render as R  # noqa: E402
import mh_manifest  # noqa: E402
import mh_topology as mt  # noqa: E402
import mh_lashes  # noqa: E402
import mh_brows  # noqa: E402
import mh_scalp  # noqa: E402
import mh_groom  # noqa: E402
import mh_strands  # noqa: E402
import mh_store as ms2  # noqa: E402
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
import groom as h1groom  # noqa: E402
import groom_coil as gc  # noqa: E402

JUDGED = {'kind': 'camera', 'focal_mm': 85.0, 'fstop': 5.6, 'aspect': '3:4', 'yaw': 20.0, 'pitch': 6.6, 'roll': 0.0,
          'face_frac': 0.36, 'offset_x': 0.0, 'face_y': 0.45, 'face_target': 0.146, 'look': 'AgX - Base Contrast',
          'flash': False}                                        # as mh_hair/mh_hair_render.py
CYCLES = {'bounces': [32, 4, 16, 32], 'clamp': [0.0, 10.0], 'adaptive_threshold': 0.01, 'transparent_max_bounces': 32}
EXPRESSIONS = {
    'neutral': {},
    'blink': {'CTRL_expressions_eyeBlinkL': 1.0, 'CTRL_expressions_eyeBlinkR': 1.0},
    'surprise': {'CTRL_expressions_browRaiseInL': 1.0, 'CTRL_expressions_browRaiseInR': 1.0,
                 'CTRL_expressions_browRaiseOuterL': 1.0, 'CTRL_expressions_browRaiseOuterR': 1.0,
                 'CTRL_expressions_eyeWidenL': 1.0, 'CTRL_expressions_eyeWidenR': 1.0, 'CTRL_expressions_jawOpen': 0.4},
    'angry': {'CTRL_expressions_browDownL': 1.0, 'CTRL_expressions_browDownR': 1.0,
              'CTRL_expressions_eyeSquintInnerL': 0.5, 'CTRL_expressions_eyeSquintInnerR': 0.5,
              'CTRL_expressions_mouthPressDL': 0.4, 'CTRL_expressions_mouthPressDR': 0.4,
              'CTRL_expressions_mouthPressUL': 0.4, 'CTRL_expressions_mouthPressUR': 0.4,
              'CTRL_expressions_noseWrinkleL': 0.4, 'CTRL_expressions_noseWrinkleR': 0.4},
}
NEAR = 0.006
OBJ_OF = {'main': mh_groom.OBJ, 'fly': mh_groom.OBJ_FLY, 'part': mh_groom.OBJ_PART, 'baby': mh_groom.OBJ_BABY}
SEED_OF = {'main': 0, 'fly': 29, 'part': 37, 'baby': 31}


def log(*a):
    print('[mh_hair2]', *a, flush=True)


def parse(args=None):
    ap = argparse.ArgumentParser(prog='mh_run.py')
    ap.add_argument('--job', required=True, choices=['build', 'place', 'convert'])
    ap.add_argument('--char', required=True)
    ap.add_argument('--store-dir', required=True)
    ap.add_argument('--out', default='')
    ap.add_argument('--styles-file', default=os.path.join(HERE, 'styles2.json'))
    ap.add_argument('--heads-file', default=os.path.join(HERE, 'heads.json'))
    ap.add_argument('--styles', default='')
    ap.add_argument('--difflocks', default='')
    ap.add_argument('--body-dir', default='')
    ap.add_argument('--align-cache', default='')
    ap.add_argument('--shots', default='')
    ap.add_argument('--compare', action='store_true')
    ap.add_argument('--mode', default='field', choices=['field', 'frame'])
    ap.add_argument('--device', default='GPU', choices=['GPU', 'CPU'])
    ap.add_argument('--res', type=int, default=1024)
    ap.add_argument('--spp', type=int, default=128)
    ap.add_argument('--threads', type=int, default=0)
    ap.add_argument('--density', type=float, default=1.0)
    ap.add_argument('--no-render', action='store_true')
    ap.add_argument('--qa-n', type=int, default=120000)
    ap.add_argument('--tag', default='')
    ap.add_argument('--bald', action='store_true', help='also render the head as exported (no brows, no hair) first')
    ap.add_argument('--neutral-config', action='store_true', help="ignore the heads file: every style in its own colour, "
                    'default hairline (style sheets on the reference head)')
    a = ap.parse_args(argv if args is None else args)
    a.styles = [x for x in a.styles.split(',') if x]
    a.shots = [x for x in a.shots.split(',') if x]
    return a


# ------------------------------------------------------------------------------------------------ head
def load_head(a, skin_over=None):
    mfst = mh_manifest.load(a.char)
    sk = (mfst.get('spec') or {}).get('skin', {})
    t0 = time.time()
    head = mh_head.load(mfst, dict({'roughness_mult': float(sk.get('roughness', 1.0))}, **(skin_over or {})), {}, shape_keys=True)
    t_imp = round(time.time() - t0, 1)
    head.pose({})
    bpy.context.view_layer.update()
    t0 = time.time()
    ctx = mh_groom.HeadContext(head.head, V=mh_head.eval_world_verts(head.head))
    if not ctx.topo.is_metahuman_head():
        raise RuntimeError(f'head mesh is not the MetaHuman LOD0 topology ({ctx.topo.nv} vertices, {ctx.topo.nf} faces)')
    return mfst, head, ctx, {'head_import_s': t_imp, 'context_s': round(time.time() - t0, 2)}


def vhash(V):
    import hashlib
    return hashlib.sha1(np.round(np.asarray(V, np.float64), 5).tobytes()).hexdigest()[:16]


def hair_params(style, density=1.0):
    hp = mh_groom.look_params(int(style.get('type', 1)), style.get('fibre_sample'))
    hp = mh_groom.merge(style.get('params') or {}, base=mh_groom.merge(hp))
    if density < 1.0:
        if hp['source'].get('kind') == 'difflocks':
            hp['density'] = float(hp.get('density', 1.0)) * density
        elif hp['source'].get('kind') == 'coil':
            hp.setdefault('coil', {})['decimate'] = float(hp.get('coil', {}).get('decimate', 1.0)) * density
        else:
            hp['density'] = density                              # mh_p1.groom_p1 reads the top-level density
        for k in ('part_fill',):
            if hp.get(k):
                hp[k]['n'] = max(10, int(hp[k]['n'] * max(density, 0.1)))
    return hp


# ------------------------------------------------------------------------------------------------ build
def surface_anchors(ctx, pts, near=NEAR, field=None):
    """Points within `near` of the outer skin, with the skin triangle under each (BVH nearest point)."""
    t0 = time.time()
    V, fr = ctx.V0, ctx.fr
    tree = ctx.tree('outer')
    pts = np.asarray(pts, np.float32)
    field = field or cg.HeadField(V[ctx.vouter_upper], fr['centre'])
    zlow = float(fr['ear_mid'][2]) + 0.02
    cand = np.zeros(len(pts), bool)
    for s in range(0, len(pts), 2000000):
        X = pts[s:s + 2000000].astype(np.float64)
        cand[s:s + len(X)] = (field.clearance(X) < near + 0.004) | (X[:, 2] < zlow)
    ids = np.nonzero(cand)[0]
    fn = tree.find_nearest
    Hi, Ht, Hq = [], [], []
    for c0 in range(0, len(ids), 250000):                         # hits go to arrays chunk by chunk: 14 M Python tuples are GBs
        sub = ids[c0:c0 + 250000]
        hi, ht, hq = [], [], []
        for i, co in zip(sub.tolist(), pts[sub].astype(np.float64).tolist()):
            loc, _nrm, fi, _d = fn(co, near)
            if loc is not None:
                hi.append(i)
                ht.append(fi)
                hq.append((loc.x, loc.y, loc.z))
        if hi:
            Hi.append(np.array(hi, np.int64))
            Ht.append(np.array(ht, np.int64))
            Hq.append(np.array(hq, np.float64))
    n_hit = int(sum(len(x) for x in Hi))
    rec = {'points': int(len(pts)), 'candidates': int(len(ids)), 'anchors': n_hit, 'near_mm': near * 1e3}
    if not n_hit:
        rec['seconds'] = round(time.time() - t0, 2)
        return None, rec
    A = ms2.anchors_from_hits(V, ctx.T, np.concatenate(Hi), np.concatenate(Ht), np.concatenate(Hq))
    A['loc'] = ms2.anchor_locals(V, A, pts)
    rec['seconds'] = round(time.time() - t0, 2)
    return A, rec


def build_groups(ctx, sc, key, style, a, eyes, align_fn, anchors=True):
    """One style fitted and groomed on this head (the full per-head path), as store groups. Returns (groups, meta)."""
    t_all = time.time()
    T = {}
    hp = hair_params(style, a.density)
    look_edge, look_baby = hp.get('edge'), hp.get('baby_hairs')
    hp['edge'], hp['baby_hairs'], hp['bang_trim'] = None, None, False
    kind = hp['source'].get('kind')
    seed = int(hp.get('seed', 0))
    V, fr = ctx.V0, ctx.fr
    post = {}
    baby_look = None
    counts = None
    if kind == 'difflocks':
        t = time.time()
        al = align_fn()
        T['fit_align_s'] = round(time.time() - t, 2) if not al.get('cached') else float(al.get('seconds') or 0.0)
        T['fit_align_cached'] = bool(al.get('cached'))
        t = time.time()
        g = mh_groom.groom_difflocks(ctx, hp, a.difflocks, al, sc, eyes=eyes)
        T['groom_s'] = round(time.time() - t, 2)
        P = np.asarray(g['P0'], np.float64)
        cut = np.asarray(g['cut'], bool).copy()
        t = time.time()
        part = ms2.find_part(P, fr) if style.get('part_wobble', True) else None
        post['part'] = None
        if part is not None:
            pw = dict(style.get('part') or {})
            x_old = P[:, 0, 0].copy()
            P, post['part'] = ms2.wobble_part(P, fr, part, seed=seed, **pw)
            # the bend moves strands sideways over a curved scalp: by its sagitta (up to a millimetre) they sink
            # into the skin on one side of the line and float on the other. Put the moved strands' roots back on
            # the scalp and push their points out of the head again (the groom's own snap and push).
            mv = np.abs(P[:, 0, 0] - x_old) > 1e-4
            if mv.any():
                Pm = np.ascontiguousarray(P[mv], np.float32)
                srec = dl.snap_roots(Pm, ctx.tree('scalp', T=sc['T']), max_dist=0.02, log=lambda *a_: None)
                fld_ = cg.HeadField(V[ctx.topo.outer], fr['centre'])
                prec = mh_groom.push_head(Pm, ctx.tree('outer'), fld_, float(hp.get('collision_offset_mm', 1.0)) * 1e-3,
                                          zmin=float(fr['chin'][2]) - 0.02)
                P[mv] = Pm.astype(np.float64)
                post['part']['resettle'] = {'strands': int(mv.sum()), 'root_shift_mm_p50_max': [srec.get('shift_median_mm'), srec.get('shift_max_mm')],
                                            'points_pushed': int(prec['roots'].get('points_moved', 0)) + int(prec['strand'].get('points_moved', 0))}
            if g.get('Q') is not None and len(g['Q']):
                Qw, _ = ms2.wobble_part(g['Q'], fr, part, seed=seed, **pw)
                Qw = np.ascontiguousarray(Qw, np.float32)
                dl.snap_roots(Qw, ctx.tree('outer'), offset=0.0003, log=lambda *a_: None)
                dl.push_out(Qw, ctx.tree('outer'), Qw.min((0, 1)) - 0.01, Qw.max((0, 1)) + 0.01, offset=0.0002, log=lambda *a_: None)
                g['Q'] = Qw.astype(np.float64)
        boxes = mh_groom.eye_boxes(ctx, eyes)
        ec0 = mh_groom.eye_cover_front(P, boxes)
        fmode = style.get('fringe', 'auto')
        post['fringe'] = {'mode': fmode, 'eye_cover_before': round(ec0, 4), 'applied': False}
        if fmode is True or (fmode == 'auto' and ec0 > float(style.get('fringe_limit', 0.15))):
            P, hit, frec = ms2.soft_fringe(P, fr, style.get('fringe_params'), seed)
            cut = cut & ~hit                                        # fringe ends taper (cut with the points of the scissors)
            post['fringe'].update(applied=True, eye_cover_after=round(mh_groom.eye_cover_front(P, boxes), 4), **frec)
            if g.get('F') is not None and len(g['F']):
                g['F'], _, _ = ms2.soft_fringe(g['F'], fr, style.get('fringe_params'), seed + 1)
        T['post_s'] = round(time.time() - t, 2)
        if look_baby:
            baby_look = dict(look_baby, kind='straight')
    elif kind == 'coil':
        e0 = dict(cg.DEFAULTS['edges'], **((hp.get('coil') or {}).get('edges') or {}))
        hp['coil'] = dict(hp.get('coil') or {}, edges=dict(e0, n=0))
        t = time.time()
        g = mh_groom.groom_coil(ctx, hp, sc)
        T['groom_s'] = round(time.time() - t, 2)
        P, cut, counts = g['P0'], np.asarray(g['cut'], bool), g.get('counts')
        if int(e0.get('n', 0)) > 0:
            baby_look = dict(e0, kind='coil')
    elif kind == 'p1':
        import mh_p1
        t = time.time()
        g = mh_p1.groom_p1(ctx, hp, sc)
        T['groom_s'] = round(time.time() - t, 2)
        P, cut, counts = g['P0'], np.asarray(g['cut'], bool), g.get('counts')
        baby_look = dict(cg.DEFAULTS['edges'], kind='coil')
    else:
        raise ValueError(f'{key}: source.kind {kind!r}')
    t = time.time()
    p = g['params']
    th = dict(mh_groom.DEFAULTS['thickness'], **(p.get('thickness') or {}))
    S = len(P)
    rs0 = np.asarray(g.get('rscale') if g.get('rscale') is not None else np.ones(S), np.float64)
    rad = h1groom.strand_radius(P, float(g['radius']) * rs0, cut, th)
    if counts is not None and int(np.min(counts)) < P.shape[1]:
        Pf = gc.subsample(np.ascontiguousarray(P, np.float32), counts)
        Rf = gc.subsample(np.ascontiguousarray(rad, np.float32)[..., None], counts)[:, 0]
        cnt = np.asarray(counts, np.int32)
    else:
        Pf = np.ascontiguousarray(P, np.float32).reshape(-1, 3)
        Rf = np.ascontiguousarray(rad, np.float32).ravel()
        cnt = np.full(S, P.shape[1], np.int32)
    bind = mt.bind_strands(np.asarray(P[:, :1], np.float64), V, sc['T'])
    rooted = np.asarray(g['rooted'], bool) if g.get('rooted') is not None else np.ones(S, bool)
    sets = {'main': (Pf, cnt, Rf, bind, cut, rooted)}
    for gk, name, r, thk in (('F', 'fly', float((p.get('flyaways') or {}).get('radius_scale', 1.0)) * float(g['radius']),
                              {'tip_ratio': th['tip_ratio'], 'taper_start': th['taper_start']}),
                             ('Q', 'part', float((p.get('part_fill') or {}).get('radius_um', 25)) * 1e-6,
                              {'tip_ratio': 0.4, 'taper_start': 0.6})):
        X = g.get(gk)
        if X is None or not len(X):
            continue
        X = np.asarray(X, np.float64)
        rr = h1groom.strand_radius(X, np.full(len(X), r), np.zeros(len(X), bool), thk)
        sets[name] = (np.ascontiguousarray(X, np.float32).reshape(-1, 3), np.full(len(X), X.shape[1], np.int32),
                      np.ascontiguousarray(rr, np.float32).ravel(), mt.bind_strands(X[:, :1], V, sc['T']),
                      np.zeros(len(X), bool), np.ones(len(X), bool))
    T['pack_s'] = round(time.time() - t, 2)
    groups, arec, n_sign = {}, {}, 1.0
    t = time.time()
    field = cg.HeadField(V[ctx.vouter_upper], fr['centre']) if anchors else None
    for name, (pf, c_, rf, b_, cut_, rooted_) in sets.items():
        A = None
        if anchors:
            A, arec[name] = surface_anchors(ctx, pf, NEAR, field)
            if name == 'main' and A is not None:
                n_sign = 1.0 if float(np.median(A['loc'][:, 2].astype(np.float32))) >= 0 else -1.0
        groups[name] = ms2.with_tix(ms2.make_group(pf, c_, rf, b_['tris'], b_['bary'], cut_, rooted_, A), ctx.T)
    T['anchors_s'] = round(time.time() - t, 2)
    T['total_s'] = round(time.time() - t_all, 2)
    Lm = None
    if counts is None:
        Lm = [round(1e3 * float(x), 1) for x in np.percentile(hf.arclen(np.asarray(P, np.float64))[:, -1], [10, 50, 90])]
    meta = {'style': key, 'spec': style, 'kind': kind, 'params': p, 'colour_look': p['colour'], 'thickness': th,
            'radius': float(g['radius']), 'edge_look': look_edge, 'baby_look': baby_look,
            'baby': g.get('baby') or ({'radius_um': float((look_baby or {}).get('radius_um', 15)),
                                       'conc_mul': float((look_baby or {}).get('conc_mul', 0.6))}),
            'seed': seed, 'n_sign': n_sign, 'near': NEAR, 'post': post, 'timing': T, 'anchors': arec,
            'strands': {k: int(len(v['counts'])) for k, v in groups.items()},
            'points': {k: int(len(v['pts'])) for k, v in groups.items()},
            'length_mm_p10_50_90': Lm,
            'lowest_point_rel_chin_mm': round(1e3 * float(Pf[:, 2].min() - fr['chin'][2]), 1),
            'record': g['record']}
    return groups, meta


def job_build(a):
    os.makedirs(a.store_dir, exist_ok=True)
    styles = json.load(open(a.styles_file))['styles']
    mfst, head, ctx, T0 = load_head(a)
    cid = mfst.get('id', 'head')
    eyes = head.frame[2]
    fr = ctx.fr
    t0 = time.time()
    sc = mh_groom.scalp_region(ctx, ms2.BUILD_SCALP)
    T0['scalp_region_s'] = round(time.time() - t0, 2)
    crown = hf.from_chart(np.array([math.pi]), np.array([math.radians(62.0)]), np.array([float(fr['radius'])]), fr['centre'])[0]
    ref_meta = {'id': cid, 'vertex_hash': vhash(ctx.V0), 'build_scalp': ms2.BUILD_SCALP, 'scalp': sc['record'],
                'frame': {k: (np.asarray(v, float).tolist() if hasattr(v, '__len__') else float(v)) for k, v in fr.items()},
                'crown': [float(x) for x in crown]}
    np.savez(os.path.join(a.store_dir, 'ref_head.npz'), V=ctx.V0.astype(np.float32), meta=np.array(json.dumps(ref_meta)))
    al_state = {}

    def align_fn():
        if 'al' not in al_state:
            al_state['al'] = mh_groom.align(ctx, a.body_dir, cache=a.align_cache or None)
        else:
            al_state['al'] = dict(al_state['al'], cached=True)
        return al_state['al']
    done = []
    for key in (a.styles or sorted(styles)):
        if key not in styles:
            log('unknown style', key)
            continue
        try:
            bad = mh_groom.check_rev5e(hair_params(styles[key]))
            if bad:
                raise ValueError('H1 rev. 5e: ' + '; '.join(bad))
            groups, meta = build_groups(ctx, sc, key, styles[key], a, eyes, align_fn)
            meta['ref'] = {'id': cid, 'vertex_hash': ref_meta['vertex_hash']}
            meta['head'] = T0
            nbytes = ms2.save(os.path.join(a.store_dir, f'{key}.npz'), groups, meta)
            json.dump({k: v for k, v in meta.items() if k != 'record'} | {'bytes': nbytes},
                      open(os.path.join(a.store_dir, f'{key}.json'), 'w'), indent=1, default=str)
            done.append(key)
            log('BUILT', key, meta['kind'], meta['strands'], meta['points'], f"{nbytes / 1e6:.0f} MB", meta['timing'])
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            log('BUILD_FAIL', key)
    print('@@MH_HAIR2_BUILD_DONE@@', cid, len(done), 'styles:', ','.join(done), flush=True)


def job_convert(a):
    """Store files written with per-anchor vertex triplets (a_tri) rewritten with triangle rows (a_tix)."""
    import glob
    mfst, head, ctx, _T0 = load_head(a)
    n = 0
    for path in sorted(glob.glob(os.path.join(a.store_dir, '*.npz'))):
        if os.path.basename(path) == 'ref_head.npz':
            continue
        t = time.time()
        groups, meta = ms2.load(path)
        if all('a_tix' in G for G in groups.values()):
            continue
        b0 = os.path.getsize(path)
        groups = {k: ms2.with_tix(G, ctx.T) for k, G in groups.items()}
        b1 = ms2.save(path, groups, {k: v for k, v in meta.items() if k not in ('format', 'groups')})
        jp = path[:-4] + '.json'
        if os.path.exists(jp):
            j = json.load(open(jp))
            j['bytes'] = b1
            json.dump(j, open(jp, 'w'), indent=1, default=str)
        n += 1
        log('CONVERTED', os.path.basename(path), f'{b0 / 1e6:.0f} -> {b1 / 1e6:.0f} MB', f'{time.time() - t:.1f} s')
    print('@@MH_HAIR2_CONVERT_DONE@@', n, 'files', flush=True)


# ------------------------------------------------------------------------------------------------ render stage
class Stage:
    """The render scene of mh_hair/mh_hair_render.py (same camera, lights, exposure rule, final quality)."""

    def __init__(self, head, a, out):
        self.head, self.a, self.out = head, a, out
        ctr, _span, eyes = head.frame
        self.ctr, self.eyes = ctr, eyes
        photostyle._FACE_GEOM = head.frame
        L = {k: (None if v is None else np.array(v)) for k, v in head.landmarks.items()}
        env = envrender._env_scene()
        for o in head.objects:
            if o.name not in env.collection.objects:
                env.collection.objects.link(o)
        r = env.render
        r.engine = 'CYCLES'
        r.resolution_percentage = 100
        r.film_transparent = False
        r.use_persistent_data = True
        c = env.cycles
        c.device = envrender.setup_cycles_device(a.device)
        c.use_adaptive_sampling = True
        c.samples = int(a.spp)
        c.use_denoising = True
        if a.threads:
            r.threads_mode, r.threads = 'FIXED', a.threads
        c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces = CYCLES['bounces']
        c.sample_clamp_direct, c.sample_clamp_indirect = CYCLES['clamp']
        c.adaptive_threshold = float(CYCLES['adaptive_threshold'])
        c.transparent_max_bounces = int(CYCLES['transparent_max_bounces'])
        self.env, self.spec = env, dict(JUDGED)
        self.pts = {'face_ctr': ctr, 'nose_tip': L.get('nose_tip')}
        self.alb = R.face_albedo(head.head, (head.info.get('skin') or {}).get('maps', {}), L)
        self.ev = 0.0
        self.rig = None
        self.info = {'device': c.device, 'gpu_kind': envrender._GPU_STATE.get('kind'), 'spp': int(c.samples)}

    def look(self):
        vs = self.env.view_settings
        vs.view_transform = 'AgX'
        try:
            vs.look = self.spec.get('look', 'None')
        except TypeError:
            vs.look = 'None'

    def set_rig(self, rig):
        if rig != self.rig:
            R.set_lights(self.env, self.ctr, ('studio', float(self.spec['yaw'])) if rig == 'studio' else ('side',), {})
            self.rig = rig

    def set_cam(self, framing):
        env, spec, a = self.env, self.spec, self.a
        if framing == 'close':
            _cam, dist = photostyle._camera(env, dict(spec, face_frac=round(2.0 * float(spec['face_frac']), 4)), a.res)
            env.camera.data.dof.use_dof = False
        elif framing in ('side', 'back', 'front', 'top'):
            yaw = {'side': 80.0, 'back': 180.0, 'front': 0.0, 'top': 0.0}[framing]
            s2 = dict(spec, yaw=yaw, pitch=38.0 if framing == 'top' else 3.0, face_frac=0.30, face_y=0.42)
            _cam, dist = photostyle._camera(env, s2, a.res)
            env.camera.data.dof.use_dof = False
        else:
            _cam, dist = photostyle._camera(env, spec, a.res)
        return dict(R.cam_info(env, env.camera, self.pts), dist_m=round(float(dist), 4))

    def meter(self):
        self.set_rig('studio')
        self.set_cam('judged')
        self.ev = R.meter(self.env, self.spec, float(self.spec['face_target']), self.out)
        self.look()
        return self.ev

    def render(self, tag, rig, framing):
        env, a = self.env, self.a
        r, c = env.render, env.cycles
        self.set_rig(rig)
        self.look()
        env.view_settings.exposure = self.ev
        ci = self.set_cam(framing)
        ims = r.image_settings
        ims.media_type, ims.file_format, ims.color_mode, ims.color_depth = 'IMAGE', 'PNG', 'RGB', '8'
        r.filepath = os.path.join(self.out, f'{tag}.png')
        c.samples, c.use_denoising = int(a.spp), True
        c.denoiser, c.denoising_input_passes, c.denoising_prefilter = 'OPENIMAGEDENOISE', 'RGB_ALBEDO_NORMAL', 'ACCURATE'
        if hasattr(c, 'denoising_use_gpu'):
            c.denoising_use_gpu = (c.device == 'GPU')
        t = time.time()
        bpy.ops.render.render(write_still=True, scene=env.name)
        return {'tag': tag, 'rig': rig, 'framing': framing, 'render_s': round(time.time() - t, 2),
                'ev': round(float(env.view_settings.exposure), 3), 'res': [r.resolution_x, r.resolution_y], 'camera': ci}


def scalp_mottle(head, params=None):
    """Task 3 (flat scalp colour in partings): the scalp tint factor is multiplied by a follicle-scale pattern, so the
    skin that shows between roots is dotted (dark at the follicles, paler between them) and blotchy at the centimetre
    scale instead of one flat colour: factor = w x (between + (1 - between) x dots) x (1 - blotch x noise).
    Works on the nodes mh_scalp.apply made (it keeps their name tag, so mh_scalp.remove takes these out too)."""
    q = dict({'cell_mm': 1.1, 'between': 0.5, 'blotch': 0.25, 'blotch_mm': 14.0}, **(params or {}))
    nt = head.skin_material.node_tree
    at, mx = nt.nodes.get(mh_scalp.TAG + 'w'), nt.nodes.get(mh_scalp.TAG + 'mix')
    if at is None or mx is None:
        return {'ok': False}
    geo = nt.nodes.new('ShaderNodeNewGeometry')
    geo.name = mh_scalp.TAG + 'geo'
    vor = nt.nodes.new('ShaderNodeTexVoronoi')
    vor.name = mh_scalp.TAG + 'vor'
    vor.feature, vor.distance = 'F1', 'EUCLIDEAN'
    vor.inputs['Scale'].default_value = 1.0 / (float(q['cell_mm']) * 1e-3)
    nt.links.new(geo.outputs['Position'], vor.inputs['Vector'])
    mr = nt.nodes.new('ShaderNodeMapRange')                        # distance to the follicle 0..0.45 cell -> 1..between
    mr.name = mh_scalp.TAG + 'dots'
    mr.inputs['From Min'].default_value, mr.inputs['From Max'].default_value = 0.08, 0.5
    mr.inputs['To Min'].default_value, mr.inputs['To Max'].default_value = 1.0, float(q['between'])
    nt.links.new(vor.outputs['Distance'], mr.inputs['Value'])
    nz = nt.nodes.new('ShaderNodeTexNoise')
    nz.name = mh_scalp.TAG + 'blotch'
    nz.inputs['Scale'].default_value = 1.0 / (float(q['blotch_mm']) * 1e-3)
    nz.inputs['Detail'].default_value = 2.0
    nt.links.new(geo.outputs['Position'], nz.inputs['Vector'])
    m1 = nt.nodes.new('ShaderNodeMath')                            # 1 - blotch x noise
    m1.name = mh_scalp.TAG + 'bl1'
    m1.operation = 'MULTIPLY_ADD'
    m1.inputs[1].default_value, m1.inputs[2].default_value = -float(q['blotch']), 1.0
    nt.links.new(nz.outputs[0], m1.inputs[0])
    m2 = nt.nodes.new('ShaderNodeMath')
    m2.name = mh_scalp.TAG + 'bl2'
    m2.operation = 'MULTIPLY'
    nt.links.new(mr.outputs[0], m2.inputs[0])
    nt.links.new(m1.outputs[0], m2.inputs[1])
    m3 = nt.nodes.new('ShaderNodeMath')
    m3.name = mh_scalp.TAG + 'fac'
    m3.operation = 'MULTIPLY'
    nt.links.new(at.outputs['Fac'], m3.inputs[0])
    nt.links.new(m2.outputs[0], m3.inputs[1])
    nt.links.new(m3.outputs[0], mx.inputs['Factor'])
    return {'ok': True, 'params': q}


# ------------------------------------------------------------------------------------------------ place
def qa_contact(ctx, pts, n=120000, seed=0):
    """Inside / contact shares of a point sample against the head's outer skin (BVH nearest face, outward normals)."""
    tree = ctx.tree('outer')
    rng = np.random.default_rng(seed)
    X = np.asarray(pts, np.float64)
    if len(X) > n:
        X = X[rng.choice(len(X), n, replace=False)]
    fn = tree.find_nearest
    h = np.full(len(X), np.nan)
    for i, co in enumerate(X.tolist()):
        loc, nrm, _fi, _d = fn(co, 0.03)
        if loc is not None:
            ln = max(nrm.length, 1e-12)
            h[i] = ((co[0] - loc.x) * nrm.x + (co[1] - loc.y) * nrm.y + (co[2] - loc.z) * nrm.z) / ln
    ok = np.isfinite(h)
    return {'sample': int(len(X)), 'inside_share': round(float((h[ok] < -1e-4).sum() / len(X)), 5),
            'inside_deeper_1mm_share': round(float((h[ok] < -1e-3).sum() / len(X)), 5),
            'deepest_mm': round(1e3 * float(-min(h[ok].min(), 0.0)), 2) if ok.any() else 0.0,
            'contact_within_2mm_share': round(float(((h[ok] >= -1e-4) & (h[ok] < 2e-3)).sum() / len(X)), 4),
            'within_6mm_share': round(float((np.abs(h[ok]) < 6e-3).sum() / len(X)), 4)}


def trimmed(groups, sc, cfg, ref_meta, use_ref_roots=True):
    """Every group trimmed to this head's hairline. Returns ({name: (group, rscale)}, record)."""
    out, rec = {}, {}
    c = ref_meta['crown']
    fr = ref_meta['frame']
    crown_ref = (np.asarray(c, np.float64), float(fr['x_mid']), float(fr['trichion'][1]), 0.0)
    for name, G in groups.items():
        roots = G['pts'][ms2.starts_of(G['counts'])]
        keep, rs, rec[name] = ms2.hairline_trim(G, roots, sc['edge_dist'], cfg, crown_ref, group=name)
        out[name] = (ms2.subset(G, keep), rs[keep])
    return out, rec


def baby_for(ctx, sc, roots, meta, cfg, seed):
    bl = meta.get('baby_look')
    n_mul = float((cfg.get('baby') or {}).get('n_mul', 1.0))
    if not bl or n_mul <= 0 or len(roots) < 200:
        return None, None
    P0 = np.asarray(roots, np.float64)[:, None, :]
    if bl.get('kind') == 'coil':
        B, brec = mh_groom.baby_hairs(ctx, sc, P0, {'n': int(int(bl.get('n', 300)) * n_mul), 'length_mm': bl.get('length_mm', [2.0, 7.0]),
                                                    'band_mm': bl.get('band_mm', 4.0), 'curl': 0.15,
                                                    'sector_deg': bl.get('sector_deg', 75), 'above_mm': bl.get('above_mm', 3.0)},
                                      seed, coil={'radius_mm': bl.get('radius_mm', 0.25), 'pitch_mm': bl.get('pitch_mm', 0.6)})
    else:
        B, brec = mh_groom.baby_hairs(ctx, sc, P0, dict(bl, n=int(int(bl.get('n', 600)) * n_mul)), seed)
    return B, brec


def write_hair(env, placed, colour, seed, baby_conc=0.6):
    objs, rec = {}, {}
    for name in ('main', 'fly', 'part', 'baby'):
        if name not in placed or not len(placed[name]['counts']):
            mh_strands.remove(OBJ_OF[name])
            continue
        d = placed[name]
        pig = h1groom.strand_pigment(len(d['counts']), colour, seed + SEED_OF[name])
        c = pig['c'] if name != 'baby' else np.minimum(pig['c'] * baby_conc, h1groom.C_MAX)
        o = mh_strands.make_curves(OBJ_OF[name], flat=(d['pts'], d['rad']), counts=d['counts'], c=c, scene=env)
        h1groom.hair_material_h1(o, colour, OBJ_OF[name] + '_mat', pig['redness'])
        objs[name] = o
        rec[name] = {'strands': int(len(d['counts'])), 'points': int(len(d['pts']))}
        if name == 'main':
            rec['pigment'] = pig['record']
    return objs, rec


def pose_hair(ctx, objs, placed, V1):
    for name, o in objs.items():
        d = placed[name]
        sh = ms2.surf(V1, d['r_tri'], d['r_bary']) - ms2.surf(ctx.V0, d['r_tri'], d['r_bary'])
        mh_strands.set_positions(o, d['pts'] + np.repeat(sh, d['counts'], axis=0))


def lengths_flat(pts, counts):
    st = ms2.starts_of(counts)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cs = np.concatenate([[0.0], np.cumsum(seg, dtype=np.float64)])
    counts = np.asarray(counts, np.int64)
    return cs[st + counts - 1] - cs[st]


def job_place(a):
    os.makedirs(a.out, exist_ok=True)
    styles = json.load(open(a.styles_file))['styles']
    heads = json.load(open(a.heads_file)) if os.path.exists(a.heads_file) else {'heads': {}}
    t_all = time.time()
    cid0 = os.path.basename(os.path.normpath(a.char))
    cfg = dict((heads.get('heads') or {}).get(cid0) or {})
    if a.neutral_config:
        cfg = {'seed': 0}
    mfst, head, ctx, T0 = load_head(a, cfg.get('skin'))
    cid = mfst.get('id', cid0)
    eyes = head.frame[2]
    with np.load(os.path.join(a.store_dir, 'ref_head.npz'), allow_pickle=False) as z:
        V_ref = z['V']
        ref_meta = json.loads(str(z['meta']))
    rec = {'id': cid, 'job': 'place', 'args': dict(vars(a)), 'config': cfg, 'head': T0, 'styles': {}, 'renders': [],
           'reference': {'id': ref_meta['id'], 'vertex_hash': ref_meta['vertex_hash']},
           'same_head_as_reference': vhash(ctx.V0) == ref_meta['vertex_hash']}
    name = 'record_place_' + cid + (('_' + a.tag) if a.tag else '') + '.json'

    def save():
        json.dump(rec, open(os.path.join(a.out, name), 'w'), indent=1, default=str)

    keys = a.styles or ([cfg['style']] if cfg.get('style') else [])
    if not a.styles and keys and not os.path.exists(os.path.join(a.store_dir, f'{keys[0]}.npz')) and cfg.get('fallback'):
        rec['fallback_used'] = {'wanted': keys[0], 'used': cfg['fallback']}
        keys = [cfg['fallback']]
    if not keys:
        raise SystemExit(f'{cid}: no style (heads file or --styles)')
    stage = None
    if not a.no_render:
        t0 = time.time()
        stage = Stage(head, a, a.out)
        rec['cycles'] = stage.info
        stage.meter()
        rec['ev'] = round(float(stage.ev), 3)
        T0['stage_meter_s'] = round(time.time() - t0, 2)
        if a.bald:
            for fr_ in ('judged', 'close'):
                r_ = stage.render(f'bald__neutral_studio_{fr_}', 'studio', fr_)
                r_.update(style=None, first_after_build=fr_ == 'judged', expression='neutral')
                rec['renders'].append(r_)
    env = stage.env if stage else bpy.context.scene
    # lashes and brows (mh_hair, unchanged)
    t0 = time.time()
    _m, linfo = mh_lashes.apply(head, cfg.get('lashes'), maps=mfst.get('maps', {}))
    T0['lashes_s'] = round(time.time() - t0, 2)
    rec['lashes'] = {k: linfo.get(k) for k in ('ok', 'coverage_channel')}
    brow_state = {}

    def brows_for(colour):
        t = time.time()
        if brow_state.get('obj') is not None:
            mh_strands.remove(mh_brows.OBJ)
            mh_scalp.remove(head, tag='mh_brow_')
        bc = {'melanin': min(0.995, float(colour.get('melanin', 0.9)) + 0.05), 'redness': float(colour.get('redness', 0.25)),
              'grey_frac': 0.75 * float(colour.get('grey_frac', 0.0))}     # brows grey later than the scalp hair
        bp = mh_groom.merge(cfg.get('brows') or {}, base={'colour': bc, 'seed': int(cfg.get('seed', 0))})
        obj, bind, info = mh_brows.build(ctx.topo, ctx.V0, bp, scene=env)
        bpm = mh_brows._merge(bp)
        if bpm.get('skin_tint') and float(bpm['skin_tint'].get('strength', 0)) > 0:
            P0 = mt.pose_strands(bind, ctx.V0)
            w, _wrec = mh_brows.skin_weights(ctx.topo, ctx.V0, P0[:, 0], bpm['skin_tint'])
            mh_scalp.apply(head, w, mh_strands.fibre_rgb(bpm['colour']), bpm['skin_tint'], attr='mh_brow_w', tag='mh_brow_')
        brow_state.update(obj=obj, bind=bind)
        return {'seconds': round(time.time() - t, 2), 'hairs': info.get('hairs') or info.get('strands')}

    sc_cache = {}

    def scalp_for(params):
        k = json.dumps(params, sort_keys=True)
        if k not in sc_cache:
            sc_cache[k] = mh_groom.scalp_region(ctx, params)
        return sc_cache[k]

    al_state = {}

    def align_fn():
        if 'al' not in al_state:
            al_state['al'] = mh_groom.align(ctx, a.body_dir, cache=a.align_cache or None)
        else:
            al_state['al'] = dict(al_state['al'], cached=True)
        return al_state['al']

    shots_default = cfg.get('shots') or ['neutral_studio_judged', 'neutral_studio_close']
    shots = a.shots or shots_default
    state = {'pose': 'neutral'}

    def do_shots(prefix, objs, placed, srec):
        if stage is None:
            return
        first = True
        for sh in shots:
            e, rig, fr_ = sh.split('_')
            if e != state['pose']:
                head.pose(EXPRESSIONS[e])
                bpy.context.view_layer.update()
                V1 = mh_head.eval_world_verts(head.head) if e != 'neutral' else ctx.V0
                if brow_state.get('obj') is not None:
                    mh_brows.update(brow_state['obj'], brow_state['bind'], V1)
                pose_hair(ctx, objs, placed, V1)
                state['pose'] = e
            r_ = stage.render(f'{prefix}__{sh}', rig, fr_)
            r_.update(style=srec['style'], first_after_build=first, expression=e)
            first = False
            rec['renders'].append(r_)
            log(cid, r_['tag'], f"{r_['render_s']:.1f} s")
            save()
        if state['pose'] != 'neutral':
            head.pose({})
            bpy.context.view_layer.update()
            if brow_state.get('obj') is not None:
                mh_brows.update(brow_state['obj'], brow_state['bind'], ctx.V0)
            state['pose'] = 'neutral'

    def finish(sets, meta, sc, colour, seed, srec, Tk):
        """sets = {name: (group on THIS head (pts already placed), rscale)} -> baby hairs, curves, tint."""
        if (cfg.get('scalp_tint') or {}).get('part_tone') is not None:   # prep3 flag (default off): a bad value fails
            import mh_part_tone as mpt                                   # here, before any strand is written
            mpt.parse(cfg['scalp_tint']['part_tone'])
        placed = {}
        for nm, (G, rs) in sets.items():
            placed[nm] = {'pts': G['pts'], 'rad': G['rad'] * np.repeat(rs.astype(np.float32), G['counts']), 'counts': G['counts'],
                          'r_tri': G['r_tri'], 'r_bary': G['r_bary']}
        t = time.time()
        main = placed['main']
        roots = main['pts'][ms2.starts_of(main['counts'])][sets['main'][0]['rooted']]
        B, brec = baby_for(ctx, sc, roots, meta, cfg, seed)
        if B is not None and len(B):
            bb = meta.get('baby') or {}
            rr = h1groom.strand_radius(B, np.full(len(B), float(bb.get('radius_um', 15)) * 1e-6), np.zeros(len(B), bool),
                                       {'tip_ratio': 0.3, 'taper_start': 0.5})
            b_ = mt.bind_strands(B[:, :1], ctx.V0, sc['T'])
            placed['baby'] = {'pts': np.ascontiguousarray(B, np.float32).reshape(-1, 3), 'rad': np.ascontiguousarray(rr, np.float32).ravel(),
                              'counts': np.full(len(B), B.shape[1], np.int32), 'r_tri': b_['tris'], 'r_bary': b_['bary']}
            srec['baby'] = {k: v for k, v in (brec or {}).items() if k in ('n', 'snap')}
        Tk['baby_s'] = round(time.time() - t, 2)
        t = time.time()
        objs, wrec = write_hair(env, placed, colour, seed, float((meta.get('baby') or {}).get('conc_mul', 0.6)))
        Tk['write_s'] = round(time.time() - t, 2)
        srec['written'] = wrec
        t = time.time()
        tp = {**mh_groom.DEFAULTS['scalp_tint'], **(meta['params'].get('scalp_tint') or {}), **(cfg.get('scalp_tint') or {})}
        pt, part0 = None, None
        if tp.get('part_tone') is not None:        # prep3 grey-parting tone (default off: mh_part_tone is never imported)
            import mh_part_tone as mpt
            pt, part0 = mpt.resolve(tp['part_tone'], float(colour.get('grey_frac', 0.0))), tp.get('part', 1.0)   # None below grey 0.3
        tp['strength'] = float(tp['strength']) * (1.0 - 0.8 * float(colour.get('grey_frac', 0.0)))
        tp['part'] = float(tp.get('part', 1.0)) * (1.0 - 0.8 * float(colour.get('grey_frac', 0.0)))
        rt = sets['main'][0]['rooted']
        if pt is None:
            w, wrec2 = ms2.tint_weights(ctx.topo.nv, ctx.T, ctx.V0, main['r_tri'][rt], main['r_bary'][rt], sc['edge_dist'], sc['verts'], tp)
            arec = mh_scalp.apply(head, w, mh_strands.fibre_rgb(colour), tp)
        else:
            w, share, w_old, wrec2 = mpt.split_weights(ms2.tint_weights, (ctx.topo.nv, ctx.T, ctx.V0, main['r_tri'][rt], main['r_bary'][rt],
                                                                           sc['edge_dist'], sc['verts']), tp, pt, part0)
            arec = mh_scalp.apply(head, w, mh_strands.fibre_rgb(colour), tp, part_share=share, part_rgb=pt['rgb'], spec_w=w_old)
        mrec = scalp_mottle(head, {**((styles.get(srec.get('style')) or {}).get('mottle') or {}), **(cfg.get('mottle') or {})}) if arec.get('ok') else {'ok': False}
        Tk['tint_s'] = round(time.time() - t, 2)
        srec['tint'] = dict(wrec2, material=arec, mottle=mrec)
        return placed, objs

    brows_colour = None
    for key in keys:
        style = styles.get(key) or {}
        path = os.path.join(a.store_dir, f'{key}.npz')
        if not os.path.exists(path):
            log('no store file for', key)
            continue
        srec = {'style': key}
        rec['styles'][key] = srec
        Tk = {}
        t_style = time.time()
        t = time.time()
        groups, meta = ms2.load(path)
        Tk['load_s'] = round(time.time() - t, 3)
        if meta['ref']['vertex_hash'] != ref_meta['vertex_hash']:
            raise RuntimeError(f'{key}: built on another reference head')
        colour = {**meta['colour_look'], **(((style.get('params') or {}).get('colour')) or {}), **(cfg.get('colour') or {})}
        seed = int(meta['seed']) + 1000 * int(cfg.get('seed', 0))
        t = time.time()
        hl = {**ms2.HEAD_DEFAULTS['scalp'], **(style.get('scalp') or {}), **(cfg.get('scalp') or {})}
        sc = scalp_for(hl)
        Tk['scalp_region_s'] = round(time.time() - t, 3)
        t = time.time()
        tcfg = {'scalp': hl, 'edge': {**(style.get('edge') or {}), **(cfg.get('edge') or {})}, 'thin': cfg.get('thin') or {},
                'seed': int(cfg.get('seed', 0))}
        groups = {k_: ms2.with_tix(G_, ctx.T) for k_, G_ in groups.items()}      # no-op for files built with a_tix
        sets, trec = trimmed(groups, sc, tcfg, ref_meta)
        Tk['trim_s'] = round(time.time() - t, 3)
        srec['trim'] = trec
        t = time.time()
        allp = [G['pts'] for G, _ in sets.values() if len(G['pts'])]
        lo = np.min([p.min(0) for p in allp], 0)
        hi = np.max([p.max(0) for p in allp], 0)
        pp = {**ms2.PLACE_DEFAULTS, **(cfg.get('place') or {}), 'mode': a.mode}
        field = ms2.Field(V_ref, ctx.V0, lo, hi, cell=pp['cell_mm'] * 1e-3, anchor_cell=pp['anchor_cell_mm'] * 1e-3,
                          eps=pp['eps_mm'] * 1e-3, mask=ctx.topo.outer) if a.mode == 'field' else None
        Tk['field_s'] = round(time.time() - t, 3)
        srec['field'] = field.record() if field is not None else None
        t = time.time()
        srec['place'] = {}
        ref_main = sets['main'][0]                               # the trimmed style still on the reference head
        for nm in list(sets):
            G, rs = sets[nm]
            pts_t, prec = ms2.place_points(G, V_ref, ctx.V0, field, float(meta['n_sign']), float(meta['near']), pp, T=ctx.T)
            sets[nm] = (dict(G, pts=pts_t), rs)
            srec['place'][nm] = prec
        Tk['place_s'] = round(time.time() - t, 3)
        if brows_colour != json.dumps(colour, sort_keys=True):
            srec['brows'] = brows_for(colour)
            brows_colour = json.dumps(colour, sort_keys=True)
        placed, objs = finish(sets, meta, sc, colour, seed, srec, Tk)
        Tk['hair_total_s'] = round(sum(v for k, v in Tk.items() if k.endswith('_s')), 3)
        Tk['wall_s'] = round(time.time() - t_style, 2)
        srec['timing'] = Tk
        main = placed['main']
        Lf = lengths_flat(main['pts'], main['counts'])
        srec.update(kind=meta['kind'], colour=colour, strands=int(len(main['counts'])), points=int(len(main['pts'])),
                    length_mm_p10_50_90=[round(1e3 * float(x), 1) for x in np.percentile(Lf, [10, 50, 90])],
                    lowest_point_rel_chin_mm=round(1e3 * float(main['pts'][:, 2].min() - ctx.fr['chin'][2]), 1),
                    build_timing=meta.get('timing'), store_mb=round(os.path.getsize(path) / 1e6, 1))
        log(cid, key, 'placed', srec['strands'], 'strands', srec['points'], 'points', Tk)
        save()
        t = time.time()
        srec['qa'] = qa_contact(ctx, main['pts'], a.qa_n)
        srec['qa']['seconds'] = round(time.time() - t, 2)
        save()
        do_shots(f'{key}', objs, placed, srec)
        if a.compare:
            # the full per-head fit of the same style on this head (same build code, this head's own alignment)
            try:
                t = time.time()
                sc_b = scalp_for(dict(ms2.BUILD_SCALP))
                gf, mf = build_groups(ctx, sc_b, key, style, a, eyes, align_fn, anchors=False)
                full_s = round(time.time() - t, 2)
                sets_f, trec_f = trimmed(gf, sc, tcfg, ref_meta)
                Tf = {}
                for nm in OBJ_OF:
                    mh_strands.remove(OBJ_OF[nm])
                placed_f, objs_f = finish(sets_f, mf, sc, colour, seed, {'style': key}, Tf)
                A, Bp = main['pts'], placed_f['main']['pts']
                Lg = lengths_flat(Bp, placed_f['main']['counts'])
                cmp_ = {'full_fit_s': full_s, 'full_fit_timing': mf['timing'], 'stored_s': Tk['hair_total_s'],
                        'strands': [int(len(main['counts'])), int(len(placed_f['main']['counts']))],
                        'points': [int(len(A)), int(len(Bp))],
                        'length_mm_p10_50_90': [srec['length_mm_p10_50_90'], [round(1e3 * float(x), 1) for x in np.percentile(Lg, [10, 50, 90])]],
                        'lowest_point_rel_chin_mm': [srec['lowest_point_rel_chin_mm'], round(1e3 * float(Bp[:, 2].min() - ctx.fr['chin'][2]), 1)],
                        'chamfer_stored_vs_full': ms2.chamfer(A, Bp, n=25000), 'shell_stored_vs_full': ms2.shell_diff(A, Bp, ctx.fr['centre']),
                        # the same measure at half density, next to its floor: one half of a groom against its other half
                        'chamfer_half_stored_vs_half_full': ms2.chamfer(ms2.halves(A, main['counts'])[0], ms2.halves(Bp, placed_f['main']['counts'])[0], n=15000, m=90000, chunk=512),
                        'chamfer_floor_half_stored_vs_other_half': ms2.chamfer(*ms2.halves(A, main['counts']), n=15000, m=90000, chunk=512),
                        'chamfer_floor_half_full_vs_other_half': ms2.chamfer(*ms2.halves(Bp, placed_f['main']['counts']), n=15000, m=90000, chunk=512),
                        'roots_chamfer': ms2.chamfer(A[ms2.starts_of(main['counts'])], Bp[ms2.starts_of(placed_f['main']['counts'])], n=20000),
                        'qa_stored': srec['qa'], 'qa_full': qa_contact(ctx, Bp, a.qa_n)}
                if meta['kind'] == 'difflocks':
                    prof, _ = mh_groom.body_profile(ctx)
                    zc = float(ctx.fr['chin'][2])
                    for tag_, X, cn in (('stored', A, main['counts']), ('full', Bp, placed_f['main']['counts'])):
                        K = int(cn[0])
                        Xs = np.asarray(X, np.float64).reshape(-1, K, 3)[::max(1, len(cn) // 4000)]
                        fl, _f = hf.qa_floating(Xs, prof, zc + 0.005)
                        dep = prof.inside_depth(Xs[:, 2:])[0]
                        cmp_[f'bust_{tag_}'] = {'floating_share': round(float(fl), 4), 'inside_body_share': round(float((dep > 0.001).mean()), 5)}
                srec['compare'] = cmp_
                log(cid, key, 'COMPARE', json.dumps({k: cmp_[k] for k in ('full_fit_s', 'stored_s', 'chamfer_stored_vs_full', 'shell_stored_vs_full')}))
                save()
                do_shots(f'full_{key}', objs_f, placed_f, srec)
                if a.mode == 'field':
                    # the literal brow rule (every strand rigid in its root triangle's frame), for the record
                    t = time.time()
                    pts_fr, _ = ms2.place_points(ref_main, V_ref, ctx.V0, None, float(meta['n_sign']), float(meta['near']), {**pp, 'mode': 'frame'})
                    cmp_['frame_mode'] = {'place_s': round(time.time() - t, 2), 'chamfer_frame_vs_full': ms2.chamfer(pts_fr, Bp, n=25000),
                                          'chamfer_half_frame_vs_half_full': ms2.chamfer(ms2.halves(pts_fr, ref_main['counts'])[0], ms2.halves(Bp, placed_f['main']['counts'])[0], n=15000, m=90000, chunk=512),
                                          'point_move_frame_vs_field_mm_p50_p95_max': [round(1e3 * float(x), 2) for x in np.percentile(np.linalg.norm(pts_fr - A, axis=1)[::7], [50, 95, 100])],
                                          'shell_frame_vs_full': ms2.shell_diff(pts_fr, Bp, ctx.fr['centre']),
                                          'chamfer_frame_vs_field': ms2.chamfer(pts_fr, A, n=25000), 'qa_frame': qa_contact(ctx, pts_fr, a.qa_n)}
                    save()
                    placed_fr, objs_fr = finish({'main': (dict(ref_main, pts=pts_fr), sets['main'][1])}, meta, sc, colour, seed, {'style': key}, {})
                    do_shots(f'frame_{key}', objs_fr, placed_fr, srec)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                srec['compare'] = {'error': traceback.format_exc()[-800:]}
        for nm in OBJ_OF:
            mh_strands.remove(OBJ_OF[nm])
        mh_scalp.remove(head)
        save()
    rec['total_s'] = round(time.time() - t_all, 1)
    save()
    print('@@MH_HAIR2_PLACE_DONE@@', cid, len(rec['styles']), 'styles', len(rec['renders']), 'renders', rec['total_s'], 's', flush=True)


if __name__ == '__main__':
    try:
        a_ = parse()
        {'build': job_build, 'place': job_place, 'convert': job_convert}[a_.job](a_)
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print('@@MH_HAIR2_FAIL@@', flush=True)
        sys.exit(1)
