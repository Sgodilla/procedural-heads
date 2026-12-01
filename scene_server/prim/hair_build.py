"""The hair and brows parts' Blender side (R3b). chargen scene_server/prim; runs in the scene worker.

build_hair(scene, spec): mhc_tools._stable_hair_place's steps on the worker's current face (hairlib: load the stored
style, place_hair on the head's neutral world rest, write the curves). build_brows(scene, spec): mh_brows.build on the
same rest. Neither touches the skin material: each keeps what the skin chain needs for its tint (weights, colour,
parameters) in scene.hair_tint / scene.brow_tint, and local_tints() hands them to the chain as looks.TintRecords
keyed on the hair and brows keys the skin spec carries ('up'), so the chain writes the scalp and brow tints at every
rebuild exactly as it would from wired records.

The licence lane is the spec's ('own': hairlib's box_load, every licence check on every load; 'all': the laptop's
local loader). The store folder is $CHARGEN_HAIR_STORE or hairlib.catalogue.STORE.
"""
import importlib
import importlib.util
import json
import os
import sys
import time
import types

import numpy as np

from . import hair as HR
from . import looks as LK

HERE = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(HERE)
ROOT = os.path.dirname(SS)
LOADER = os.path.join(SS, 'hairlib', 'loader.py')
HEAD = 'head_lod0_mesh'
_MODS = {}


def mods():
    """hairlib's modules through its one loader (module identity 'scene_server.hairlib')."""
    if 'H' not in _MODS:
        ld = sys.modules.get('scene_server_hairlib_loader')
        if ld is None:
            spec = importlib.util.spec_from_file_location('scene_server_hairlib_loader', LOADER)
            ld = importlib.util.module_from_spec(spec)
            sys.modules['scene_server_hairlib_loader'] = ld
            spec.loader.exec_module(ld)
        ld.load()
        _MODS['H'] = types.SimpleNamespace(**{n: importlib.import_module('scene_server.hairlib.' + n)
                                              for n in ('catalogue', 'hair', 'bwrite', 'topology', 'pigment',
                                                        'place')})
    return _MODS['H']


def store_dir():
    return os.environ.get(HR.STORE_ENV) or mods().catalogue.STORE


def _rest(scene):
    """The head's neutral world rest (float64 [nv, 3]): refresh_head's neutral_co."""
    return np.asarray(scene.head.neutral_co[HEAD], np.float64)


def _memo(scene):
    m = getattr(scene, 'hair_memo', None)
    if m is None:
        m = scene.hair_memo = {}
    return m


def remove_hair():
    H = mods()
    for name in H.bwrite.OBJ_OF.values():
        H.bwrite.remove(name)


PART_TINT_ENV = 'CHARGEN_HAIR_PART_TINT'
P1_PART_TINT = 0.7


def scalp_tint(ent, meta, key=None):
    """The style's scalp tint parameters. R3b: the twists and braids (kind 'p1') store part 0.0, which leaves
    the partings between the boxes as bare, bright skin (a grid on top of the head); they get the scalp shade there
    too, at P1_PART_TINT ($CHARGEN_HAIR_PART_TINT overrides it, for tests)."""
    st = dict(ent['scalp_tint'])
    if meta.get('kind') == 'p1' and float(st.get('part', 1.0)) == 0.0:
        st['part'] = float(os.environ.get(PART_TINT_ENV) or P1_PART_TINT)
    return st


# R3b: the stored styles hold up to 16 million strand points (the coil styles: 25 points per turn). One head
# then took over 10 GiB of memory and minutes per picture. A group over MAX_POINTS keeps every k-th point of each
# strand (and each strand's last point), k as small as brings it under MAX_POINTS, but never so large that the kept
# points turn by more than THIN_P50_DEG at the median or THIN_P90_DEG at the 90th percentile (measured on a fixed sample
# of strands: a coil keeps 7 or more points per turn). $CHARGEN_HAIR_MAX_POINTS overrides MAX_POINTS (0: no thinning).
MAX_POINTS = 4500000
MAX_POINTS_ENV = 'CHARGEN_HAIR_MAX_POINTS'
THIN_K_MAX, THIN_P50_DEG, THIN_P90_DEG, THIN_SAMPLE = 4, 50.0, 80.0, 300


def _keep_mask(counts, k):
    counts = np.asarray(counts, np.int64)
    starts = np.cumsum(counts) - counts
    j = np.arange(int(counts.sum()), dtype=np.int64) - np.repeat(starts, counts)
    return (j % k == 0) | (j == np.repeat(counts - 1, counts))


def _turn_deg(pts, counts, k):
    """(median, 90th percentile) of the angle between successive kept segments, on a fixed sample of strands."""
    counts = np.asarray(counts, np.int64)
    starts = np.cumsum(counts) - counts
    pick = np.random.default_rng(0).choice(len(counts), min(THIN_SAMPLE, len(counts)), replace=False)
    out = []
    for s in pick:
        P = np.asarray(pts[starts[s]:starts[s] + counts[s]], np.float64)
        idx = np.unique(np.r_[np.arange(0, len(P), k), len(P) - 1])
        if len(idx) < 3:
            continue
        d = np.diff(P[idx], axis=0)
        n = np.linalg.norm(d, axis=1)
        ok = (n[:-1] > 1e-9) & (n[1:] > 1e-9)
        c = (d[:-1] * d[1:]).sum(1)[ok] / (n[:-1] * n[1:])[ok]
        out.append(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))
    if not out:
        return 0.0, 0.0
    a = np.concatenate(out)
    return float(np.median(a)), float(np.percentile(a, 90))


def thin_group(G, cap):
    """(group, k): the group with every k-th point of each strand (module note above); anchors follow."""
    n = len(G['pts'])
    if not cap or n <= cap or not len(G['counts']):
        return G, 1
    want = min(THIN_K_MAX, -(-n // int(cap)))
    k = 1
    for kk in range(2, want + 1):
        p50, p90 = _turn_deg(G['pts'], G['counts'], kk)
        if p50 > THIN_P50_DEG or p90 > THIN_P90_DEG:
            break
        k = kk
    if k == 1:
        return G, 1
    pm = _keep_mask(G['counts'], k)
    counts = np.asarray(G['counts'], np.int64)
    starts = np.cumsum(counts) - counts
    am = pm[G['a_idx']]
    new_id = np.cumsum(pm, dtype=np.int64) - 1
    out = dict(G)
    out.update(pts=np.ascontiguousarray(G['pts'][pm]), rad=np.ascontiguousarray(G['rad'][pm]),
               counts=np.add.reduceat(pm.astype(np.int32), starts).astype(np.int32),
               a_idx=new_id[G['a_idx'][am]].astype(np.int32), a_bary=G['a_bary'][am], a_loc=G['a_loc'][am])
    for key in ('a_tri', 'a_tix'):
        if key in G:
            out[key] = G[key][am]
    return out, k


def thin_style(sgroups):
    """The stored style with its heavy groups thinned: ({group: arrays}, {group: k})."""
    env = os.environ.get(MAX_POINTS_ENV)
    cap = MAX_POINTS if env in (None, '') else int(env)
    out, ks = {}, {}
    for g, G in sgroups.items():
        out[g], ks[g] = thin_group(G, cap)
    return out, ks


def worker_rss_gib():
    """(resident now, peak) of this process in GiB, from /proc (None, None where there is none)."""
    try:
        with open('/proc/self/status') as f:
            st = dict(ln.split(':', 1) for ln in f if ':' in ln)
        return (round(int(st['VmRSS'].split()[0]) / 1048576, 2), round(int(st['VmHWM'].split()[0]) / 1048576, 2))
    except (OSError, KeyError, ValueError):
        return None, None


def build_hair(scene, spec):
    """Place spec['style'] (None: no hair) on the current face. Returns the build record."""
    H = mods()
    t_all = time.time()
    scene.hair_tint = None
    key = spec['style']
    if key is None:
        remove_hair()
        return {'style': None, 'seconds': round(time.time() - t_all, 3)}
    store = store_dir()
    M = _memo(scene)
    T = {}
    with open(HR.STYLES_JSON) as f:
        styles = json.load(f)['styles']
    sty = styles.get(key) or {}
    with open(os.path.join(store, f'{key}.json')) as f:           # the style's sidecar (no file hash: see below)
        ent = H.catalogue.style_entry(json.load(f), sty, None)
    if spec['lane'] == 'own' and ent['lane'] != 'BOX':
        raise ValueError(f'hair style {key!r} is not one of the own lane')
    if 'ref' not in M:
        with np.load(os.path.join(store, 'ref_head.npz'), allow_pickle=False) as z:
            M['ref'] = (np.asarray(z['V']), json.loads(str(z['meta'])))
    V_ref, ref_meta = M['ref']
    t = time.time()
    if M.get('style_key') != (key, spec['lane']):                 # one stored style kept in memory at a time
        M.pop('style', None)
        # own lane: a BOX key whose store file says it is not DiffLocks (ent['lane'], from the sidecar's kind). R3b
        # skips hairlib.box_load's per-load sha256 of the whole file against the licence list (4 s to a minute per load)
        if spec['lane'] == 'own' and (key not in H.catalogue.BOX or (ent.get('kind') == 'difflocks')):
            raise ValueError(f'hair style {key!r} is not one of the own lane')
        M['style'] = H.place.load(os.path.join(store, f'{key}.npz'))
        if spec['lane'] == 'own' and M['style'][1].get('kind') == 'difflocks':
            M.pop('style')
            raise ValueError(f'hair style {key!r}: the store file is a DiffLocks style')
        thinned, M['thin'] = thin_style(M['style'][0])
        M['style'] = (thinned, M['style'][1])
        M['style_key'] = (key, spec['lane'])
    sgroups, meta = M['style']
    T['load_s'] = round(time.time() - t, 3)
    if 'topo' not in M:
        M['topo'] = H.topology.Topology.from_object(scene.head.head)
    topo = M['topo']
    t = time.time()
    out = H.hair.place_hair(sgroups, meta, sty, V_ref, ref_meta, topo, _rest(scene),
                            colour={**ent['colour'], **spec['colour']}, hairline=dict(ent['scalp']),
                            edge=dict(ent['edge']), thin=dict(ent['thin']), baby=None, seed=int(spec['seed']),
                            scalp_tint=scalp_tint(ent, meta, key), mode='field')
    T['place_s'] = round(time.time() - t, 3)
    placed, col, sd = out['placed'], out['colour'], out['seed']
    t = time.time()
    _objs, wrec = H.bwrite.write_hair_stable(scene.stage.env, placed, col, sd,
                                             float((meta.get('baby') or {}).get('conc_mul', 0.6)))
    T['write_s'] = round(time.time() - t, 3)
    scene.hair_tint = {'w': np.ascontiguousarray(out['tint_w'], '<f4'),
                       'rgb': [float(x) for x in H.pigment.fibre_rgb(col)],
                       'params': json.loads(json.dumps(out['tint_params'])),
                       'mottle': {k: float(ent['mottle'][k]) for k in LK.MOTTLE_KEYS}}
    main = placed['main']
    return {'style': key, 'kind': meta.get('kind'), 'strands': int(len(main['counts'])),
            'points': int(len(main['pts'])), 'groups': {k: v for k, v in wrec.items() if isinstance(v, dict) and
                                                        'strands' in v},
            'thin': {g: int(k) for g, k in (M.get('thin') or {}).items()}, 'rss_gib': list(worker_rss_gib()),
            'timing': T, 'seconds': round(time.time() - t_all, 3)}


def build_brows(scene, spec):
    """Strand brows on the current face in the spec's colour (mhc_tools.t_brows_build's steps, without the wiring)."""
    import mh_brows
    import mh_strands
    import mh_topology as mt
    t_all = time.time()
    M = _memo(scene)
    if 'mt_topo' not in M:
        M['mt_topo'] = mt.Topology.from_object(scene.head.head)
    topo = M['mt_topo']
    V0 = _rest(scene)
    scene.brow_tint = None
    bp = {'seed': int(spec['seed']), 'colour': dict(spec['colour'])}
    _obj, bind, info = mh_brows.build(topo, V0, bp, scene=scene.stage.env)
    scene.brows_bind = (_obj.name, bind)          # expression poses move the brows with the skin (prim/expr_pose.py)
    bpm = mh_brows._merge(bp)
    P0 = mt.pose_strands(bind, V0)
    w, _wrec = mh_brows.skin_weights(topo, V0, P0[:, 0], bpm['skin_tint'])
    g = float(bpm['colour'].get('grey_frac', 0.0))
    st = json.loads(json.dumps(bpm['skin_tint']))
    st['strength'] = float(st['strength']) * (1.0 - 0.8 * g)       # grey brows shade the skin less (as the scalp's)
    scene.brow_tint = {'w': np.ascontiguousarray(w * np.float32(1.0 - 0.8 * g), '<f4'),
                       'rgb': [float(x) for x in mh_strands.fibre_rgb(bpm['colour'])], 'params': st}
    return {'hairs': info.get('hairs'), 'seconds': round(time.time() - t_all, 3)}


def local_tints(scene, up):
    """The scalp and brow TintRecords of the parts this worker built, keyed on the skin spec's upstream keys."""
    out = []
    ht, bt = getattr(scene, 'hair_tint', None), getattr(scene, 'brow_tint', None)
    nv = len(scene.head.head.data.vertices)
    if ht is not None:
        out.append(LK.TintRecord('scalp', up['hair'], ht['w'], ht['rgb'], ht['params'], mottle=ht['mottle'], nv=nv))
    if bt is not None:
        out.append(LK.TintRecord('brow', up['brows'], bt['w'], bt['rgb'], bt['params'], nv=nv))
    return out
