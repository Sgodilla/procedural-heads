"""hair.place under 'stable_v1', the numpy part (PREREG P16 draft 2 sections 1.1, 4). chargen P16, hairlib core.

One function for the generator (mh_character, through bwrite.hair_place_stable) and the scene server: from a
stored style, the reference head and a target rest to every array the writer writes. The order of legacy
mhc_tools.t_hair_place is kept; what changes under stable_v1:
  - the scalp region and the trim are decided on the reference head (trim.py); the trim's draws are
    per strand id with a fixed group tag (D1, C5.13);
  - placement is the moved Field and place_points, unchanged; the Field's box comes from the kept points as in legacy
   , and the kept set never reads the target rest;
  - baby hairs are baby.py's (roots on the topology, decided on the reference head);
  - pigment is per strand id (pigment.strand_pigment_ids), written with the int attribute strand_id;
  - the tint's part rule is decided on the reference head (tint.tint_weights_stable).
Every group keeps 'ids' (the kept strand ids, increasing) and 'n_full' (its full count) for the writer.
"""
import numpy as np

from . import baby as _baby
from . import pigment as _pig
from . import place as _pl
from . import tint as _tint
from . import trim as _trim

ORDER = ('main', 'fly', 'part', 'baby')            # D9


def place_hair(groups, meta, sty, V_ref, ref_meta, topo, V_tgt, colour=None, hairline=None, edge=None, thin=None,
               baby=None, seed=0, scalp_tint=None, place=None, mode='field', group_opts=None, h0_mm=None, fibre_scale=None,
               capture=None):
    """groups, meta: a stored style (place.load); sty: its styles2.json entry; V_ref, ref_meta: the store's reference
    head (ref_head.npz); topo: the moved Topology of head_lod0_mesh; V_tgt (nv, 3): the target head's world rest.
    baby: {'n_mul'} (legacy's form) or {'count', 'length_mm'} (P17 RP2: an exact count, 0 = none; baby.baby_hairs_stable).
    fibre_scale (P17 RP4): None, or a factor on the stored groups' radii, applied once as float32 right after the
    trim's radius scale; baby radii are not scaled. None leaves every byte as without it.
    capture: None, or a dict that receives the build's inputs to placement (the Field, the kept sets before placement,
    the placement parameters) for P16's continuity drivers; it changes nothing that is built.
    Returns {'placed', 'tint_w', 'tint_params', 'colour', 'seed', 'sc', 'roots', 'rooted', 'record'}."""
    if meta['ref']['vertex_hash'] != ref_meta['vertex_hash']:
        raise RuntimeError('the style was built on another reference head')
    if (scalp_tint or {}).get('part_tone') is not None or (meta['params'].get('scalp_tint') or {}).get('part_tone') is not None:
        raise ValueError('scalp_tint.part_tone (the prep3 flag) is not part of stable_v1')
    V_ref = np.asarray(V_ref)
    V_tgt = np.asarray(V_tgt, np.float64)
    col = {**meta['colour_look'], **(((sty.get('params') or {}).get('colour')) or {}), **(colour or {})}
    sd = int(meta['seed']) + 1000 * int(seed)
    hl = {**_pl.HEAD_DEFAULTS['scalp'], **(sty.get('scalp') or {}), **(hairline or {})}
    sc = _trim.scalp_region_ref(topo, V_ref, hl)
    tcfg = {'scalp': hl, 'edge': {**(sty.get('edge') or {}), **(edge or {})}, 'thin': thin or {}, 'seed': int(seed)}
    groups = {k: _pl.with_tix(G, topo.T) for k, G in groups.items()}
    sets, trec = _trim.trimmed_stable(groups, sc, tcfg, ref_meta)
    allp = [G['pts'] for G, _, _, _ in sets.values() if len(G['pts'])]
    lo = np.min([p.min(0) for p in allp], 0)
    hi = np.max([p.max(0) for p in allp], 0)
    pp = {**_pl.PLACE_DEFAULTS, **(place or {}), 'mode': mode}
    field = _pl.Field(V_ref, V_tgt, lo, hi, cell=pp['cell_mm'] * 1e-3, anchor_cell=pp['anchor_cell_mm'] * 1e-3,
                      eps=pp['eps_mm'] * 1e-3, mask=topo.outer) if mode == 'field' else None
    if capture is not None:
        capture.update(field=field, kept={k: v for k, v in sets.items()}, pp=pp, n_sign=float(meta['n_sign']),
                       near=float(meta['near']))
    prec = {}
    for nm in list(sets):
        G, rs, ids, S = sets[nm]
        pts_t, prec[nm] = _pl.place_points(G, V_ref, V_tgt, field, float(meta['n_sign']), float(meta['near']), pp, T=topo.T)
        sets[nm] = (dict(G, pts=pts_t), rs, ids, S)
    fs = None
    if fibre_scale is not None:
        fs = np.float32(fibre_scale)
        if isinstance(fibre_scale, bool) or not (np.isfinite(fs) and fs > 0):
            raise ValueError(f'fibre_scale {fibre_scale!r} is not a finite number > 0')
    placed = {}
    for nm, (G, rs, ids, S) in sets.items():
        rad = G['rad'] * np.repeat(rs.astype(np.float32), G['counts'])
        if fs is not None:
            rad = (rad * fs).astype(np.float32)
        placed[nm] = {'pts': G['pts'], 'rad': rad, 'counts': G['counts'],
                      'r_tri': G['r_tri'], 'r_bary': G['r_bary'], 'ids': ids, 'n_full': S}
    dropped = []
    for nm, g_ in sorted((group_opts or {}).items()):
        if nm != 'main' and nm in placed and (g_ or {}).get('drop'):
            placed.pop(nm)
            dropped.append(nm)
    main = placed['main']
    rooted = sets['main'][0]['rooted']
    roots = main['pts'][_pl.starts_of(main['counts'])][rooted]
    bopt = dict(baby or {})                          # other keys are ignored, as legacy baby_for ignores them
    if 'count' in bopt and 'n_mul' in bopt:
        raise ValueError('baby: count and n_mul together (count is exact; n_mul is the legacy form)')
    n_mul = float(bopt.get('n_mul', 1.0))
    brec = {'n': 0}
    if int(rooted.sum()) >= 200:                    # legacy baby_for: no baby hairs under 200 rooted main strands
        B, btri, bbary, brec = _baby.baby_hairs_stable(topo, V_ref, V_tgt, sc, meta.get('baby_look'), n_mul, sd, h0_mm=h0_mm,
                                                       count=bopt.get('count'), length_mm=bopt.get('length_mm'),
                                                       anchor_roots=(main['r_tri'][rooted], main['r_bary'][rooted]))
        if B is not None and len(B):
            bb = meta.get('baby') or {}
            rr = _pl.strand_radius(B, np.full(len(B), float(bb.get('radius_um', 15)) * 1e-6), np.zeros(len(B), bool),
                                   {'tip_ratio': 0.3, 'taper_start': 0.5})
            placed['baby'] = {'pts': np.ascontiguousarray(B, np.float32).reshape(-1, 3),
                              'rad': np.ascontiguousarray(rr, np.float32).ravel(),
                              'counts': np.full(len(B), B.shape[1], np.int32), 'r_tri': topo.T[btri].astype(np.int32),
                              'r_bary': bbary.astype(np.float32), 'ids': np.arange(len(B), dtype=np.int64), 'n_full': int(len(B))}
    g = float(col.get('grey_frac', 0.0))
    tp = {**_tint.SCALP_TINT_DEFAULTS, **(meta['params'].get('scalp_tint') or {}), **(scalp_tint or {})}
    tp['strength'] = float(tp['strength']) * (1.0 - 0.8 * g)
    tp['part'] = float(tp.get('part', 1.0)) * (1.0 - 0.8 * g)
    w, wrec = _tint.tint_weights_stable(topo.nv, topo.T, V_tgt, V_ref, main['r_tri'][rooted], main['r_bary'][rooted],
                                        sc['edge_dist'], sc['verts'], tp)
    rec = {'trim': trec, 'place': prec, 'baby': brec, 'tint': wrec, 'scalp': sc['record'], 'seed': sd, 'hairline': hl,
           'colour': col, 'groups_dropped': dropped, 'builder': 'stable_v1',
           **({'fibre_scale': float(fs)} if fs is not None else {})}
    return {'placed': placed, 'tint_w': w, 'tint_params': tp, 'colour': col, 'seed': sd, 'sc': sc, 'roots': roots,
            'rooted': rooted, 'record': rec}


def pigments(placed, colour, seed, baby_conc=0.6):
    """Per-id pigment of every group in D9 order: {name: (c float32, redness, record)}. The group name is the draw's
    group tag; baby's concentration is scaled by baby_conc and capped, as legacy write_hair does."""
    out = {}
    for name in [n for n in ORDER if n in placed]:
        d = placed[name]
        pig = _pig.strand_pigment_ids(d['ids'], d['n_full'], colour, seed, name)
        c = pig['c'] if name != 'baby' else np.minimum(pig['c'] * baby_conc, _pig.C_MAX)
        out[name] = (np.ascontiguousarray(c, np.float32), pig['redness'], pig['record'])
    return out
