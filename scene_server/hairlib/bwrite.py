"""The Blender writer of hairlib: the only module of hairlib that imports bpy (chargen P16).

MOVED unchanged (tests/moved_sources.py):
  mh_hair/mh_strands.py  PREFIX, remove, make_curves, set_positions
  h1/groom.py            _sock, hair_material_h1
  mh_hair/mh_scalp.py    ATTR, TAG, SOCKETS, set_weights, remove, tint_rgb, apply, renamed SCALP_ATTR, SCALP_TAG,
                         SCALP_SOCKETS, scalp_set_weights, scalp_remove, scalp_tint_rgb, scalp_apply (two legacy
                         modules use the name remove)
  mh_hair/mh_groom.py    OBJ, OBJ_FLY, OBJ_BABY, OBJ_PART
  mh_hair2/mh_run.py     OBJ_OF, SEED_OF, write_hair, scalp_mottle
The namespaces h1groom, mh_strands, mh_scalp and mh_groom below hold the names those copied bodies use.
Under 'stable_v1' write_hair_stable writes the per-id pigment and the int per-curve attribute strand_id;
'legacy' writes exactly what it wrote before.
"""
import json
import math
import os
import types

import bpy
import numpy as np

from .pigment import C_MAX, DEFAULTS, colour_map, hair_model, strand_pigment

PREFIX = 'MHHair'            # every object made here starts with this


def remove(name):
    o = bpy.data.objects.get(name)
    if o is None:
        return False
    data = o.data
    bpy.data.objects.remove(o)
    try:
        bpy.data.hair_curves.remove(data)
    except Exception:  # noqa: BLE001
        pass
    return True


def make_curves(name, P=None, radius=None, c=None, counts=None, flat=None, scene=None, extra=None):
    """A hair Curves object. Either P (S, K, 3) with radius (S, K), or flat = (points (N, 3), radius (N,)) with
    counts (S,). c (S,) = per-curve pigment concentration (attribute h1_c). Linked into `scene` (default: the
    context scene)."""
    remove(name)
    cv = bpy.data.hair_curves.new(name)
    if flat is None:
        S, K, _ = P.shape
        cv.add_curves([int(K)] * int(S))
        pts = np.ascontiguousarray(P, np.float32).reshape(-1, 3)
        rad = np.ascontiguousarray(radius, np.float32).ravel()
    else:
        pts, rad = flat
        cv.add_curves([int(x) for x in counts])
        pts = np.ascontiguousarray(pts, np.float32)
        rad = np.ascontiguousarray(rad, np.float32).ravel()
    cv.position_data.foreach_set('vector', pts.ravel())
    ra = cv.attributes.get('radius') or cv.attributes.new('radius', 'FLOAT', 'POINT')
    ra.data.foreach_set('value', rad)
    if c is not None:
        at = cv.attributes.get('h1_c') or cv.attributes.new('h1_c', 'FLOAT', 'CURVE')
        at.data.foreach_set('value', np.ascontiguousarray(c, np.float32))
    for nm, v in (extra or {}).items():
        at = cv.attributes.get(nm) or cv.attributes.new(nm, 'FLOAT', 'CURVE')
        at.data.foreach_set('value', np.ascontiguousarray(v, np.float32))
    obj = bpy.data.objects.new(name, cv)
    (scene or bpy.context.scene).collection.objects.link(obj)
    obj['mh_hair'] = True
    return obj


def set_positions(obj, P):
    """Overwrite the curve points (same counts) and tell the depsgraph."""
    cv = obj.data
    pts = np.ascontiguousarray(P, np.float32).reshape(-1, 3)
    if len(pts) != len(cv.points):
        raise ValueError(f'{obj.name}: {len(pts)} points given, the object has {len(cv.points)}')
    cv.position_data.foreach_set('vector', pts.ravel())
    cv.update_tag()
    obj.update_tag()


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


SCALP_ATTR = 'mh_scalp_w'


SCALP_TAG = 'mh_scalp_'


SCALP_SOCKETS = (('Base Color', 'mix', 6, 2), ('Specular IOR Level', 'spec', 0, 0), ('Coat Weight', 'coat', 0, 0))


def scalp_set_weights(head_obj, w, attr=SCALP_ATTR):
    me = head_obj.data
    at = me.attributes.get(attr) or me.attributes.new(attr, 'FLOAT', 'POINT')
    at.data.foreach_set('value', np.ascontiguousarray(w, np.float32))
    me.update()


def scalp_remove(head, tag=SCALP_TAG):
    """Take one tint's nodes out of the skin material: whatever read a tint node reads that node's source again, so
    several tints can be stacked and removed in any order. Returns True when something was removed."""
    nt = head.skin_material.node_tree
    nodes = [n for n in nt.nodes if n.name.startswith(tag)]
    if not nodes:
        return False
    for _sock, suffix, in_idx, out_idx in SCALP_SOCKETS:
        n = nt.nodes.get(tag + suffix)
        if n is None:
            continue
        src = n.inputs[in_idx].links[0].from_socket if n.inputs[in_idx].links else None
        users = [lk.to_socket for lk in n.outputs[out_idx].links]
        for u in users:
            for lk in list(u.links):
                nt.links.remove(lk)
            if src is not None:
                nt.links.new(src, u)
            elif hasattr(u, 'default_value'):
                try:
                    u.default_value = n.inputs[in_idx].default_value
                except Exception:  # noqa: BLE001
                    pass
    for n in nodes:
        nt.nodes.remove(n)
    return True


def scalp_tint_rgb(hair_rgb, cool=0.0):
    """The colour the skin is multiplied toward: the hair's fibre colour; with cool > 0 (fix1 item D, 2026-11-11, default
    off) pulled toward mh_beard.shadow_rgb's cool grey-blue. A rejected bracket, kept so its renders reproduce (fix1
    D, D2, D9): it did not scalp_remove the orange parting (under 0.05 % of the head pixels changed); the adopted rule is
    mhc_spec.HAIR_FIX1 (part 1.0 + mottle between 0.8). Pure."""
    rgb = [float(x) for x in tuple(hair_rgb)[:3]]
    c = float(cool or 0.0)
    if c <= 0:
        return rgb
    return [(1.0 - c) * max(x, 0.12) + c * t for x, t in zip(rgb, (0.40, 0.47, 0.60))]


def scalp_apply(head, w, hair_rgb, params=None, attr=SCALP_ATTR, tag=SCALP_TAG, part_share=None, part_rgb=None, spec_w=None):
    """Write the weights and wire the tint into the head's skin material (idempotent per tag). Returns a record.
    params 'cool' (default 0 = off): see scalp_tint_rgb.
    part_share, part_rgb, spec_w (prep3 grey partings, default None = off, nothing below changes): the
    colour the skin is multiplied toward becomes hair_rgb + share x (part_rgb - hair_rgb) per vertex (share in attribute
    <attr>_part, from mh_hair2/mh_part_tone.split_weights), and the specular cut reads spec_w (the weight the tint had
    without the flag, attribute <attr>_spec), so the flag changes only the base colour. Adds three nodes: the share
    attribute, an RGBA MIX of hair_rgb and part_rgb into the tint's colour input, the old-weight attribute."""
    P = dict({'spec_cut': 0.6}, **(params or {}))
    cool = float(P.get('cool') or 0.0)
    if cool > 0:                                         # default off: the colour passed in is used unchanged
        hair_rgb = scalp_tint_rgb(hair_rgb, cool)
    scalp_set_weights(head.head, w, attr)
    scalp_remove(head, tag)
    nt = head.skin_material.node_tree
    b = nt.nodes.get('skin_bsdf')
    if b is None:
        return {'ok': False, 'why': 'no skin_bsdf node in the skin material'}
    at = nt.nodes.new('ShaderNodeAttribute')
    at.name = at.label = tag + 'w'
    at.attribute_type, at.attribute_name = 'GEOMETRY', attr
    mx = nt.nodes.new('ShaderNodeMix')
    mx.name = mx.label = tag + 'mix'
    mx.data_type, mx.blend_type, mx.clamp_factor = 'RGBA', 'MULTIPLY', True
    mx.inputs[7].default_value = (float(hair_rgb[0]), float(hair_rgb[1]), float(hair_rgb[2]), 1.0)
    bc = b.inputs['Base Color']
    if bc.links:
        nt.links.new(bc.links[0].from_socket, mx.inputs[6])
    else:
        mx.inputs[6].default_value = tuple(bc.default_value)
    nt.links.new(at.outputs['Fac'], mx.inputs['Factor'])
    nt.links.new(mx.outputs[2], bc)
    rec = {'ok': True, 'attribute': attr, 'rgb': [round(float(x), 4) for x in hair_rgb], 'spec_cut': float(P['spec_cut']),
           'verts_tinted': int((np.asarray(w) > 0.01).sum()), 'w_max': round(float(np.max(w)), 3)}
    if cool > 0:
        rec['cool'] = cool
    k = float(P['spec_cut'])
    if k > 0:
        one = nt.nodes.new('ShaderNodeMath')            # 1 - spec_cut x w
        one.name = one.label = tag + 'keep'
        one.operation = 'MULTIPLY_ADD'
        one.inputs[1].default_value, one.inputs[2].default_value = -k, 1.0
        nt.links.new(at.outputs['Fac'], one.inputs[0])
        for sock_name, suffix in (('Specular IOR Level', 'spec'), ('Coat Weight', 'coat')):
            s = b.inputs[sock_name]
            m = nt.nodes.new('ShaderNodeMath')
            m.name = m.label = tag + suffix
            m.operation = 'MULTIPLY'
            if s.links:
                nt.links.new(s.links[0].from_socket, m.inputs[0])
            else:
                m.inputs[0].default_value = float(s.default_value)
            nt.links.new(one.outputs[0], m.inputs[1])
            nt.links.new(m.outputs[0], s)
    if part_share is not None and part_rgb is not None:    # prep3 parting tone (default off); appended after every node above
        pattr = attr + '_part'
        scalp_set_weights(head.head, part_share, pattr)
        ps = nt.nodes.new('ShaderNodeAttribute')
        ps.name = ps.label = tag + 'part_s'
        ps.attribute_type, ps.attribute_name = 'GEOMETRY', pattr
        pm = nt.nodes.new('ShaderNodeMix')
        pm.name = pm.label = tag + 'part_rgb'
        pm.data_type, pm.blend_type, pm.clamp_factor = 'RGBA', 'MIX', True
        pm.inputs[6].default_value = (float(hair_rgb[0]), float(hair_rgb[1]), float(hair_rgb[2]), 1.0)
        pm.inputs[7].default_value = (float(part_rgb[0]), float(part_rgb[1]), float(part_rgb[2]), 1.0)
        nt.links.new(ps.outputs['Fac'], pm.inputs['Factor'])
        nt.links.new(pm.outputs[2], mx.inputs[7])
        sh = np.asarray(part_share, np.float32)
        rec['part_tone'] = {'attribute': pattr, 'rgb': [round(float(x), 4) for x in part_rgb],
                            'share_mean_tinted': round(float(sh[np.asarray(w) > 0.01].mean()), 4) if (np.asarray(w) > 0.01).any() else None}
        keep = nt.nodes.get(tag + 'keep')
        if spec_w is not None and keep is not None:       # the specular cut keeps the old weight: the flag changes colour only
            sattr = attr + '_spec'
            scalp_set_weights(head.head, spec_w, sattr)
            sa = nt.nodes.new('ShaderNodeAttribute')
            sa.name = sa.label = tag + 'spec_w'
            sa.attribute_type, sa.attribute_name = 'GEOMETRY', sattr
            nt.links.new(sa.outputs['Fac'], keep.inputs[0])
            rec['part_tone']['spec_attribute'] = sattr
    return rec


OBJ, OBJ_FLY, OBJ_BABY, OBJ_PART = 'MHHair_scalp', 'MHHair_fly', 'MHHair_baby', 'MHHair_part'


mh_groom = types.SimpleNamespace(OBJ=OBJ, OBJ_FLY=OBJ_FLY, OBJ_BABY=OBJ_BABY, OBJ_PART=OBJ_PART)


OBJ_OF = {'main': mh_groom.OBJ, 'fly': mh_groom.OBJ_FLY, 'part': mh_groom.OBJ_PART, 'baby': mh_groom.OBJ_BABY}


SEED_OF = {'main': 0, 'fly': 29, 'part': 37, 'baby': 31}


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


h1groom = types.SimpleNamespace(strand_pigment=strand_pigment, C_MAX=C_MAX, hair_material_h1=hair_material_h1)
mh_strands = types.SimpleNamespace(make_curves=make_curves, remove=remove)
mh_scalp = types.SimpleNamespace(TAG=SCALP_TAG, ATTR=SCALP_ATTR, apply=scalp_apply, remove=scalp_remove)


# ---- stable_v1 (new code; not moved) -------------------------------------------------------------------------------

STRAND_ID = 'strand_id'      # the int per-curve attribute of stable_v1


def write_hair_stable(env, placed, colour, seed, baby_conc=0.6):
    """stable_v1's writer (new code): legacy write_hair's objects, materials and record, with two changes. The pigment
    is per strand id (hair.pigments: full-count draws, the group name as the draw's group tag; D1), and every curve
    carries its strand id in the INT CURVE attribute strand_id. Curves are written in increasing id order: a
    group's 'ids' must increase strictly and match its curve count. placed: hair.place_hair's 'placed'."""
    from . import hair as _hair
    pig = _hair.pigments(placed, colour, seed, baby_conc)
    objs, rec = {}, {}
    for name in ('main', 'fly', 'part', 'baby'):
        if name not in placed or not len(placed[name]['counts']):
            remove(OBJ_OF[name])
            continue
        d = placed[name]
        ids = np.asarray(d['ids'], np.int64)
        if ids.shape != (len(d['counts']),) or (len(ids) > 1 and not bool(np.all(np.diff(ids) > 0))):
            raise ValueError(f'{name}: the strand ids must increase strictly, one per curve')
        if len(ids) and (int(ids[0]) < 0 or int(ids[-1]) >= min(int(d['n_full']), 2 ** 31)):
            raise ValueError(f'{name}: a strand id lies outside 0..n_full-1')
        c, redness, prec = pig[name]
        o = make_curves(OBJ_OF[name], flat=(d['pts'], d['rad']), counts=d['counts'], c=c, scene=env)
        at = o.data.attributes.new(STRAND_ID, 'INT', 'CURVE')
        at.data.foreach_set('value', np.ascontiguousarray(ids, np.int32))
        hair_material_h1(o, colour, OBJ_OF[name] + '_mat', redness)
        objs[name] = o
        rec[name] = {'strands': int(len(d['counts'])), 'points': int(len(d['pts'])), 'n_full': int(d['n_full'])}
        if name == 'main':
            rec['pigment'] = prec
    rec['builder'] = 'stable_v1'
    return objs, rec
