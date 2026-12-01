"""The skin under the hair on a MetaHuman head: a tint in the skin material, hidden under the groom. chargen mh_hair,
2026-11-10. Runs inside Blender 5.2.

A bald MetaHuman scalp is forehead-coloured skin. Under strand hair that reads as a bright pink scalp at every parting
and thin spot; painted darker as one cap it reads as a painted cap wherever the paint reaches past the hair. So:
  * the weight is per vertex (attribute mh_scalp_w on head_lod0_mesh) and comes from the groom's own root density
    (mh_groom.scalp_tint_weights: H1's rule, with its parting rule), times a ramp over the first millimetres inside the
    hairline. Where there are no roots there is no tint, and at the hairline the tint has faded before the hair has;
  * the skin's base colour is multiplied toward the hair's fibre colour by that weight (H1's formula), and the two
    specular lobes are cut by spec_cut x weight (a wet-looking highlight on the scalp shows through thin hair).
The region itself (which faces are scalp) is mh_topology.Topology.scalp(): one definition for every MetaHuman.
The same wiring, with its own attribute and node names, darkens the skin under the eyebrows (mh_brows.skin_weights):
real brow skin is shaded by the hairs and dotted with follicles, and strands alone on clean skin look plucked.

  apply(head, w, hair_rgb, params)                       # head = mh_head.Head; w from mh_groom.scalp_tint_weights
  apply(head, w, rgb, params, attr='mh_brow_w', tag='mh_brow_')
  remove(head)  /  remove(head, tag='mh_brow_')          # back to the plain skin material
Tool parameters: strength, radius_mm, full, part, part_radius_mm, part_lo, part_hi, edge_mm (in scalp_tint_weights),
spec_cut (here), colour (hair_rgb here).
"""
import bpy  # noqa: F401
import numpy as np

ATTR = 'mh_scalp_w'
TAG = 'mh_scalp_'
SOCKETS = (('Base Color', 'mix', 6, 2), ('Specular IOR Level', 'spec', 0, 0), ('Coat Weight', 'coat', 0, 0))


def set_weights(head_obj, w, attr=ATTR):
    me = head_obj.data
    at = me.attributes.get(attr) or me.attributes.new(attr, 'FLOAT', 'POINT')
    at.data.foreach_set('value', np.ascontiguousarray(w, np.float32))
    me.update()


def remove(head, tag=TAG):
    """Take one tint's nodes out of the skin material: whatever read a tint node reads that node's source again, so
    several tints can be stacked and removed in any order. Returns True when something was removed."""
    nt = head.skin_material.node_tree
    nodes = [n for n in nt.nodes if n.name.startswith(tag)]
    if not nodes:
        return False
    for _sock, suffix, in_idx, out_idx in SOCKETS:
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


def tint_rgb(hair_rgb, cool=0.0):
    """The colour the skin is multiplied toward: the hair's fibre colour; with cool > 0 (fix1 item D, 2026-11-11, default
    off) pulled toward mh_beard.shadow_rgb's cool grey-blue. A rejected bracket, kept so its renders reproduce (fix1
    D, D2, D9): it did not remove the orange parting (under 0.05 % of the head pixels changed); the adopted rule is
    mhc_spec.HAIR_FIX1 (part 1.0 + mottle between 0.8). Pure."""
    rgb = [float(x) for x in tuple(hair_rgb)[:3]]
    c = float(cool or 0.0)
    if c <= 0:
        return rgb
    return [(1.0 - c) * max(x, 0.12) + c * t for x, t in zip(rgb, (0.40, 0.47, 0.60))]


def apply(head, w, hair_rgb, params=None, attr=ATTR, tag=TAG, part_share=None, part_rgb=None, spec_w=None):
    """Write the weights and wire the tint into the head's skin material (idempotent per tag). Returns a record.
    params 'cool' (default 0 = off): see tint_rgb.
    part_share, part_rgb, spec_w (prep3 grey partings, default None = off, nothing below changes): the
    colour the skin is multiplied toward becomes hair_rgb + share x (part_rgb - hair_rgb) per vertex (share in attribute
    <attr>_part, from mh_hair2/mh_part_tone.split_weights), and the specular cut reads spec_w (the weight the tint had
    without the flag, attribute <attr>_spec), so the flag changes only the base colour. Adds three nodes: the share
    attribute, an RGBA MIX of hair_rgb and part_rgb into the tint's colour input, the old-weight attribute."""
    P = dict({'spec_cut': 0.6}, **(params or {}))
    cool = float(P.get('cool') or 0.0)
    if cool > 0:                                         # default off: the colour passed in is used unchanged
        hair_rgb = tint_rgb(hair_rgb, cool)
    set_weights(head.head, w, attr)
    remove(head, tag)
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
        set_weights(head.head, part_share, pattr)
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
            set_weights(head.head, spec_w, sattr)
            sa = nt.nodes.new('ShaderNodeAttribute')
            sa.name = sa.label = tag + 'spec_w'
            sa.attribute_type, sa.attribute_name = 'GEOMETRY', sattr
            nt.links.new(sa.outputs['Fac'], keep.inputs[0])
            rec['part_tone']['spec_attribute'] = sattr
    return rec
