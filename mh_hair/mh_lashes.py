"""Eyelashes of a MetaHuman head in Cycles. chargen mh_hair, 2026-11-10. Runs inside Blender 5.2.

Why the lashes did not show (measured on mh01, DCC export of UE 5.8.4):
  * Eyelashes_Color.png is RGBA. Its RGB is ONE flat colour on every texel (sRGB 26, 18, 15: the lash colour); the lash
    strands are drawn in the ALPHA channel only (4.4 % of the texels are above 0, 2.8 % above 0.5).
  * mh_trial/blender/mh_parts.lash_material reads the coverage from the luminance of RGB and cuts at 0.1 (the
    converter's preview logic, which does the same with a colour ramp). The luminance of the flat colour is 0.0065
    (and Cycles hands out the colour premultiplied by alpha when the Alpha socket is unused, so it is even lower):
    no texel passes the cut, and all 211 lash cards (861 quads) render fully transparent.
  * Nothing is wrong with the cards themselves: they are skinned to the lid joints (FACIAL_*_EyelashesUpperA1-3,
    EyelidLowerA1-3, the eye corners), have one UV island per card on the atlas, and Cycles shades both sides.
The dark line seen along the closed lid in the first blink render is the lid seam, not lashes.
A second fault sits on the same lid and is fixed here too (hide_cartilage, default on): in a blink a grey film stands
in front of the closed upper lid, just above the lash line. It is cartilage_lod0_mesh (the inner lid rim, 386
vertices, shaded with the skin material by mh_parts): the closed lid does not cover it. Checked on mh01 by switching
meshes off one at a time: hiding the tear-line mesh (eyeEdge) leaves the film, hiding the cartilage mesh removes it,
and with the eye open the picture does not change (eye macro, 0.06 mm per pixel). mh_parts has the same switch
(part parameter cartilage = 'hidden'); it is left as the trial set it and overridden per object here.

  import mh_lashes
  rep = mh_lashes.diagnose(maps)                       # numbers above, from the character's own texture
  mat, info = mh_lashes.apply(head, params)             # head = mh_head.Head; new material on eyelashes_lod0_mesh

Tool parameters (LASH_DEFAULTS; all JSON):
  coverage      'alpha' | 'luminance'   which channel holds the lash coverage ('auto' = alpha when it varies)
  mode          'blend' (coverage = opacity, soft strand edges) | 'cut' (opaque above `cut`)
  gain, gamma   opacity = clamp(gain x coverage ^ gamma): gain > 1 thickens thin strands, gamma < 1 lifts faint ones
  cut           threshold for mode 'cut'
  colour        'texture' (the map's flat RGB) | [r, g, b] linear | {'melanin', 'redness'} (as the hair material)
  colour_mul    multiplies the colour (darker / lighter lashes)
  roughness, specular   Principled values (the cards are flat, so a strong highlight would show the card)
  density       0..1: share of the cards kept (whole cards are hidden by a per-card random number)
  length        scales every card about its root edge (longer / shorter lashes); 1 = as exported
  hide_cartilage  True: cartilage_lod0_mesh is not rendered (the grey film over the closed lid, see above)
"""
import bpy
import numpy as np

LASH_DEFAULTS = {'uv_map': 'DiffuseUV', 'coverage': 'auto', 'mode': 'blend', 'gain': 1.3, 'gamma': 0.9, 'cut': 0.35,
                 'colour': 'texture', 'colour_mul': 1.0, 'roughness': 0.5, 'specular': 0.25, 'density': 1.0,
                 'length': 1.0, 'seed': 0, 'hide_cartilage': True}
MESH = 'eyelashes_lod0_mesh'
CARTILAGE = 'cartilage_lod0_mesh'


def _srgb_to_linear(c):
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _pixels(path):
    im = bpy.data.images.load(path, check_existing=False)
    try:
        im.colorspace_settings.name = 'Non-Color'          # raw file values (sRGB-encoded), no conversion
        im.alpha_mode = 'STRAIGHT'
        w, h = im.size
        px = np.empty(w * h * 4, np.float32)
        im.pixels.foreach_get(px)
        ch = im.channels
    finally:
        bpy.data.images.remove(im)
    return px.reshape(h, w, 4), ch


def diagnose(maps, old_cut=0.1):
    """Read the lash texture and say where its coverage is and what the old material made of it."""
    m = maps.get('lashes_color')
    if not m or not m.get('path'):
        return {'ok': False, 'why': 'no lashes_color map in the manifest'}
    px, ch = _pixels(m['path'])
    rgb, a = px[..., :3].astype(np.float64), px[..., 3].astype(np.float64)
    lin = _srgb_to_linear(rgb)
    lum = lin @ np.array([0.2126, 0.7152, 0.0722])
    lum_pre = lum * a                                       # what Cycles gives when the Alpha output is not linked
    rep = {'ok': True, 'path': m['path'], 'size': [int(px.shape[1]), int(px.shape[0])], 'channels': int(ch),
           'rgb_srgb_255_min': [int(round(255 * float(rgb[..., k].min()))) for k in range(3)],
           'rgb_srgb_255_max': [int(round(255 * float(rgb[..., k].max()))) for k in range(3)],
           'rgb_is_flat': bool((rgb.reshape(-1, 3).max(0) - rgb.reshape(-1, 3).min(0)).max() < 2 / 255),
           'rgb_linear_mean': [round(float(lin[..., k].mean()), 5) for k in range(3)],
           'luminance_linear_max': round(float(lum.max()), 5),
           'luminance_premultiplied_max': round(float(lum_pre.max()), 5),
           'alpha_share_above_0': round(float((a > 0).mean()), 4), 'alpha_share_above_0p5': round(float((a > 0.5).mean()), 4),
           'alpha_max': round(float(a.max()), 3), 'old_cut': old_cut,
           'old_material_texels_passing': int((lum_pre > old_cut).sum()),
           'old_material_texels_passing_unpremultiplied': int((lum > old_cut).sum())}
    alpha_varies = rep['alpha_share_above_0'] > 0.0005 and rep['alpha_max'] > 0.5 and float(a.min()) < 0.5
    rep['coverage_channel'] = 'alpha' if alpha_varies else 'luminance'
    rep['verdict'] = ('coverage is in the alpha channel; the old material read RGB luminance (max '
                      f"{rep['luminance_linear_max']}) against a cut of {old_cut}: 0 texels pass, every card is "
                      'transparent' if alpha_varies and rep['old_material_texels_passing'] == 0 else
                      'coverage is in the colour channels' if not alpha_varies else 'see the numbers')
    return rep


def card_stats(obj):
    """Cards = connected components of the lash mesh. Returns counts and each vertex's card id."""
    me = obj.data
    nv = len(me.vertices)
    ev = np.empty(len(me.edges) * 2, np.int32)
    me.edges.foreach_get('vertices', ev)
    ev = ev.reshape(-1, 2)
    lab = np.arange(nv)
    for _ in range(64):
        m = np.minimum(lab[ev[:, 0]], lab[ev[:, 1]])
        new = lab.copy()
        np.minimum.at(new, ev[:, 0], m)
        np.minimum.at(new, ev[:, 1], m)
        if np.array_equal(new, lab):
            break
        lab = new
    ids, inv = np.unique(lab, return_inverse=True)
    return {'cards': int(len(ids)), 'vertices': int(nv), 'faces': int(len(me.polygons))}, inv


def lash_material(maps, params=None, name='MH_lash_fixed', info=None):
    """Lash-card material: opacity from the coverage channel, dark fibre colour, low flat highlight."""
    P = dict(LASH_DEFAULTS, **(params or {}))
    info = info if info is not None else {}
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    tr = nt.nodes.new('ShaderNodeBsdfTransparent')
    mp = maps.get('lashes_color')
    if not mp or not mp.get('path'):
        nt.links.new(tr.outputs[0], out.inputs['Surface'])
        info['fallback'] = 'lashes_color missing -> lash cards hidden'
        return m
    uv = nt.nodes.new('ShaderNodeUVMap')
    uv.uv_map = P['uv_map']
    t = nt.nodes.new('ShaderNodeTexImage')
    t.name = t.label = 'tex_lashes_color'
    im = bpy.data.images.load(mp['path'], check_existing=True)
    im.colorspace_settings.name = 'sRGB'
    im.alpha_mode = 'STRAIGHT'                       # RGB is not premultiplied in the file: keep colour and alpha apart
    t.image = im
    t.interpolation = 'Cubic'
    t.extension = 'CLIP'
    nt.links.new(uv.outputs['UV'], t.inputs['Vector'])
    ch = P['coverage']
    if ch == 'auto':
        ch = info.get('coverage_channel') or 'alpha'
    if ch == 'alpha':
        cov = t.outputs['Alpha']
    else:
        bw = nt.nodes.new('ShaderNodeRGBToBW')
        nt.links.new(t.outputs['Color'], bw.inputs['Color'])
        cov = bw.outputs['Val']
    if abs(float(P['gamma']) - 1.0) > 1e-6:
        pw = nt.nodes.new('ShaderNodeMath')
        pw.operation = 'POWER'
        pw.inputs[1].default_value = float(P['gamma'])
        nt.links.new(cov, pw.inputs[0])
        cov = pw.outputs[0]
    if str(P['mode']) == 'cut':
        gt = nt.nodes.new('ShaderNodeMath')
        gt.operation = 'GREATER_THAN'
        gt.inputs[1].default_value = float(P['cut'])
        nt.links.new(cov, gt.inputs[0])
        cov = gt.outputs[0]
    else:
        g = nt.nodes.new('ShaderNodeMath')
        g.operation = 'MULTIPLY'
        g.use_clamp = True
        g.inputs[1].default_value = float(P['gain'])
        nt.links.new(cov, g.inputs[0])
        cov = g.outputs[0]
    if float(P['density']) < 1.0:                    # whole cards switched off by the per-card attribute
        at = nt.nodes.new('ShaderNodeAttribute')
        at.attribute_type, at.attribute_name = 'GEOMETRY', 'mh_lash_card'
        keep = nt.nodes.new('ShaderNodeMath')
        keep.operation = 'LESS_THAN'
        keep.inputs[1].default_value = float(P['density'])
        nt.links.new(at.outputs['Fac'], keep.inputs[0])
        mul = nt.nodes.new('ShaderNodeMath')
        mul.operation = 'MULTIPLY'
        nt.links.new(cov, mul.inputs[0])
        nt.links.new(keep.outputs[0], mul.inputs[1])
        cov = mul.outputs[0]
    b = nt.nodes.new('ShaderNodeBsdfPrincipled')
    b.name = b.label = 'lash_bsdf'
    col = P['colour']
    if col == 'texture':
        mulc = nt.nodes.new('ShaderNodeMix')
        mulc.data_type, mulc.blend_type = 'RGBA', 'MULTIPLY'
        mulc.inputs['Factor'].default_value = 1.0
        v = float(P['colour_mul'])
        mulc.inputs[7].default_value = (v, v, v, 1.0)
        nt.links.new(t.outputs['Color'], mulc.inputs[6])
        nt.links.new(mulc.outputs[2], b.inputs['Base Color'])
        info['colour'] = 'texture RGB x colour_mul'
    else:
        if isinstance(col, dict):                    # melanin / redness -> the absorption colour of one fibre
            mel, red = float(col.get('melanin', 0.9)), float(col.get('redness', 0.3))
            c = -np.log(max(1.0 - mel, 1e-4))
            sig = c * (1 - red) * np.array([0.506, 0.841, 1.653]) + c * red * np.array([0.343, 0.733, 1.924])
            rgb = np.exp(-sig) * 0.9 + 0.01
        else:
            rgb = np.asarray(col, np.float64)
        rgb = np.clip(rgb * float(P['colour_mul']), 0.0, 1.0)
        b.inputs['Base Color'].default_value = (float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0)
        info['colour'] = [round(float(x), 4) for x in rgb]
    b.inputs['Roughness'].default_value = float(P['roughness'])
    b.inputs['Specular IOR Level'].default_value = float(P['specular'])
    mx = nt.nodes.new('ShaderNodeMixShader')
    nt.links.new(cov, mx.inputs[0])
    nt.links.new(tr.outputs[0], mx.inputs[1])
    nt.links.new(b.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], out.inputs['Surface'])
    info.update(coverage=ch, mode=P['mode'], params={k: P[k] for k in LASH_DEFAULTS})
    return m


def _card_attribute(obj, card_of_vert, seed):
    """A per-card random number in [0, 1) on every vertex (attribute mh_lash_card), for the density parameter."""
    me = obj.data
    r = np.random.default_rng([int(seed), 5150]).random(int(card_of_vert.max()) + 1)
    at = me.attributes.get('mh_lash_card') or me.attributes.new('mh_lash_card', 'FLOAT', 'POINT')
    at.data.foreach_set('value', r[card_of_vert].astype(np.float32))


def _scale_cards(obj, card_of_vert, length, head_co):
    """Scale every card about its root edge (the two vertices nearest the lid skin). Changes the mesh's rest shape,
    so the rig carries the longer cards. Returns the number of cards changed."""
    me = obj.data
    nv = len(me.vertices)
    co = np.empty(nv * 3, np.float32)
    me.vertices.foreach_get('co', co)
    co = co.reshape(nv, 3).astype(np.float64)
    M = np.array(obj.matrix_world, np.float64)
    W = co @ M[:3, :3].T + M[:3, 3]
    import mh_topology as mt
    # distance of every card vertex to the nearest head vertex (lid skin)
    j = mt.knn(W, head_co, 1)[:, 0]
    d = np.linalg.norm(W - head_co[j], axis=1)
    n = 0
    for c in range(int(card_of_vert.max()) + 1):
        ids = np.nonzero(card_of_vert == c)[0]
        if len(ids) < 4:
            continue
        o = ids[np.argsort(d[ids])[:2]]
        root = co[o].mean(0)
        co[ids] = root + (co[ids] - root) * float(length)
        n += 1
    me.vertices.foreach_set('co', co.astype(np.float32).ravel())
    me.update()
    return n


def apply(head, params=None, maps=None):
    """Give the head's lash cards the fixed material. head = mh_head.Head (after mh_head.load). Returns (material,
    info) where info holds the diagnosis, the card counts and the parameters used."""
    P = dict(LASH_DEFAULTS, **(params or {}))
    obj = head.meshes.get(MESH)
    if obj is None:
        return None, {'ok': False, 'why': f'no {MESH} in this head'}
    maps = maps if maps is not None else ((head.info.get('parts') or {}).get('maps') or {})
    info = {'diagnosis': diagnose(maps)}
    info['coverage_channel'] = info['diagnosis'].get('coverage_channel')
    stats, card = card_stats(obj)
    info['cards'] = stats
    if float(P['density']) < 1.0:
        _card_attribute(obj, card, P['seed'])
    if abs(float(P['length']) - 1.0) > 1e-6 and not obj.get('mh_lash_length_applied'):
        import mh_head
        info['cards_scaled'] = _scale_cards(obj, card, P['length'], mh_head.eval_world_verts(head.head))
        obj['mh_lash_length_applied'] = float(P['length'])
    cid = getattr(head, 'cid', 'head')
    mat = lash_material(maps, P, name=f'MH_lash_fixed_{cid}', info=info)
    info['old_material'] = obj.data.materials[0].name if obj.data.materials else None
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    cart = head.meshes.get(CARTILAGE)
    if cart is not None:
        cart.hide_render = bool(P['hide_cartilage'])
        info['cartilage_hidden'] = bool(P['hide_cartilage'])
    info['ok'] = 'fallback' not in info
    return mat, info


def restore_old(head):
    """Put the trial's original lash material back (for the 'before' renders)."""
    obj = head.meshes.get(MESH)
    cid = getattr(head, 'cid', 'head')
    old = bpy.data.materials.get(f'MH_lash_{cid}')
    if obj is None or old is None:
        return False
    obj.data.materials.clear()
    obj.data.materials.append(old)
    cart = head.meshes.get(CARTILAGE)
    if cart is not None:
        cart.hide_render = False
    return True
