"""MetaHuman skin -> Cycles material (Blender 5.2). chargen mh_trial, 2026-11-10.

A port of Epic's skin inputs onto one Principled BSDF (design: research_notes/MetaHuman skin route/metahuman_skin_plan.md,
section 3.3; anything not cited there is my inference and is a parameter here):

  Base colour (sRGB)            -> Base Color (also the RW Skin albedo)
  SSS                           -> Random Walk (Skin), Subsurface IOR 1.4, Anisotropy 0 (g = 0),
                                   Radius = ld / k(linear base colour) per channel (sss_calib.py, skin v2 Appendix A),
                                   Scale 0.001 (Radius in mm, scene in metres). ld = Weyrich (1.82, 1.02, 0.65) mm by
                                   default, or the UE Subsurface Profile's mean free path (ld_source='ue').
  Scatter (512) x Opacity       -> Subsurface Weight (UE: Opacity "masks the Subsurface scattering contribution")
  SRMF / SMRF (channel order is a parameter; checked on the first export)
     S (specular)               -> Specular IOR Level x lobe_mix x occlusion, IOR 1.5 (F0 = 0.08 S, as UE)
     R (roughness) x mult       -> wide lobe: Roughness = clamp(r x rough1) ; sharp lobe: Coat Roughness = r x rough0
                                   Coat Weight = (1 - lobe_mix) x (S / 0.5) x occlusion, Coat IOR 1.5, white tint.
                                   UE's dual lobe is lerp(sharp, wide, lobe_mix): base + coat sum to F0(S) (inference;
                                   the UE wording is ambiguous, plan 3.3 - fit against the UE reference render)
     F (fuzz)                   -> Sheen Weight = fuzz x fuzz_weight, Sheen Roughness sheen_rough, white
     M (metallic)               -> ignored (0 on skin)
  Cavity                        -> specular occlusion occ = 1 - cavity_k (1 - facing)(1 - cavity) on spec and coat
                                   (fades at grazing angles; facing from Layer Weight)
  Normal (meso) + micro tile    -> reoriented normal mapping in tangent space (math nodes), then one Normal Map node;
                                   both maps are UE (DirectX, green down) unless convention='OPENGL'

build_skin_material(maps, params) returns (material, info). maps = {key: {'path', 'colorspace'}} as in the trial
manifest (ue/mh_generate.py build_manifest); missing maps fall back to constants and are listed in info['fallbacks'].
"""
import json
import os

import bpy

try:
    from . import sss_calib  # noqa: F401
except ImportError:
    import sss_calib

DEFAULTS = {
    'uv_map': '',                 # '' = the mesh's first UV map; Poly Hammer DNA imports name it 'DiffuseUV'
    'srmf_order': 'SRMF',         # letters for the R, G, B, A channels: 'SRMF' or 'SMRF' (docs spell both)
    'roughness_mult': 1.0,        # the character's skin roughness multiplier (trial spec / MI scalar)
    'rough0': 0.75,               # SubsurfaceProfile Roughness 0 (sharp lobe scale; UE default)
    'rough1': 1.30,               # SubsurfaceProfile Roughness 1 (wide lobe scale; UE default)
    'lobe_mix': 0.85,             # weight of the wide lobe (UE default)
    'spec_mult': 1.0,             # MI global specular multiplier
    'cavity_k': 0.7,              # specular occlusion strength (plan: 0.5-0.9)
    'fuzz_weight': 0.2,           # plan: 0.1-0.3
    'sheen_rough': 0.4,           # plan: 0.3-0.5
    'normal_strength': 1.0,       # meso normal strength
    'micro_tiling': 20.0,         # TODO read from the MI (mi_params); placeholder
    'micro_strength': 0.5,        # TODO read from the MI; placeholder
    'convention': 'DIRECTX',      # UE textures are DirectX (Y down)
    'ld_source': 'weyrich',       # 'weyrich' | 'ue' (UE profile MFP colour x distance, mm) | 'f1_light|medium|dark'
    'ld_mm': list(sss_calib.LD_WEYRICH_MM),
    'ue_mfp_mm': None,            # filled by params_from_manifest when the profile was read
    'sss_mult': 1.0,              # experiment knob on ld (x0.5 / x2 sheets)
    'sss_weight_mult': 1.0,
    'ior_sss': sss_calib.IOR_SSS,
    'anisotropy': sss_calib.G,
    'spec_ior': 1.5,
    'coat_ior': 1.5,
}


def _img(path, colorspace, name=None):
    im = bpy.data.images.load(path, check_existing=True)
    if name:
        im.name = name
    try:
        im.colorspace_settings.name = colorspace
    except TypeError:
        im.colorspace_settings.name = 'Non-Color' if colorspace != 'sRGB' else 'sRGB'
    im.alpha_mode = 'CHANNEL_PACKED'
    return im


class G:
    """Tiny node-graph helper: every node gets a label and a grid position so the graph is readable in the UI."""

    def __init__(self, nt):
        self.nt = nt
        self.col = {}

    def node(self, kind, label, col=0, **props):
        n = self.nt.nodes.new(kind)
        n.label = label
        n.name = label
        r = self.col.get(col, 0)
        self.col[col] = r + 1
        n.location = (-1600 + 260 * col, 700 - 190 * r)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def link(self, a, b):
        self.nt.links.new(a, b)

    def math(self, op, a, b=None, label=None, col=6, clamp=False):
        m = self.node('ShaderNodeMath', label or op.lower(), col, operation=op)
        m.use_clamp = clamp
        for k, x in enumerate((a, b)):
            if x is None:
                continue
            if isinstance(x, (int, float)):
                m.inputs[k].default_value = float(x)
            else:
                self.link(x, m.inputs[k])
        return m.outputs[0]

    def vmath(self, op, a, b=None, label=None, col=5, scale=None):
        m = self.node('ShaderNodeVectorMath', label or ('v' + op.lower()), col, operation=op)
        for k, x in enumerate((a, b)):
            if x is None:
                continue
            if isinstance(x, (tuple, list)):
                m.inputs[k].default_value = tuple(float(v) for v in x)
            else:
                self.link(x, m.inputs[k])
        if scale is not None:
            if isinstance(scale, (int, float)):
                m.inputs['Scale'].default_value = float(scale)
            else:
                self.link(scale, m.inputs['Scale'])
        out = 'Value' if op in ('DOT_PRODUCT', 'LENGTH', 'DISTANCE') else 'Vector'
        return m.outputs[out]


def _tex(g, maps, key, uv, col=1, label=None):
    m = maps.get(key)
    if not m or not m.get('path') or not os.path.exists(m['path']):
        return None
    n = g.node('ShaderNodeTexImage', label or f'tex_{key}', col)
    n.image = _img(m['path'], m.get('colorspace', 'Non-Color'))
    n.interpolation = 'Cubic' if key in ('normal', 'micro_normal') else 'Linear'
    g.link(uv, n.inputs['Vector'])
    return n


def _unpack_normal(g, color_sock, directx, label):
    """tangent-space vector n = 2c - 1, green flipped for DirectX maps."""
    v = g.vmath('MULTIPLY_ADD', color_sock, (2.0, 2.0, 2.0), label=f'{label}_unpack')
    v.node.inputs[2].default_value = (-1.0, -1.0, -1.0)
    if directx:
        v = g.vmath('MULTIPLY', v, (1.0, -1.0, 1.0), label=f'{label}_dx_flip')
    return v


def _k_curve(g, chan_sock, label, col=3):
    """Float Curve evaluating k(c) = ld/Radius for RW Skin (sss_calib, Appendix A)."""
    fc = g.node('ShaderNodeFloatCurve', label, col)
    cm = fc.mapping
    cm.use_clip = True
    cm.clip_min_x, cm.clip_max_x, cm.clip_min_y, cm.clip_max_y = 0.0, 1.0, 0.0, 1.0
    cv = cm.curves[0]
    pts = sss_calib.curve_points()
    while len(cv.points) > 2:
        cv.points.remove(cv.points[-1])
    cv.points[0].location = pts[0]
    cv.points[1].location = pts[-1]
    for c, k in pts[1:-1]:
        cv.points.new(c, k)
    for p in cv.points:
        p.handle_type = 'AUTO'
    cm.extend = 'EXTRAPOLATED'
    cm.update()
    g.link(chan_sock, fc.inputs['Value'])
    fc.inputs['Factor'].default_value = 1.0
    return fc


def ld_target(P):
    src = P['ld_source']
    if src == 'ue' and P.get('ue_mfp_mm'):
        ld = list(P['ue_mfp_mm'])
    elif src.startswith('f1_'):
        return None                                   # constant radius, no per-texel curve
    else:
        ld = list(P['ld_mm'])
    return [x * float(P['sss_mult']) for x in ld]


def build_skin_material(maps, params=None, name='MH_Skin'):
    P = dict(DEFAULTS, **(params or {}))
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    g = G(nt)
    info = {'params': P, 'maps': {}, 'fallbacks': []}
    out = g.node('ShaderNodeOutputMaterial', 'output', 9)
    b = g.node('ShaderNodeBsdfPrincipled', 'skin_bsdf', 8)
    g.link(b.outputs['BSDF'], out.inputs['Surface'])
    b.subsurface_method = 'RANDOM_WALK_SKIN'
    b.inputs['Subsurface IOR'].default_value = float(P['ior_sss'])
    b.inputs['Subsurface Anisotropy'].default_value = float(P['anisotropy'])
    b.inputs['Subsurface Scale'].default_value = 0.001
    b.inputs['IOR'].default_value = float(P['spec_ior'])
    b.inputs['Metallic'].default_value = 0.0
    b.inputs['Coat IOR'].default_value = float(P['coat_ior'])
    b.inputs['Coat Tint'].default_value = (1.0, 1.0, 1.0, 1.0)
    b.inputs['Sheen Tint'].default_value = (1.0, 1.0, 1.0, 1.0)
    uvn = g.node('ShaderNodeUVMap', 'uv', 0)
    uvn.uv_map = P['uv_map']
    uv = uvn.outputs['UV']
    # ---- base colour and the albedo-dependent SSS radius
    tb = _tex(g, maps, 'basecolor', uv, label='tex_basecolor')
    if tb is not None:
        base = tb.outputs['Color']
        g.link(base, b.inputs['Base Color'])
        info['maps']['basecolor'] = maps['basecolor']
    else:
        base = None
        b.inputs['Base Color'].default_value = (0.55, 0.38, 0.30, 1.0)
        info['fallbacks'].append('basecolor -> constant (0.55, 0.38, 0.30)')
    ld = ld_target(P)
    if ld is None:
        rad = [x * float(P['sss_mult']) for x in sss_calib.F1_CONSTANT_MM[P['ld_source'][3:]]]
        b.inputs['Subsurface Radius'].default_value = rad
        info['radius'] = {'mode': 'constant F1', 'radius_mm': rad}
    elif base is None:
        rad = list(sss_calib.radius_for(ld, (0.55, 0.38, 0.30)))
        b.inputs['Subsurface Radius'].default_value = rad
        info['radius'] = {'mode': 'constant (no base colour)', 'ld_mm': ld, 'radius_mm': rad}
    else:
        sep = g.node('ShaderNodeSeparateColor', 'albedo_rgb', 2)
        g.link(base, sep.inputs['Color'])
        ks = [_k_curve(g, sep.outputs[k], f'k_{ch}') for k, ch in enumerate('RGB')]
        kc = g.node('ShaderNodeCombineXYZ', 'k_rgb', 4)
        for k, fc in enumerate(ks):
            g.link(fc.outputs['Value'], kc.inputs[k])
        rad = g.vmath('DIVIDE', tuple(ld), kc.outputs['Vector'], label='radius_mm = ld / k')
        g.link(rad, b.inputs['Subsurface Radius'])
        info['radius'] = {'mode': 'ld / k(linear base colour) per channel', 'ld_mm': ld,
                          'curve_points': [[round(c, 3), round(k, 4)] for c, k in sss_calib.curve_points()]}
    # ---- subsurface weight = scatter x opacity
    w = None
    for key in ('scatter', 'opacity'):
        t = _tex(g, maps, key, uv, label=f'tex_{key}')
        if t is None:
            info['fallbacks'].append(f'{key} -> 1')
            continue
        info['maps'][key] = maps[key]
        sepc = g.node('ShaderNodeSeparateColor', f'{key}_sep', 2)        # R channel (grey maps: R = G = B)
        g.link(t.outputs['Color'], sepc.inputs['Color'])
        s = sepc.outputs['Red']
        w = s if w is None else g.math('MULTIPLY', w, s, label='scatter x opacity')
    if w is None:
        b.inputs['Subsurface Weight'].default_value = float(P['sss_weight_mult'])
    else:
        g.link(g.math('MULTIPLY', w, float(P['sss_weight_mult']), label='sss weight', clamp=True),
               b.inputs['Subsurface Weight'])
    # ---- specular occlusion from cavity
    tc = _tex(g, maps, 'cavity', uv, label='tex_cavity')
    if tc is not None:
        info['maps']['cavity'] = maps['cavity']
        lw = g.node('ShaderNodeLayerWeight', 'facing', 4)
        lw.inputs['Blend'].default_value = 0.5
        sepv = g.node('ShaderNodeSeparateColor', 'cavity_sep', 2)
        g.link(tc.outputs['Color'], sepv.inputs['Color'])
        one_m_cav = g.math('SUBTRACT', 1.0, sepv.outputs['Red'], label='1 - cavity')
        one_m_fac = g.math('SUBTRACT', 1.0, lw.outputs['Facing'], label='1 - facing')
        occ = g.math('SUBTRACT', 1.0, g.math('MULTIPLY', g.math('MULTIPLY', one_m_cav, one_m_fac),
                                              float(P['cavity_k'])), label='spec occlusion', clamp=True)
    else:
        occ = None
        info['fallbacks'].append('cavity -> no specular occlusion (SRMF.S may already include it)')
    # ---- SRMF
    tr = _tex(g, maps, 'srmf', uv, label='tex_srmf')
    order = P['srmf_order'].upper()
    if tr is not None:
        info['maps']['srmf'] = maps['srmf']
        sp = g.node('ShaderNodeSeparateColor', 'srmf_sep', 2)
        g.link(tr.outputs['Color'], sp.inputs['Color'])
        ch = {order[0]: sp.outputs['Red'], order[1]: sp.outputs['Green'], order[2]: sp.outputs['Blue'],
              order[3]: tr.outputs['Alpha']}
        S, R, F = ch['S'], ch['R'], ch['F']
    else:
        S, R, F = 0.5, 0.45, 0.0
        info['fallbacks'].append('srmf -> S 0.5, R 0.45, F 0')
    S = g.math('MULTIPLY', S, float(P['spec_mult']), label='S x spec_mult')
    if occ is not None:
        S = g.math('MULTIPLY', S, occ, label='S x occlusion')
    g.link(g.math('MULTIPLY', S, float(P['lobe_mix']), label='spec level (wide lobe)'), b.inputs['Specular IOR Level'])
    g.link(g.math('MULTIPLY', S, 2.0 * (1.0 - float(P['lobe_mix'])), label='coat weight (sharp lobe)', clamp=True),
           b.inputs['Coat Weight'])
    r = g.math('MULTIPLY', R, float(P['roughness_mult']), label='r x mult')
    g.link(g.math('MULTIPLY', r, float(P['rough1']), label='wide lobe roughness', clamp=True), b.inputs['Roughness'])
    g.link(g.math('MULTIPLY', r, float(P['rough0']), label='sharp lobe roughness', clamp=True), b.inputs['Coat Roughness'])
    g.link(g.math('MULTIPLY', F, float(P['fuzz_weight']), label='sheen weight'), b.inputs['Sheen Weight'])
    b.inputs['Sheen Roughness'].default_value = float(P['sheen_rough'])
    # ---- normals: meso + micro by reoriented normal mapping
    dx = P['convention'].upper() == 'DIRECTX'
    tn = _tex(g, maps, 'normal', uv, label='tex_normal')
    tm = _tex(g, maps, 'micro_normal', uv, label='tex_micro') if maps.get('micro_normal') else None
    if tm is not None:                                       # micro UV = uv x tiling
        sc = g.vmath('MULTIPLY', uv, (float(P['micro_tiling']),) * 3, label='micro uv')
        g.nt.links.remove(tm.inputs['Vector'].links[0])
        g.link(sc, tm.inputs['Vector'])
    if tn is None and tm is None:
        info['fallbacks'].append('normal -> none')
    else:
        nm = g.node('ShaderNodeNormalMap', 'normal_map', 7)
        nm.space = 'TANGENT'
        nm.uv_map = P['uv_map']
        nm.inputs['Strength'].default_value = float(P['normal_strength'])
        if tn is not None:
            info['maps']['normal'] = maps['normal']
        if tm is None:
            nm.convention = 'DIRECTX' if dx else 'OPENGL'
            g.link(tn.outputs['Color'], nm.inputs['Color'])
            info['normal'] = f'meso only, Normal Map convention {nm.convention}'
        else:
            info['maps']['micro_normal'] = maps['micro_normal']
            nm.convention = 'OPENGL'                          # flips done here, before the blend
            t = _unpack_normal(g, tn.outputs['Color'], dx, 'meso') if tn is not None else None
            u = _unpack_normal(g, tm.outputs['Color'], dx, 'micro')
            # micro strength: u' = normalize(mix((0,0,1), u, s))
            mixu = g.node('ShaderNodeMix', 'micro strength', 5)
            mixu.data_type = 'VECTOR'
            mixu.inputs['Factor'].default_value = float(P['micro_strength'])
            mixu.inputs[4].default_value = (0.0, 0.0, 1.0)
            g.link(u, mixu.inputs[5])
            u = g.vmath('NORMALIZE', mixu.outputs[1], label='micro n')
            if t is None:
                t = g.node('ShaderNodeCombineXYZ', 'flat', 4)
                t.inputs[2].default_value = 1.0
                t = t.outputs['Vector']
            # RNM (Barre-Brisebois & Hill 2012): t += (0,0,1); u *= (-1,-1,1); r = t dot(t,u)/t.z - u
            t1 = g.vmath('ADD', t, (0.0, 0.0, 1.0), label='rnm t+z')
            u1 = g.vmath('MULTIPLY', u, (-1.0, -1.0, 1.0), label='rnm u*(-1,-1,1)')
            dot = g.vmath('DOT_PRODUCT', t1, u1, label='rnm dot')
            sz = g.node('ShaderNodeSeparateXYZ', 'rnm t.z', 5)
            g.link(t1, sz.inputs['Vector'])
            f = g.math('DIVIDE', dot, sz.outputs['Z'], label='rnm dot / t.z')
            r_ = g.vmath('SUBTRACT', g.vmath('SCALE', t1, None, label='rnm t*f', scale=f), u1, label='rnm r')
            r_ = g.vmath('NORMALIZE', r_, label='rnm n')
            packed = g.vmath('MULTIPLY_ADD', r_, (0.5, 0.5, 0.5), label='repack')
            packed.node.inputs[2].default_value = (0.5, 0.5, 0.5)
            g.link(packed, nm.inputs['Color'])
            info['normal'] = 'meso + micro by RNM (tangent space), Normal Map convention OPENGL after manual flips'
        g.link(nm.outputs['Normal'], b.inputs['Normal'])
        g.link(nm.outputs['Normal'], b.inputs['Coat Normal'])
    info['n_nodes'] = len(nt.nodes)
    info['n_links'] = len(nt.links)
    mat['mh_skin_info'] = json.dumps({k: v for k, v in info.items() if k != 'params'}, default=str)[:60000]
    return mat, info


# ----------------------------------------------------------------------------------------------- other head parts
def simple_material(name, kind, maps=None, base_rgb=(0.5, 0.5, 0.5)):
    """Trial-grade materials for the non-skin sections of the MetaHuman head (not the subject of the trial):
    eye (iris/sclera texture + wet coat), shell (cornea: transparent + sharp gloss), lashes, teeth, hidden parts."""
    maps = maps or {}
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    if kind == 'hidden':
        tr = nt.nodes.new('ShaderNodeBsdfTransparent')
        nt.links.new(tr.outputs[0], out.inputs['Surface'])
        return m
    if kind == 'shell':
        tr = nt.nodes.new('ShaderNodeBsdfTransparent')
        gl = nt.nodes.new('ShaderNodeBsdfGlossy')
        gl.inputs['Roughness'].default_value = 0.0
        fr = nt.nodes.new('ShaderNodeFresnel')
        fr.inputs['IOR'].default_value = 1.376
        mx = nt.nodes.new('ShaderNodeMixShader')
        nt.links.new(fr.outputs[0], mx.inputs[0])
        nt.links.new(tr.outputs[0], mx.inputs[1])
        nt.links.new(gl.outputs[0], mx.inputs[2])
        nt.links.new(mx.outputs[0], out.inputs['Surface'])
        return m
    b = nt.nodes.new('ShaderNodeBsdfPrincipled')
    nt.links.new(b.outputs[0], out.inputs['Surface'])
    key = {'eye': 'eyes_color', 'teeth': 'teeth_color'}.get(kind)
    if key and maps.get(key) and os.path.exists(maps[key]['path']):
        t = nt.nodes.new('ShaderNodeTexImage')
        t.image = _img(maps[key]['path'], 'sRGB')
        nt.links.new(t.outputs['Color'], b.inputs['Base Color'])
    else:
        b.inputs['Base Color'].default_value = (*base_rgb, 1.0)
    if kind == 'eye':
        b.inputs['Roughness'].default_value = 0.3
        b.inputs['Coat Weight'].default_value = 1.0
        b.inputs['Coat Roughness'].default_value = 0.02
        b.inputs['Coat IOR'].default_value = 1.376
    elif kind == 'teeth':
        b.inputs['Roughness'].default_value = 0.3
        b.subsurface_method = 'RANDOM_WALK'
        b.inputs['Subsurface Weight'].default_value = 0.3
        b.inputs['Subsurface Radius'].default_value = (1.0, 0.8, 0.6)
        b.inputs['Subsurface Scale'].default_value = 0.001
    elif kind == 'lash':
        b.inputs['Base Color'].default_value = (0.02, 0.015, 0.012, 1.0)
        b.inputs['Roughness'].default_value = 0.6
    return m
