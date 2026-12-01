"""Cycles materials for the non-skin meshes of a whole MetaHuman head (Blender 5.2). chargen mh_trial, 2026-11-10.

The DNA holds nine LOD0 meshes (names from the DNA, counts measured on the laptop plumbing check):
  head_lod0_mesh        skin, neck and bust stump            -> mh_skin.build_skin_material (the trial's skin port)
  teeth_lod0_mesh       teeth, gums and tongue               -> 'teeth'
  eyeLeft/eyeRight      eyeballs (one surface, cornea bulge) -> 'eye'
  eyelashes_lod0_mesh   lash cards                           -> 'lash' (coverage from Eyelashes_Color)
  eyeEdge_lod0_mesh     tear line between lid and eye        -> 'wet'
  saliva_lod0_mesh      saliva between lips, teeth and gums  -> 'wet'
  eyeshell_lod0_mesh    UE's eye-occlusion shell             -> 'hidden' (a path tracer shades the lid contact itself)
  cartilage_lod0_mesh   inner lid rim; its UVs sit inside the head texture -> the skin material ('skin')

Everything here is trial-grade and UNTESTED on real MetaHuman maps (none exist on the laptop): every number is a
parameter (PART_DEFAULTS, overridden with --part-params on the render script) and every fallback is recorded. Known
simplifications: the eye is one surface (no refraction between cornea and iris, UE's eye shader fakes one); the
eye-occlusion shell is not shaded; the lash cards use a hard coverage cut as the converter's preview material does.
"""
import os

import bpy

PART_OF_MESH = {'head': 'skin', 'teeth': 'teeth', 'eyeLeft': 'eye', 'eyeRight': 'eye', 'eyelashes': 'lash',
                'eyelashesShadow': 'hidden', 'eyeEdge': 'wet', 'saliva': 'wet', 'eyeshell': 'hidden', 'cartilage': 'skin'}
PART_DEFAULTS = {
    'uv_map': 'DiffuseUV',
    'normal_convention': 'DIRECTX',          # UE textures; set 'OPENGL' if the first export shows inverted bumps
    'eye_roughness': 0.06, 'eye_coat_weight': 1.0, 'eye_coat_roughness': 0.015, 'eye_coat_ior': 1.376,
    'eye_normal_strength': 0.5, 'eye_sss_weight': 0.0,
    'teeth_roughness': 0.18, 'teeth_coat_weight': 0.5, 'teeth_coat_roughness': 0.05, 'teeth_normal_strength': 1.0,
    'teeth_sss_weight': 0.4, 'teeth_sss_radius_mm': (1.2, 0.9, 0.7),
    'lash_rgb': (0.024, 0.004, 0.002), 'lash_roughness': 0.19, 'lash_cut': 0.1, 'lash_channel': 'luminance',
    'wet_ior': 1.34, 'wet_roughness': 0.02,
    'cartilage': 'skin',                     # 'skin' | 'hidden'
    'eyeshell': 'hidden',                    # 'hidden' | 'wet'
}


def part_of(dna_mesh_name):
    """'eyeLeft_lod0_mesh' -> 'eye'. Unknown meshes are hidden and reported by the caller."""
    stem = dna_mesh_name.split('_lod')[0]
    return PART_OF_MESH.get(stem)


def _img(path, colorspace):
    im = bpy.data.images.load(path, check_existing=True)
    try:
        im.colorspace_settings.name = colorspace
    except TypeError:
        im.colorspace_settings.name = 'Non-Color' if colorspace != 'sRGB' else 'sRGB'
    return im


def _new(name):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    m.node_tree.nodes.clear()
    return m, m.node_tree


def _tex(nt, maps, key, uv, colorspace):
    m = maps.get(key)
    if not m or not m.get('path') or not os.path.exists(m['path']):
        return None
    t = nt.nodes.new('ShaderNodeTexImage')
    t.name = t.label = f'tex_{key}'
    t.image = _img(m['path'], m.get('colorspace', colorspace))
    nt.links.new(uv, t.inputs['Vector'])
    return t


def _uv(nt, P):
    u = nt.nodes.new('ShaderNodeUVMap')
    u.uv_map = P['uv_map']
    return u.outputs['UV']


def _normal(nt, tex, P, strength):
    nm = nt.nodes.new('ShaderNodeNormalMap')
    nm.space, nm.uv_map = 'TANGENT', P['uv_map']
    nm.convention = 'DIRECTX' if str(P['normal_convention']).upper() == 'DIRECTX' else 'OPENGL'
    nm.inputs['Strength'].default_value = float(strength)
    nt.links.new(tex.outputs['Color'], nm.inputs['Color'])
    return nm.outputs['Normal']


def hidden_material(name='MH_hidden'):
    m, nt = _new(name)
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    tr = nt.nodes.new('ShaderNodeBsdfTransparent')
    nt.links.new(tr.outputs[0], out.inputs['Surface'])
    return m


def wet_material(P, name='MH_wet'):
    """Thin wet film: fully transparent except for a sharp Fresnel reflection (tear line, saliva)."""
    m, nt = _new(name)
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    tr = nt.nodes.new('ShaderNodeBsdfTransparent')
    gl = nt.nodes.new('ShaderNodeBsdfGlossy')
    gl.inputs['Roughness'].default_value = float(P['wet_roughness'])
    fr = nt.nodes.new('ShaderNodeFresnel')
    fr.inputs['IOR'].default_value = float(P['wet_ior'])
    mx = nt.nodes.new('ShaderNodeMixShader')
    nt.links.new(fr.outputs[0], mx.inputs[0])
    nt.links.new(tr.outputs[0], mx.inputs[1])
    nt.links.new(gl.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], out.inputs['Surface'])
    return m


def eye_material(maps, P, info, name='MH_eye'):
    m, nt = _new(name)
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    b = nt.nodes.new('ShaderNodeBsdfPrincipled')
    nt.links.new(b.outputs[0], out.inputs['Surface'])
    uv = _uv(nt, P)
    t = _tex(nt, maps, 'eyes_color', uv, 'sRGB')
    if t is not None:
        nt.links.new(t.outputs['Color'], b.inputs['Base Color'])
    else:
        b.inputs['Base Color'].default_value = (0.75, 0.72, 0.68, 1.0)
        info['fallbacks'].append('eyes_color -> constant sclera colour (no iris): eyes will look blind')
    tn = _tex(nt, maps, 'eyes_normal', uv, 'Non-Color')
    if tn is not None:
        nt.links.new(_normal(nt, tn, P, P['eye_normal_strength']), b.inputs['Normal'])
    else:
        info['fallbacks'].append('eyes_normal -> none')
    b.inputs['Roughness'].default_value = float(P['eye_roughness'])
    b.inputs['Coat Weight'].default_value = float(P['eye_coat_weight'])
    b.inputs['Coat Roughness'].default_value = float(P['eye_coat_roughness'])
    b.inputs['Coat IOR'].default_value = float(P['eye_coat_ior'])
    if float(P['eye_sss_weight']) > 0:
        b.subsurface_method = 'RANDOM_WALK'
        b.inputs['Subsurface Weight'].default_value = float(P['eye_sss_weight'])
        b.inputs['Subsurface Radius'].default_value = (1.0, 0.6, 0.5)
        b.inputs['Subsurface Scale'].default_value = 0.001
    return m


def teeth_material(maps, P, info, name='MH_teeth'):
    m, nt = _new(name)
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    b = nt.nodes.new('ShaderNodeBsdfPrincipled')
    nt.links.new(b.outputs[0], out.inputs['Surface'])
    uv = _uv(nt, P)
    t = _tex(nt, maps, 'teeth_color', uv, 'sRGB')
    if t is not None:
        nt.links.new(t.outputs['Color'], b.inputs['Base Color'])
    else:
        b.inputs['Base Color'].default_value = (0.72, 0.66, 0.58, 1.0)
        info['fallbacks'].append('teeth_color -> constant ivory (gums and tongue too)')
    tn = _tex(nt, maps, 'teeth_normal', uv, 'Non-Color')
    if tn is not None:
        nt.links.new(_normal(nt, tn, P, P['teeth_normal_strength']), b.inputs['Normal'])
    else:
        info['fallbacks'].append('teeth_normal -> none')
    b.inputs['Roughness'].default_value = float(P['teeth_roughness'])
    b.inputs['Coat Weight'].default_value = float(P['teeth_coat_weight'])
    b.inputs['Coat Roughness'].default_value = float(P['teeth_coat_roughness'])
    b.subsurface_method = 'RANDOM_WALK'
    b.inputs['Subsurface Weight'].default_value = float(P['teeth_sss_weight'])
    b.inputs['Subsurface Radius'].default_value = tuple(float(x) for x in P['teeth_sss_radius_mm'])
    b.inputs['Subsurface Scale'].default_value = 0.001
    return m


def lash_material(maps, P, info, name='MH_lash'):
    """Lash cards: dark fibre where the coverage texture is above the cut, transparent elsewhere (the converter's
    preview logic). Without a coverage texture the cards would render as solid quads, so they are hidden instead."""
    m, nt = _new(name)
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    uv = _uv(nt, P)
    t = _tex(nt, maps, 'lashes_color', uv, 'sRGB')
    tr = nt.nodes.new('ShaderNodeBsdfTransparent')
    if t is None:
        nt.links.new(tr.outputs[0], out.inputs['Surface'])
        info['fallbacks'].append('lashes_color missing -> lash cards hidden')
        return m
    b = nt.nodes.new('ShaderNodeBsdfPrincipled')
    b.inputs['Base Color'].default_value = (*[float(x) for x in P['lash_rgb']], 1.0)
    b.inputs['Roughness'].default_value = float(P['lash_roughness'])
    if str(P['lash_channel']).lower() == 'alpha':
        cov = t.outputs['Alpha']
    else:
        bw = nt.nodes.new('ShaderNodeRGBToBW')
        nt.links.new(t.outputs['Color'], bw.inputs['Color'])
        cov = bw.outputs['Val']
    gt = nt.nodes.new('ShaderNodeMath')
    gt.operation = 'GREATER_THAN'
    gt.inputs[1].default_value = float(P['lash_cut'])
    nt.links.new(cov, gt.inputs[0])
    mx = nt.nodes.new('ShaderNodeMixShader')
    nt.links.new(gt.outputs[0], mx.inputs[0])
    nt.links.new(tr.outputs[0], mx.inputs[1])
    nt.links.new(b.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], out.inputs['Surface'])
    return m


def build_part_materials(maps, params=None, skin_material=None, tag=''):
    """{part: material} for every part kind, plus info (params, fallbacks). `maps` as in the trial manifest."""
    P = dict(PART_DEFAULTS, **(params or {}))
    info = {'params': {k: (list(v) if isinstance(v, tuple) else v) for k, v in P.items()}, 'fallbacks': [], 'maps': {}}
    for k in ('eyes_color', 'eyes_normal', 'teeth_color', 'teeth_normal', 'lashes_color'):
        if maps.get(k):
            info['maps'][k] = maps[k]
    hid = hidden_material(f'MH_hidden{tag}')
    wet = wet_material(P, f'MH_wet{tag}')
    mats = {'eye': eye_material(maps, P, info, f'MH_eye{tag}'), 'teeth': teeth_material(maps, P, info, f'MH_teeth{tag}'),
            'lash': lash_material(maps, P, info, f'MH_lash{tag}'), 'wet': wet, 'hidden': hid,
            'skin': skin_material}
    over = {'cartilage': P['cartilage'], 'eyeshell': P['eyeshell']}
    return mats, over, info


def material_for(dna_mesh_name, mats, over):
    """Material and part kind for one DNA mesh. Unknown meshes are hidden (kind None)."""
    stem = dna_mesh_name.split('_lod')[0]
    kind = over.get(stem) or part_of(dna_mesh_name)
    if kind is None or mats.get(kind) is None:
        return mats['hidden'], (kind or 'unknown -> hidden')
    return mats[kind], kind
