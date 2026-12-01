"""Blender-side helpers for the ICT head: apply a fit_head result and a texture_face albedo.

Used by the harness (`apply_head` tool) and by scripts. Runs inside Blender.
"""
import json
import math
import os

import bpy
import numpy as np


def ensure_skin_uv(obj, name='UV_skin'):
    """ICT head UVs span two tiles (u 0-1 face, 1-2 back of head); texture_face writes them side by side."""
    me = obj.data
    if name in me.uv_layers:
        return me.uv_layers[name]
    src = me.uv_layers['UVMap']
    n = len(me.loops)
    uv = np.empty(n * 2, np.float32)
    src.data.foreach_get('uv', uv)
    uv = uv.reshape(n, 2)
    uv[:, 0] /= 2.0
    dst = me.uv_layers.new(name=name)
    dst.data.foreach_set('uv', uv.ravel())
    return dst


def skin_material(albedo_path=None, name='ICT_skin_photo', roughness=0.42, sss_weight=0.12,
                  sss_radius=(1.0, 0.35, 0.2), sss_scale=0.004):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    b = nt.nodes.new('ShaderNodeBsdfPrincipled')
    b.location = (-300, 0)
    nt.links.new(b.outputs['BSDF'], out.inputs['Surface'])
    b.inputs['Roughness'].default_value = roughness
    b.subsurface_method = 'RANDOM_WALK_SKIN'
    b.inputs['Subsurface Weight'].default_value = sss_weight
    b.inputs['Subsurface Radius'].default_value = sss_radius
    b.inputs['Subsurface Scale'].default_value = sss_scale
    if albedo_path:
        img = bpy.data.images.load(os.path.abspath(albedo_path), check_existing=True)
        img.colorspace_settings.name = 'sRGB'
        tex = nt.nodes.new('ShaderNodeTexImage')
        tex.location = (-700, 0)
        tex.image = img
        tex.interpolation = 'Cubic'
        uvn = nt.nodes.new('ShaderNodeUVMap')
        uvn.location = (-950, 0)
        uvn.uv_map = 'UV_skin'
        nt.links.new(uvn.outputs['UV'], tex.inputs['Vector'])
        nt.links.new(tex.outputs['Color'], b.inputs['Base Color'])
    return m


def _sphere_fit(P):
    A = np.c_[2 * P, np.ones(len(P))]
    b = (P ** 2).sum(1)
    sol = np.linalg.lstsq(A, b, rcond=None)[0]
    c = sol[:3]
    return c, float(np.sqrt(sol[3] + c @ c))


def cornea_material(name='ICT_cornea'):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    g = nt.nodes.new('ShaderNodeBsdfPrincipled')
    g.inputs['Base Color'].default_value = (1, 1, 1, 1)
    g.inputs['Transmission Weight'].default_value = 1.0
    g.inputs['IOR'].default_value = 1.376
    g.inputs['Roughness'].default_value = 0.02
    tr = nt.nodes.new('ShaderNodeBsdfTransparent')
    lp = nt.nodes.new('ShaderNodeLightPath')
    mix = nt.nodes.new('ShaderNodeMixShader')
    nt.links.new(lp.outputs['Is Shadow Ray'], mix.inputs['Fac'])   # the cornea casts no shadow on the iris
    nt.links.new(g.outputs['BSDF'], mix.inputs[1])
    nt.links.new(tr.outputs['BSDF'], mix.inputs[2])
    nt.links.new(mix.outputs['Shader'], out.inputs['Surface'])
    return m


def iris_material(iris_rgb=(0.12, 0.07, 0.04), name='ICT_eye_inner', iris_deg=23.5, pupil_deg=7.5,
                  sclera_rgb=(0.78, 0.74, 0.70)):
    """Inner shell: pupil, iris with radial fibres, a dark limbal ring and sclera, from the per-vertex attribute
    eye_dir (direction from the eyeball centre at rest), so the pattern follows gaze blendshapes."""
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    N = nt.nodes.new
    L = nt.links.new
    out = N('ShaderNodeOutputMaterial')
    bsdf = N('ShaderNodeBsdfPrincipled')
    bsdf.inputs['Roughness'].default_value = 0.35
    L(bsdf.outputs['BSDF'], out.inputs['Surface'])
    at = N('ShaderNodeAttribute'); at.attribute_name = 'eye_dir'
    nv = N('ShaderNodeVectorMath'); nv.operation = 'NORMALIZE'
    L(at.outputs['Vector'], nv.inputs[0])
    sep = N('ShaderNodeSeparateXYZ'); L(nv.outputs['Vector'], sep.inputs[0])
    neg = N('ShaderNodeMath'); neg.operation = 'MULTIPLY'; neg.inputs[1].default_value = -1
    L(sep.outputs['Y'], neg.inputs[0])                                   # cos(theta), gaze is -Y
    th = N('ShaderNodeMath'); th.operation = 'ARCCOSINE'; L(neg.outputs[0], th.inputs[0])
    deg = N('ShaderNodeMath'); deg.operation = 'MULTIPLY'; deg.inputs[1].default_value = 180 / math.pi
    L(th.outputs[0], deg.inputs[0])                                      # theta in degrees
    # fibre noise: fast around the axis (x, z), slow along theta
    comb = N('ShaderNodeCombineXYZ')
    sx = N('ShaderNodeMath'); sx.operation = 'MULTIPLY'; sx.inputs[1].default_value = 40
    sz = N('ShaderNodeMath'); sz.operation = 'MULTIPLY'; sz.inputs[1].default_value = 40
    st = N('ShaderNodeMath'); st.operation = 'MULTIPLY'; st.inputs[1].default_value = 0.12
    # normalise (x, z) to the unit circle so the noise runs around the axis, not across it
    xz = N('ShaderNodeCombineXYZ'); L(sep.outputs['X'], xz.inputs['X']); L(sep.outputs['Z'], xz.inputs['Y'])
    xzn = N('ShaderNodeVectorMath'); xzn.operation = 'NORMALIZE'; L(xz.outputs[0], xzn.inputs[0])
    xs = N('ShaderNodeSeparateXYZ'); L(xzn.outputs['Vector'], xs.inputs[0])
    L(xs.outputs['X'], sx.inputs[0]); L(xs.outputs['Y'], sz.inputs[0]); L(deg.outputs[0], st.inputs[0])
    L(sx.outputs[0], comb.inputs['X']); L(sz.outputs[0], comb.inputs['Y']); L(st.outputs[0], comb.inputs['Z'])
    noise = N('ShaderNodeTexNoise'); noise.inputs['Scale'].default_value = 1.0
    noise.inputs['Detail'].default_value = 6.0; noise.inputs['Roughness'].default_value = 0.6
    L(comb.outputs[0], noise.inputs['Vector'])
    # iris colour: base * (0.55 .. 1.45) by fibre noise, lighter collarette near 0.45 of the iris radius
    fib = N('ShaderNodeMapRange'); fib.inputs['To Min'].default_value = 0.55; fib.inputs['To Max'].default_value = 1.45
    L(noise.outputs['Fac'], fib.inputs['Value'])
    base = N('ShaderNodeRGB'); base.outputs[0].default_value = (*iris_rgb, 1)
    irisc = N('ShaderNodeMix'); irisc.data_type = 'RGBA'; irisc.blend_type = 'MULTIPLY'
    irisc.inputs['Factor'].default_value = 1.0
    gray = N('ShaderNodeCombineColor')
    for k in ('Red', 'Green', 'Blue'):
        L(fib.outputs['Result'], gray.inputs[k])
    L(base.outputs[0], irisc.inputs['A']); L(gray.outputs[0], irisc.inputs['B'])
    # limbal ring: darken toward the iris edge
    limb = N('ShaderNodeMapRange'); limb.inputs['From Min'].default_value = iris_deg - 5
    limb.inputs['From Max'].default_value = iris_deg; limb.inputs['To Min'].default_value = 1.0
    limb.inputs['To Max'].default_value = 0.35
    L(deg.outputs[0], limb.inputs['Value'])
    limbc = N('ShaderNodeCombineColor')
    for k in ('Red', 'Green', 'Blue'):
        L(limb.outputs['Result'], limbc.inputs[k])
    irisd = N('ShaderNodeMix'); irisd.data_type = 'RGBA'; irisd.blend_type = 'MULTIPLY'
    irisd.inputs['Factor'].default_value = 1.0
    L(irisc.outputs['Result'], irisd.inputs['A']); L(limbc.outputs[0], irisd.inputs['B'])
    # pupil -> iris -> sclera by theta
    pup = N('ShaderNodeMapRange'); pup.inputs['From Min'].default_value = pupil_deg - 0.6
    pup.inputs['From Max'].default_value = pupil_deg + 0.6
    L(deg.outputs[0], pup.inputs['Value'])
    m1 = N('ShaderNodeMix'); m1.data_type = 'RGBA'
    m1.inputs['A'].default_value = (0.008, 0.008, 0.008, 1)
    L(pup.outputs['Result'], m1.inputs['Factor']); L(irisd.outputs['Result'], m1.inputs['B'])
    scl = N('ShaderNodeMapRange'); scl.inputs['From Min'].default_value = iris_deg - 0.4
    scl.inputs['From Max'].default_value = iris_deg + 1.6
    L(deg.outputs[0], scl.inputs['Value'])
    # sclera: off-white, a little warmer and darker toward the corners
    sc_ramp = N('ShaderNodeMapRange'); sc_ramp.inputs['From Min'].default_value = 40; sc_ramp.inputs['From Max'].default_value = 90
    L(deg.outputs[0], sc_ramp.inputs['Value'])
    scm = N('ShaderNodeMix'); scm.data_type = 'RGBA'
    scm.inputs['A'].default_value = (*sclera_rgb, 1)
    scm.inputs['B'].default_value = (sclera_rgb[0] * 0.92, sclera_rgb[1] * 0.78, sclera_rgb[2] * 0.74, 1)
    L(sc_ramp.outputs['Result'], scm.inputs['Factor'])
    m2 = N('ShaderNodeMix'); m2.data_type = 'RGBA'
    L(scl.outputs['Result'], m2.inputs['Factor']); L(m1.outputs['Result'], m2.inputs['A']); L(scm.outputs['Result'], m2.inputs['B'])
    L(m2.outputs['Result'], bsdf.inputs['Base Color'])
    return m


def eye_materials(iris_rgb=(0.12, 0.07, 0.04)):
    cor, inner = cornea_material(), iris_material(iris_rgb)
    info = {}
    for name in ('ICT_Eye_L', 'ICT_Eye_R'):
        o = bpy.data.objects.get(name)
        if o is None:
            continue
        me = o.data
        n = len(me.vertices)
        co = np.empty(n * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(n, 3).astype(np.float64)
        inner_v = sorted({v for p in me.polygons if p.index >= 800 for v in p.vertices})
        c, r = _sphere_fit(co[inner_v])
        d = co - c
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
        at = me.attributes.get('eye_dir') or me.attributes.new('eye_dir', 'FLOAT_VECTOR', 'POINT')
        at.data.foreach_set('vector', d.astype(np.float32).ravel())
        me.materials.clear()
        me.materials.append(cor)
        me.materials.append(inner)
        mi = np.array([1 if p.index >= 800 else 0 for p in me.polygons], np.int32)
        me.polygons.foreach_set('material_index', mi)
        info[name] = {'centre_mm': (c * 1000).round(2).tolist(), 'radius_mm': round(r * 1000, 2)}
    return info


def apply_fit(fit_path=None, albedo_path=None, identity=None, iris_rgb=None, lashes=False):
    """Set the identity from a fit_head JSON (or a list), zero the expressions, and texture the skin."""
    ctl = bpy.data.objects['ICT_Controls']
    if fit_path:
        identity = json.load(open(fit_path))['identity']
    if identity is not None:
        for i, v in enumerate(identity):
            key = f'id_{i:03d}'
            if key in ctl.keys():
                ctl[key] = float(v)
    for k in list(ctl.keys()):
        if not k.startswith('id_') and isinstance(ctl[k], float):
            ctl[k] = 0.0
    head = bpy.data.objects['ICT_Head']
    ensure_skin_uv(head)
    m = skin_material(albedo_path)
    head.data.materials.clear()
    head.data.materials.append(m)
    eyes = eye_materials(iris_rgb or (0.12, 0.07, 0.04))
    lash = bpy.data.objects.get('ICT_Lashes')
    if lash is not None:
        # The lash cards have no alpha texture; opaque, they render as dark bands along the lid margins.
        lash.hide_render = not lashes
        if lashes:
            lm = bpy.data.materials.get('ICT_lash_dark') or bpy.data.materials.new('ICT_lash_dark')
            lm.use_nodes = True
            b = lm.node_tree.nodes['Principled BSDF']
            b.inputs['Base Color'].default_value = (0.02, 0.015, 0.012, 1)
            b.inputs['Roughness'].default_value = 0.45
            lash.data.materials.clear()
            lash.data.materials.append(lm)
    for o in bpy.data.objects:
        if o.name.startswith('ICT_') and o.data is not None and getattr(o.data, 'shape_keys', None):
            o.data.update_tag()
    bpy.context.view_layer.update()
    return {'identity_set': identity is not None, 'albedo': albedo_path, 'material': m.name, 'eyes': eyes}


def apply_regional(values, obj_name='ICT_Head', key_name='regional'):
    """Named regional shape controls (regional.py) as one shape key on the head, value 1. None or {} clears it."""
    import regional
    obj = bpy.data.objects[obj_name]
    me = obj.data
    if me.shape_keys is None:
        obj.shape_key_add(name='Basis', from_mix=False)
    kb = me.shape_keys.key_blocks.get(key_name)
    if not values:
        if kb is not None:
            kb.value = 0.0
        return {'regional': {}}
    if kb is None:
        kb = obj.shape_key_add(name=key_name, from_mix=False)
    n = len(me.vertices)
    base = np.empty(n * 3, np.float32)
    me.shape_keys.key_blocks[0].data.foreach_get('co', base)
    D = regional.displacement(values)[:n]
    kb.data.foreach_set('co', (base.reshape(n, 3) + D).astype(np.float32).ravel())
    kb.slider_min, kb.slider_max, kb.value = -1.0, 1.0, 1.0
    me.update_tag()
    bpy.context.view_layer.update()
    return {'regional': {k: round(float(v), 3) for k, v in values.items()}, 'max_mm': round(float(np.abs(D).max() * 1000), 2)}
