"""The mouth inside, for frames with an expression pose. chargen scene_server/prim; runs in Blender.

The head's teeth mesh (teeth, gums, tongue) carries one trial-grade material: one roughness, one clear coat and one
subsurface weight for enamel, gum and tongue alike, so the tongue shines like a tooth and the teeth read as one
plastic strip; the saliva mesh is a mirror-sharp film. With a closed mouth none of it shows. For posed frames only,
expr_pose.apply swaps in the materials built here and puts the head's own back afterwards, so a neutral frame is the
bytes it was.

  teeth    the same colour and normal maps; an enamel mask from the colour map's own saturation (teeth are pale, gums
           and tongue are red) splits the surface: enamel keeps a thin coat at a wider roughness and a short
           subsurface path; gum and tongue get a matte wet surface, a longer red subsurface path and a darker colour
  depth    surfaces darken with their distance behind the front teeth (the cheeks and the palate that shade a real
           mouth are not in the mesh): full colour at the front teeth, depth_dark of it depth_mm behind them
  gaps     (off unless gap_dark is set) creases darken: between two teeth and where a tooth meets the gum
  saliva   the film's reflection is weaker and wider

PARAMS is the look; a caller may send its own values with the pose (the proof renders compare variants).
"""
VERSION = 'mouth_look_v1'
TEETH, SALIVA = 'teeth_lod0_mesh', 'saliva_lod0_mesh'
PARAMS = {
    'mask_lo': 0.48, 'mask_hi': 0.68,              # colour-map saturation (linear light): below lo enamel (the
                                                   # map's enamel is 0.3-0.5), above hi gum or tongue (0.7-0.9)
    'enamel_roughness': 0.24, 'enamel_coat': 0.45, 'enamel_coat_roughness': 0.10, 'enamel_sss': 0.35,
    'enamel_value': 1.0, 'enamel_saturation': 0.92,
    'soft_roughness': 0.42, 'soft_coat': 0.35, 'soft_coat_roughness': 0.22, 'soft_sss': 0.6,
    'soft_value': 0.68, 'soft_saturation': 0.92,
    'enamel_radius_mm': (1.2, 0.9, 0.7), 'soft_radius_mm': (3.0, 1.1, 0.7),
    'depth_mm': 38.0, 'depth_dark': 0.35,          # the colour's share left depth_mm behind the front teeth
    'gap_mm': 1.5, 'gap_dark': 0.0,                # creases (between teeth, at the gum line): the colour's share
                                                   # left where the surface is closed in within gap_mm (0 = off)
    'saliva_strength': 0.4, 'saliva_roughness': 0.03, 'saliva_ior': 1.34,
}
OFF = {'off': True}                                # a caller's way to keep the head's own materials on a posed frame


def _params(over):
    p = dict(PARAMS)
    for k, v in (over or {}).items():
        if k not in PARAMS:
            raise ValueError(f'mouth look: no value called {str(k)[:40]!r}')
        p[k] = tuple(float(x) for x in v) if isinstance(PARAMS[k], tuple) else float(v)
    return p


def _source(mat, name):
    """The image and uv map of the head's own teeth material (tex_teeth_color / tex_teeth_normal), or None."""
    n = mat.node_tree.nodes.get(name) if mat is not None and mat.node_tree is not None else None
    return n.image if n is not None and n.type == 'TEX_IMAGE' else None


def _teeth(own, p, name):
    import bpy
    col, nor = _source(own, 'tex_teeth_color'), _source(own, 'tex_teeth_normal')
    if col is None:
        return None                                # a head without the teeth colour map keeps its own material
    uvn = next((n for n in own.node_tree.nodes if n.type == 'UVMAP'), None)
    nmn = next((n for n in own.node_tree.nodes if n.type == 'NORMAL_MAP'), None)
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new
    out, b = N('ShaderNodeOutputMaterial'), N('ShaderNodeBsdfPrincipled')
    L(b.outputs[0], out.inputs['Surface'])
    uv = N('ShaderNodeUVMap')
    uv.uv_map = uvn.uv_map if uvn is not None else 'DiffuseUV'
    t = N('ShaderNodeTexImage')
    t.image = col
    L(uv.outputs['UV'], t.inputs['Vector'])
    hsv = N('ShaderNodeSeparateColor')
    hsv.mode = 'HSV'
    L(t.outputs['Color'], hsv.inputs['Color'])
    soft = N('ShaderNodeMapRange')                 # 0 on enamel, 1 on gum and tongue
    soft.interpolation_type = 'SMOOTHSTEP'
    soft.name = soft.label = 'mouth_soft'
    soft.inputs['From Min'].default_value, soft.inputs['From Max'].default_value = p['mask_lo'], p['mask_hi']
    L(hsv.outputs[1], soft.inputs['Value'])

    def mix(a, bb, label):
        n = N('ShaderNodeMix')
        n.data_type, n.label = 'FLOAT', label
        n.inputs['A'].default_value, n.inputs['B'].default_value = float(a), float(bb)
        L(soft.outputs['Result'], n.inputs['Factor'])
        return n.outputs['Result']
    # depth: metres behind the front teeth along the head's own forward (-Y is forward), from the node 'mouth_front_y'
    geo, sep = N('ShaderNodeNewGeometry'), N('ShaderNodeSeparateXYZ')
    L(geo.outputs['Position'], sep.inputs['Vector'])
    front = N('ShaderNodeValue')
    front.name = front.label = 'mouth_front_y'
    sub = N('ShaderNodeMath')
    sub.operation = 'SUBTRACT'
    L(sep.outputs['Y'], sub.inputs[0])
    L(front.outputs[0], sub.inputs[1])
    dark = N('ShaderNodeMapRange')
    dark.interpolation_type = 'SMOOTHSTEP'
    dark.inputs['From Min'].default_value, dark.inputs['From Max'].default_value = 0.004, p['depth_mm'] / 1000.0
    dark.inputs['To Min'].default_value, dark.inputs['To Max'].default_value = 1.0, p['depth_dark']
    L(sub.outputs[0], dark.inputs['Value'])
    val = N('ShaderNodeMath')
    val.operation = 'MULTIPLY'
    L(mix(p['enamel_value'], p['soft_value'], 'value'), val.inputs[0])
    L(dark.outputs['Result'], val.inputs[1])
    if p['gap_dark'] > 0.0:                        # 1 in the open, gap_dark where the surface is fully closed in
        ao, gap, v2 = N('ShaderNodeAmbientOcclusion'), N('ShaderNodeMapRange'), N('ShaderNodeMath')
        ao.only_local, ao.samples = True, 8
        ao.inputs['Distance'].default_value = p['gap_mm'] / 1000.0
        gap.inputs['To Min'].default_value, gap.inputs['To Max'].default_value = 1.0 - p['gap_dark'], 1.0
        L(ao.outputs['AO'], gap.inputs['Value'])
        v2.operation = 'MULTIPLY'
        L(val.outputs[0], v2.inputs[0])
        L(gap.outputs['Result'], v2.inputs[1])
        val = v2
    hs = N('ShaderNodeHueSaturation')
    L(t.outputs['Color'], hs.inputs['Color'])
    L(mix(p['enamel_saturation'], p['soft_saturation'], 'saturation'), hs.inputs['Saturation'])
    L(val.outputs[0], hs.inputs['Value'])
    L(hs.outputs['Color'], b.inputs['Base Color'])
    L(mix(p['enamel_roughness'], p['soft_roughness'], 'roughness'), b.inputs['Roughness'])
    L(mix(p['enamel_coat'], p['soft_coat'], 'coat'), b.inputs['Coat Weight'])
    L(mix(p['enamel_coat_roughness'], p['soft_coat_roughness'], 'coat roughness'), b.inputs['Coat Roughness'])
    L(mix(p['enamel_sss'], p['soft_sss'], 'subsurface'), b.inputs['Subsurface Weight'])
    rad = N('ShaderNodeMix')
    rad.data_type = 'RGBA'
    rad.inputs['A'].default_value = (*p['enamel_radius_mm'], 1.0)
    rad.inputs['B'].default_value = (*p['soft_radius_mm'], 1.0)
    L(soft.outputs['Result'], rad.inputs['Factor'])
    L(rad.outputs['Result'], b.inputs['Subsurface Radius'])
    b.subsurface_method = 'RANDOM_WALK'
    b.inputs['Subsurface Scale'].default_value = 0.001
    if nor is not None:
        tn, nm = N('ShaderNodeTexImage'), N('ShaderNodeNormalMap')
        tn.image = nor
        L(uv.outputs['UV'], tn.inputs['Vector'])
        nm.space, nm.uv_map = 'TANGENT', uv.uv_map
        if nmn is not None:
            nm.convention = nmn.convention
            nm.inputs['Strength'].default_value = nmn.inputs['Strength'].default_value
        L(tn.outputs['Color'], nm.inputs['Color'])
        L(nm.outputs['Normal'], b.inputs['Normal'])
    return m


def _saliva(p, name):
    import bpy
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new
    out, tr, gl, fr, mx = (N('ShaderNodeOutputMaterial'), N('ShaderNodeBsdfTransparent'), N('ShaderNodeBsdfGlossy'),
                           N('ShaderNodeFresnel'), N('ShaderNodeMixShader'))
    gl.inputs['Roughness'].default_value = p['saliva_roughness']
    fr.inputs['IOR'].default_value = p['saliva_ior']
    k = N('ShaderNodeMath')
    k.operation = 'MULTIPLY'
    k.inputs[1].default_value = p['saliva_strength']
    L(fr.outputs[0], k.inputs[0])
    L(k.outputs[0], mx.inputs[0])
    L(tr.outputs[0], mx.inputs[1])
    L(gl.outputs[0], mx.inputs[2])
    L(mx.outputs[0], out.inputs['Surface'])
    return m


def _front_y(ob):
    """The world Y of the front teeth: the teeth mesh's most forward vertex (the face looks down -Y)."""
    import numpy as np
    me = ob.data
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get('co', co)
    M = np.array(ob.matrix_world, np.float64)
    return float((co.reshape(-1, 3).astype(np.float64) @ M[:3, :3].T + M[:3, 3])[:, 1].min())


def swap(scene, over=None):
    """Put the posed-frame materials on the teeth and saliva meshes (after the posed positions are written).
    Returns the record: {'version', 'teeth', 'saliva', 'front_y_m'} or {'version', 'off': True}."""
    import json
    if over is not None and over.get('off'):
        return {'version': VERSION, 'off': True}
    p = _params(over)
    key = json.dumps(p, sort_keys=True)
    memo = getattr(scene, 'mouth_look_memo', None)
    if memo is None:
        memo = scene.mouth_look_memo = {}
    rec = {'version': VERSION, 'teeth': False, 'saliva': False}
    meshes = scene.head.meshes
    held = scene.mouth_look_held = {}
    for name, build in ((TEETH, lambda own, n: _teeth(own, p, n)), (SALIVA, lambda own, n: _saliva(p, n))):
        ob = meshes.get(name)
        if ob is None or not ob.data.materials:
            continue
        own = ob.data.materials[0]
        mk = (name, own.name, key)
        try:
            mat = memo.get(mk)
            mat = mat if mat is not None and mat.name else None    # a purged datablock leaves a dead reference
        except ReferenceError:
            mat = None
        if mat is None:
            mat = build(own, f'__mouth_{name.split("_")[0]}')
            if mat is None:
                continue
            mat.use_fake_user = True
            memo[mk] = mat
        held[name] = own
        ob.data.materials[0] = mat
        rec['teeth' if name == TEETH else 'saliva'] = True
    if rec['teeth']:
        y = _front_y(meshes[TEETH])
        meshes[TEETH].data.materials[0].node_tree.nodes['mouth_front_y'].outputs[0].default_value = y
        rec['front_y_m'] = round(y, 5)
    return rec


def restore(scene):
    """The head's own materials back (after the neutral positions are written)."""
    for name, own in (getattr(scene, 'mouth_look_held', None) or {}).items():
        ob = scene.head.meshes.get(name)
        if ob is not None and ob.data.materials:
            ob.data.materials[0] = own
    scene.mouth_look_held = {}
