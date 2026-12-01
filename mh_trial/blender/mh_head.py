"""Whole MetaHuman head in Blender from the exported DNA: rig, eyes, teeth, saliva, lashes, cartilage, the trial's
skin port, and the animated colour / wrinkle-normal maps following the rig. chargen mh_trial, widened trial, 2026-11-10.

  head = mh_head.load(manifest, skin_params=None, part_params=None, factory='mh_head:import_dna_head', shape_keys=True)
  head.pose({'CTRL_expressions_jawOpen': 0.4})     # -> what RigLogic drove (bones, shape keys, mask sliders)
  head.frame                                      # (centre, brow-to-chin span, (eye, eye)) of the NEUTRAL face, for photostyle
  head.objects                                    # what to link into the render scene (meshes + rig)

Two back ends build the same Head object:
  * import_dna_head (default): the Poly Hammer converter (ph_addon.py). The manifest's head DNA is imported with its
    RigLogic rig; the DNA's blend shapes become shape keys; poses are raw control values (CTRL_expressions_*).
  * a stub head (test_head_stub.py): primitives with the same mesh names and a shape-key 'rig', so everything after
    the import (materials, animated-map wiring, framing, posing loop, renders, the rig report) runs without Epic data.

Skin: mh_skin.build_skin_material (the skin arm's port, unchanged), then wire_animated() puts the converter's
"Head Texture Logic" group between the main maps and their consumers:
    base colour  = MAIN + sum_i (CMi - MAIN) x mask_i        (blood flow)     -> Base Color and the SSS radius curves
    normal       = MAIN + sum_i (WMi - MAIN) x mask_i        (wrinkles)       -> the meso input of mh_skin's normal
                                                                                 chain (micro-normal blend unchanged)
The group's own Normal output is already a shading normal, so one extra output ('NormalColor', the blended
tangent-space colour before its Normal Map node) is added to the group; nothing else in it is touched. The rig writes
the mask weights (RigLogic animated-map outputs) onto the group's sliders at every pose.
  * The main and animated maps must be one consistent set, so the DCC-export files are used for all eight (the UE Cine
    'baked' set stays the source of SRMF / scatter / cavity).
  * The masks are the converter's bundled low-resolution atlas (resources/images/combined_masks.tga, 37 regions at
    256 px), NOT the packed masks of our own export, whose layout is unknown until the first export. Origin of that
    atlas is as unclear as the default head.dna's: fine for the trial's look test, recorded in every render record,
    and to be replaced by our exported masks before anything goes into a dataset.

Hair: none (bald), exactly as the skin arm: the DCC export carries no grooms and our groom fit is GNM-only.
"""
import importlib
import os
import sys
import time

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TRIAL = os.path.dirname(HERE)
for _p in (HERE, os.path.join(TRIAL, 'ue')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import mh_import  # noqa: E402
import mh_parts  # noqa: E402
import mh_skin  # noqa: E402

ANIM_KEYS = (('cm1', 'Color_CM1', 'sRGB'), ('cm2', 'Color_CM2', 'sRGB'), ('cm3', 'Color_CM3', 'sRGB'),
             ('wm1', 'Normal_WM1', 'Non-Color'), ('wm2', 'Normal_WM2', 'Non-Color'), ('wm3', 'Normal_WM3', 'Non-Color'))
MASK_SOURCE = "converter's bundled combined_masks.tga (origin unclear; trial look test only, not for datasets)"
NORMAL_COLOR_SOCKET = 'NormalColor'


class Head:
    """One imported head. Built by a factory; finished by finish()."""

    def __init__(self, cid, meshes, rig, pose_fn, control_names, tl_tree=None, on_skin_material=None, facts=None,
                 backend='?', extra_objects=()):
        self.cid = cid
        self.meshes = dict(meshes)                 # DNA mesh name ('head_lod0_mesh', ...) -> object
        self.rig = rig
        self._pose = pose_fn
        self._names = control_names
        self.tl_tree = tl_tree
        self.on_skin_material = on_skin_material
        self.facts = facts or {}
        self.backend = backend
        self.extra = list(extra_objects)
        self.info = {'backend': backend}
        self.head = self.meshes.get('head_lod0_mesh')
        if self.head is None:
            raise RuntimeError(f'no head_lod0_mesh among {sorted(self.meshes)}')
        self.skin_material = None
        self.frame = None
        self.landmarks = {}
        self.neutral_co = None

    @property
    def objects(self):
        return list(self.meshes.values()) + ([self.rig] if self.rig is not None else []) + self.extra

    def control_names(self):
        return list(self._names())

    def pose(self, controls):
        return self._pose(dict(controls))


# ------------------------------------------------------------------------------------------------ geometry helpers
def eval_world_verts(obj, depsgraph=None):
    """World-space vertex positions of the evaluated (posed, shape-keyed) mesh."""
    dg = depsgraph or bpy.context.evaluated_depsgraph_get()
    oe = obj.evaluated_get(dg)
    me = oe.to_mesh()
    try:
        co = np.empty(len(me.vertices) * 3, np.float64)
        me.vertices.foreach_get('co', co)
    finally:
        oe.to_mesh_clear()
    M = np.array(oe.matrix_world)
    V = co.reshape(-1, 3)
    return V @ M[:3, :3].T + M[:3, 3]


def displacement(N0, V):
    """Per-vertex movement statistics against the neutral, in millimetres (scene in metres)."""
    if V.shape != N0.shape:
        return {'finite': False, 'error': f'vertex count changed {N0.shape} -> {V.shape}'}
    fin = bool(np.isfinite(V).all())
    d = np.linalg.norm(np.nan_to_num(V) - N0, axis=1) * 1000.0
    return {'finite': fin, 'moved_over_0p1mm': int((d > 0.1).sum()), 'max_mm': round(float(d.max()), 3),
            'p99_mm': round(float(np.percentile(d, 99)), 3), 'mean_mm': round(float(d.mean()), 4)}


def mesh_topology(obj):
    """Blender-side check of one imported mesh: counts, share of quads, loose geometry, UV layout, hashes that are
    equal across characters when topology and UV layout are shared (what route B needs)."""
    import hashlib
    me = obj.data
    nv, nf = len(me.vertices), len(me.polygons)
    lt = np.empty(nf, np.int32)
    me.polygons.foreach_get('loop_total', lt)
    vi = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get('vertex_index', vi)
    used = np.zeros(nv, bool)
    used[vi] = True
    ec = np.zeros(len(me.edges), np.int32)
    ev = np.empty(len(me.edges) * 2, np.int32)
    me.edges.foreach_get('vertices', ev)
    ev = ev.reshape(-1, 2)
    ekey = {(min(a, b), max(a, b)): k for k, (a, b) in enumerate(ev.tolist())}
    ls = np.empty(nf, np.int32)
    me.polygons.foreach_get('loop_start', ls)
    for s, n in zip(ls.tolist(), lt.tolist()):
        for j in range(n):
            a, b = int(vi[s + j]), int(vi[s + (j + 1) % n])
            k = ekey.get((min(a, b), max(a, b)))
            if k is not None:
                ec[k] += 1
    out = {'object': obj.name, 'vertices': nv, 'faces': nf, 'tris': int((lt == 3).sum()), 'quads': int((lt == 4).sum()),
           'ngons': int((lt > 4).sum()), 'quad_share': round(float((lt == 4).sum()) / nf, 4) if nf else None,
           'loose_vertices': int((~used).sum()), 'boundary_edges': int((ec == 1).sum()),
           'non_manifold_edges': int((ec > 2).sum()),
           'topology_sha1': hashlib.sha1(lt.tobytes() + vi.tobytes()).hexdigest()[:16],
           'shape_keys': (len(me.shape_keys.key_blocks) - 1) if me.shape_keys else 0,
           'vertex_groups': len(obj.vertex_groups), 'uv_layers': [u.name for u in me.uv_layers]}
    uvl = me.uv_layers.active
    if uvl is None or not nf:
        out['uv'] = {'ok': False, 'why': 'no UV layer'}
        return out
    uv = np.empty(len(me.loops) * 2, np.float64)
    uvl.data.foreach_get('uv', uv)
    uv = uv.reshape(-1, 2)
    area, flipped, zero = 0.0, 0, 0
    for s, n in zip(ls.tolist(), lt.tolist()):
        p = uv[s:s + n]
        a = 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))
        area += abs(a)
        flipped += a < -1e-12
        zero += abs(a) <= 1e-12
    in01 = bool(uv.min() >= -1e-6 and uv.max() <= 1 + 1e-6)
    out['uv'] = {'layer': uvl.name, 'finite': bool(np.isfinite(uv).all()), 'in_unit_square': in01,
                 'min': [round(float(x), 4) for x in uv.min(0)], 'max': [round(float(x), 4) for x in uv.max(0)],
                 'area_sum': round(area, 4), 'flipped_faces': int(flipped), 'zero_area_faces': int(zero),
                 'layout_sha1': hashlib.sha1(np.round(uv, 5).tobytes()).hexdigest()[:16],
                 # one orientation, inside the unit square, no collapsed faces, and no more area than the square holds
                 'ok': bool(np.isfinite(uv).all() and in01 and zero == 0 and area <= 1.0 + 1e-6
                            and min(flipped, nf - flipped) == 0)}
    return out


# ------------------------------------------------------------------------------------------------ maps
def animated_maps(mfst):
    """The eight maps of the animated set (main + CM1-3 colour, main + WM1-3 normal), all from the DCC export when it
    has them, so MAIN and the CM / WM maps are one consistent set. Returns (maps, source note)."""
    import mh_maps as mh_generate                                        # classify(); importable without unreal
    maps = dict(mfst.get('maps', {}))
    dcc = {}
    for p in mfst.get('all_images', []):
        parts = os.path.normpath(p).split(os.sep)
        if 'dcc' not in parts or not os.path.exists(p):
            continue
        k = mh_generate.classify(p)
        if k in ('basecolor', 'normal', 'cm1', 'cm2', 'cm3', 'wm1', 'wm2', 'wm3') and k not in dcc:
            cs = 'sRGB' if k in ('basecolor', 'cm1', 'cm2', 'cm3') else 'Non-Color'
            dcc[k] = {'path': p, 'colorspace': cs, 'source': 'dcc'}
    have = [k for k, _s, _c in ANIM_KEYS if k in dcc or k in maps]
    if all(k in dcc for k in ('basecolor', 'normal')) and any(k in dcc for k, _s, _c in ANIM_KEYS):
        maps.update(dcc)
        note = 'DCC export set for main + animated maps'
    else:
        note = 'manifest maps as they are (no complete DCC main set found)'
    return maps, {'source': note, 'animated_present': have,
                  'animated_missing': [k for k, _s, _c in ANIM_KEYS if k not in have]}


def ensure_normal_color_output(tl_tree):
    """Add the 'NormalColor' output (the blended tangent-space normal colour) to the Texture Logic group. Returns True
    when the output exists afterwards."""
    go = next((n for n in tl_tree.nodes if n.bl_idname == 'NodeGroupOutput'), None)
    if go is None:
        return False
    if NORMAL_COLOR_SOCKET in go.inputs and go.inputs[NORMAL_COLOR_SOCKET].links:
        return True
    src = None
    logic = tl_tree.nodes.get('head_shader_logic')
    if logic is not None and 'Normal' in logic.outputs:
        src = logic.outputs['Normal']
    else:                                                     # walk back from the group's Normal Map node
        nm = next((n for n in tl_tree.nodes if n.bl_idname == 'ShaderNodeNormalMap'), None)
        s = nm.inputs['Color'] if nm is not None else None
        hops = 0
        while s is not None and s.links and hops < 4:
            n = s.links[0].from_node
            if n.bl_idname == 'ShaderNodeGroup' and 'directx' in (n.node_tree.name if n.node_tree else '').lower():
                s = n.inputs[0]
                hops += 1
                continue
            src = s.links[0].from_socket
            break
    if src is None:
        return False
    if NORMAL_COLOR_SOCKET not in go.inputs:
        tl_tree.interface.new_socket(name=NORMAL_COLOR_SOCKET, in_out='OUTPUT', socket_type='NodeSocketColor')
    tl_tree.links.new(src, go.inputs[NORMAL_COLOR_SOCKET])
    return True


def wire_animated(mat, tl_tree, maps, node_name='head_texture_logic'):
    """Insert the Texture Logic group into an mh_skin material (see the module docstring). Returns (group node, info)."""
    nt = mat.node_tree
    info = {'mask_source': MASK_SOURCE, 'colour': None, 'normal': None, 'missing': []}
    tb, tn, uvn = nt.nodes.get('tex_basecolor'), nt.nodes.get('tex_normal'), nt.nodes.get('uv')
    if tl_tree is None:
        info['status'] = 'not wired: no Texture Logic group (expressions render without animated maps)'
        return None, info
    if tb is None or uvn is None:
        info['status'] = 'not wired: the skin material has no base colour texture'
        return None, info
    need = ['Color_MAIN', 'Normal_MAIN'] + [s for _k, s, _c in ANIM_KEYS]
    g = nt.nodes.new('ShaderNodeGroup')
    g.node_tree = tl_tree
    g.name = g.label = node_name
    g.location = (-900, 900)
    lack = [s for s in need if s not in g.inputs] + [s for s in ('Color',) if s not in g.outputs]
    if lack:
        nt.nodes.remove(g)
        info['status'] = f'not wired: Texture Logic group lacks {lack}'
        return None, info
    has_nc = ensure_normal_color_output(tl_tree)

    def tex(key, cs):
        m = maps.get(key)
        if not m or not m.get('path') or not os.path.exists(m['path']):
            info['missing'].append(key)
            return None
        t = nt.nodes.new('ShaderNodeTexImage')
        t.name = t.label = f'tex_{key}'
        t.image = mh_skin._img(m['path'], m.get('colorspace', cs))
        t.interpolation = 'Cubic' if key.startswith('wm') else 'Linear'
        nt.links.new(uvn.outputs['UV'], t.inputs['Vector'])
        return t

    # colour: consumers of the main base colour now read the blended colour
    users = [lk.to_socket for lk in tb.outputs['Color'].links]
    nt.links.new(tb.outputs['Color'], g.inputs['Color_MAIN'])
    for key, sock, cs in ANIM_KEYS[:3]:
        t = tex(key, cs)
        nt.links.new((t or tb).outputs['Color'], g.inputs[sock])
    for s in users:
        nt.links.new(g.outputs['Color'], s)
    info['colour'] = f'{len(users)} consumers read Texture Logic Color'
    # normal: consumers of the main normal map now read the blended tangent-space colour
    if tn is not None and has_nc and NORMAL_COLOR_SOCKET in g.outputs:
        users = [lk.to_socket for lk in tn.outputs['Color'].links]
        nt.links.new(tn.outputs['Color'], g.inputs['Normal_MAIN'])
        for key, sock, cs in ANIM_KEYS[3:]:
            t = tex(key, cs)
            nt.links.new((t or tn).outputs['Color'], g.inputs[sock])
        for s in users:
            nt.links.new(g.outputs[NORMAL_COLOR_SOCKET], s)
        info['normal'] = f'{len(users)} consumers read Texture Logic {NORMAL_COLOR_SOCKET}'
    else:
        info['normal'] = 'not animated: ' + ('no main normal map' if tn is None else 'no blended normal colour in the group')
    info['sliders'] = sum(1 for s in g.inputs if s.name.endswith('_msk'))
    info['status'] = 'wired' if not info['missing'] else f"wired; missing maps fall back to MAIN: {info['missing']}"
    return g, info


# ------------------------------------------------------------------------------------------------ finishing a head
def finish(head, mfst, skin_params=None, part_params=None):
    """Materials, animated maps, part classification, neutral landmarks and framing. Shared by both back ends."""
    cid = mfst.get('id', head.cid)
    maps, anim_src = animated_maps(mfst)
    params = dict(skin_params or {})
    uv_names = [u.name for u in head.head.data.uv_layers]
    if 'DiffuseUV' in uv_names:
        params.setdefault('uv_map', 'DiffuseUV')
    skin_mat, skin_info = mh_skin.build_skin_material(maps, params, name=f'MH_Skin_{cid}')
    g, wire = wire_animated(skin_mat, head.tl_tree, maps, node_name=f'{cid}_head_texture_logic')
    head.skin_material = skin_mat
    if head.on_skin_material is not None:
        head.on_skin_material(skin_mat)
    pp = dict(part_params or {})
    if uv_names:
        pp.setdefault('uv_map', 'DiffuseUV' if 'DiffuseUV' in uv_names else uv_names[0])
    mats, over, part_info = mh_parts.build_part_materials(maps, pp, skin_material=skin_mat, tag=f'_{cid}')
    assign = {}
    for name, o in head.meshes.items():
        m, kind = mh_parts.material_for(name, mats, over)
        o.data.materials.clear()
        o.data.materials.append(m)
        assign[name] = kind
    head.info.update(skin=skin_info, animated=dict(wire, maps=anim_src), parts=part_info, part_of_mesh=assign,
                     skin_material=skin_mat.name)
    # neutral geometry: eyes from the eyeball meshes, landmarks by ray casts on the skin
    head.pose({})
    bpy.context.view_layer.update()
    eyes = []
    for k in ('eyeLeft_lod0_mesh', 'eyeRight_lod0_mesh'):
        if k not in head.meshes:
            raise RuntimeError(f'{k} missing: cannot frame the head')
        eyes.append(eval_world_verts(head.meshes[k]).mean(0))
    iod = float(np.linalg.norm(eyes[0] - eyes[1]))
    head.info['interocular_m'] = round(iod, 5)
    if not 0.045 < iod < 0.085:
        raise RuntimeError(f'interocular distance {iod:.4f} m: the import is not in metres (or not a head)')
    em = 0.5 * (eyes[0] + eyes[1])
    skin = eval_world_verts(head.head)
    fwd_y = float(em[1] - 0.5 * (skin[:, 1].min() + skin[:, 1].max()))
    head.info['facing'] = {'eye_mid': [round(float(x), 4) for x in em], 'forward_y': round(fwd_y, 4)}
    if fwd_y > 0:
        raise RuntimeError('the face does not look down -Y: expected the converter\'s Z-up, -Y-forward import')
    ctr, span, eyes2, L = mh_import.landmarks(head.head, list(head.meshes.values()), eyes=tuple(eyes))
    head.frame = (np.asarray(ctr, np.float64), float(span), tuple(np.asarray(e, np.float64) for e in eyes2))
    head.landmarks = L
    head.info.update(landmarks=L, face_span_m=round(float(span), 4))
    head.neutral_co = {n: eval_world_verts(o) for n, o in head.meshes.items()}
    return head


def resolve_factory(spec):
    mod, _, fn = spec.partition(':')
    return getattr(importlib.import_module(mod), fn or 'make_head')


def load(mfst, skin_params=None, part_params=None, factory='mh_head:import_dna_head', shape_keys=True, plumbing=False):
    t = time.time()
    head = resolve_factory(factory)(mfst, shape_keys=shape_keys, plumbing=plumbing)
    finish(head, mfst, skin_params, part_params)
    head.info['load_s'] = round(time.time() - t, 1)
    return head


# ------------------------------------------------------------------------------------------------ real back end
def maps_folder_of(mfst):
    """Folder of the DCC export that holds Head_Basecolor.* (the converter links its own preview textures from it)."""
    for p in mfst.get('all_images', []):
        if 'dcc' in os.path.normpath(p).split(os.sep) and os.path.basename(p).lower().startswith('head_basecolor.'):
            return os.path.dirname(p)
    return ''


def import_dna_head(mfst, shape_keys=True, plumbing=False):
    """The manifest's head DNA through the Poly Hammer converter, suspended for manual posing."""
    import ph_addon
    path = mfst.get('head_dna')
    if not path or not os.path.exists(path):
        raise RuntimeError(f'no head DNA in the manifest: {path}')
    ph_addon.enable()
    lic = ph_addon.check_dna(path, plumbing=plumbing)
    if not plumbing and mfst.get('version') != 'mh_manifest_v1':
        raise RuntimeError('not a trial manifest (ue/mh_generate.py writes mh_manifest_v1): only characters created in '
                           'UE 5.6+ MetaHuman Creator by the trial are rendered')
    t = time.time()
    inst = ph_addon.import_head(path, maps_folder_of(mfst))
    t_imp = time.time() - t
    was = ph_addon.suspend(inst)
    sk = ph_addon.import_shape_keys(inst) if shape_keys else {'skipped': True}
    poser = ph_addon.RawPoser(inst)
    rd = inst.head_dna_reader
    facts = {'counts': ph_addon.dna_counts(rd), 'dna': lic}
    meshes = {ph_addon.dna_mesh_name(inst, o): o for o in ph_addon.meshes_of(inst)}
    tl = inst.head_texture_masks_node
    head = Head(mfst.get('id', inst.name), meshes, inst.head_rig, poser.pose, poser.control_names,
                tl_tree=tl.node_tree if tl is not None else None, backend='poly hammer character_dna_pro ' + str(ph_addon.version()),
                on_skin_material=lambda m: setattr(inst, 'head_material', m), facts=facts)
    head.inst = inst
    head.info.update(dna=lic, import_s=round(t_imp, 1), shape_keys=sk, native_drivers_were_active=was,
                     instance=inst.name, texture_logic=tl.node_tree.name if tl is not None else None,
                     converter=ph_addon.version())
    return head
