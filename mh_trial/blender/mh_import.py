"""Import an exported MetaHuman head into Blender for the trial renders. chargen mh_trial, 2026-11-10.

import_head(manifest) -> (head_obj, parts, info)
  * FBX (ue/mh_generate.py export_geometry + AssetExportTask) is the primary path. DNA through Poly Hammer's
    character_dna_pro.import_dna is optional (use_dna=True; needs the extension enabled; untested here).
  * Normalises the scene to our convention: metres, Z up, face looking down -Y, eye midpoint over the origin in x.
    Scale is snapped to a power of ten from the interocular distance (UE exports centimetres); orientation is turned
    about Z from the eye meshes' position relative to the head's bounding-box centre.
  * Classifies material slots by name (head skin, eyes, eye shell, lashes, teeth, hidden parts) and assigns
    mh_skin.build_skin_material to the skin slots.
  * Landmarks by ray casts on the skin surface (heuristic, recorded in info['landmarks'] so a wrong one is visible):
    eye centres, nose tip, chin, brow top (eye z + 0.022 m), key-side cheek and ala, ear centre. Sets
    photostyle._FACE_GEOM so photostyle._camera frames this head exactly as it frames our LD heads.
"""
import math
import os

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

SLOT_RULES = [            # (kind, any of these substrings in the lower-case slot/material/object name)
    ('hidden', ('saliva', 'lacrimal', 'fluid', 'cartilage', 'eyeedge', 'eye_edge', 'occlusion', 'blend')),
    ('shell', ('eyeshell', 'eye_shell', 'cornea')),
    ('lash', ('eyelash', 'lash')),
    ('teeth', ('teeth', 'tongue', 'gum')),
    ('eye', ('eyeleft', 'eyeright', 'eye_l', 'eye_r', 'eyeball', 'eye_left', 'eye_right', 'mi_eye', 'eye')),
    ('body_skin', ('body',)),
    ('skin', ('head', 'face', 'skin')),
]


def slot_kind(name):
    n = name.lower().replace(' ', '')
    for kind, keys in SLOT_RULES:
        if any(k in n for k in keys):
            return kind
    return 'skin'


def _import_fbx(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=path, use_custom_normals=True, ignore_leaf_bones=True,
                             automatic_bone_orientation=False, use_anim=False)
    return [o for o in bpy.data.objects if o not in before]


def _import_dna(path):                                       # TODO untested (needs the Poly Hammer extension)
    before = set(bpy.data.objects)
    bpy.ops.character_dna_pro.import_dna(filepath=path)
    return [o for o in bpy.data.objects if o not in before]


def _world_verts(o):
    me = o.data
    co = np.empty(len(me.vertices) * 3, np.float64)
    me.vertices.foreach_get('co', co)
    M = np.array(o.matrix_world)
    V = co.reshape(-1, 3)
    return V @ M[:3, :3].T + M[:3, 3]


def _slot_names(o):
    return [(s.material.name if s.material else s.name) or f'slot{k}' for k, s in enumerate(o.material_slots)]


def _verts_of_kind(o, kind):
    me = o.data
    names = _slot_names(o)
    want = {k for k, n in enumerate(names) if slot_kind(n) == kind}
    if not want and slot_kind(o.name) == kind:
        return _world_verts(o)
    if not want:
        return np.zeros((0, 3))
    mi = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get('material_index', mi)
    vs = set()
    for p, m in zip(me.polygons, mi):
        if m in want:
            vs.update(p.vertices)
    if not vs:
        return np.zeros((0, 3))
    return _world_verts(o)[sorted(vs)]


def _eye_centres(meshes):
    E = [V for o in meshes for V in [_verts_of_kind(o, 'eye')] if len(V)]
    if not E:
        raise RuntimeError('no eye geometry found (slots named eye*); cannot orient or frame the head')
    V = np.concatenate(E)
    # two clusters along the axis of largest spread
    ax = int(np.argmax(V.max(0) - V.min(0)))
    mid = np.median(V[:, ax])
    a, b = V[V[:, ax] < mid], V[V[:, ax] >= mid]
    return a.mean(0), b.mean(0)


def normalise(meshes, roots):
    """Scale to metres and turn so the face looks down -Y, eye midpoint at x = 0. Applies to the root objects."""
    e1, e2 = _eye_centres(meshes)
    iod = float(np.linalg.norm(e1 - e2))
    s = 10.0 ** round(math.log10(0.063 / max(iod, 1e-9)))
    skin = np.concatenate([_verts_of_kind(o, 'skin') for o in meshes] or [np.zeros((0, 3))])
    if not len(skin):
        skin = np.concatenate([_world_verts(o) for o in meshes])
    bc = 0.5 * (skin.min(0) + skin.max(0))
    em = 0.5 * (e1 + e2)
    fwd = em - bc
    fwd[2] = 0.0
    yaw = math.atan2(fwd[0], -fwd[1])                         # angle of fwd from -Y about +Z
    R = Matrix.Rotation(-yaw, 4, 'Z')
    S = Matrix.Scale(s, 4)
    for o in roots:
        o.matrix_world = S @ R @ o.matrix_world
    bpy.context.view_layer.update()
    e1, e2 = _eye_centres(meshes)
    em = 0.5 * (e1 + e2)
    T = Matrix.Translation(Vector((-em[0], 0.0, 0.0)))
    for o in roots:
        o.matrix_world = T @ o.matrix_world
    bpy.context.view_layer.update()
    return {'iod_raw': round(iod, 5), 'scale': s, 'yaw_deg': round(math.degrees(yaw), 2), 'shift_x': round(-em[0], 5)}


def _bvh(o):
    dg = bpy.context.evaluated_depsgraph_get()
    return BVHTree.FromObject(o, dg), np.array(o.matrix_world), np.linalg.inv(np.array(o.matrix_world))


def _ray(bvh_t, x, z, y0=-1.0):
    """First hit of a ray from (x, y0, z) along +Y, in world space; None when it misses."""
    bvh, M, Mi = bvh_t
    o = Mi @ np.array([x, y0, z, 1.0])
    d = Mi[:3, :3] @ np.array([0.0, 1.0, 0.0])
    hit = bvh.ray_cast(Vector(o[:3]), Vector(d / np.linalg.norm(d)))
    if hit[0] is None:
        return None
    p = M @ np.array([*hit[0], 1.0])
    return p[:3]


def landmarks(head, meshes, eyes=None):
    """eyes: optional (centre, centre) of the two eyeballs in world space (whole-head DNA imports know their eye
    meshes by name; mh_head.py passes them). Default: found from the material slot names, as before."""
    e1, e2 = eyes if eyes is not None else _eye_centres(meshes)
    e1, e2 = np.asarray(e1, np.float64), np.asarray(e2, np.float64)
    eL, eR = (e1, e2) if e1[0] > e2[0] else (e2, e1)          # eL on +x
    ez = 0.5 * (eL[2] + eR[2])
    bt = _bvh(head)
    prof = []
    for z in np.arange(ez + 0.03, ez - 0.20, -0.001):
        p = _ray(bt, 0.0, z)
        prof.append((z, p[1] if p is not None else np.inf))
    prof = np.array(prof)
    band = (prof[:, 0] < ez - 0.01) & (prof[:, 0] > ez - 0.07)
    k_nose = np.where(band)[0][np.argmin(prof[band, 1])]
    nose = np.array([0.0, prof[k_nose, 1], prof[k_nose, 0]])
    band = (prof[:, 0] < ez - 0.085) & (prof[:, 0] > ez - 0.15)
    k_pr = np.where(band)[0][np.argmin(prof[band, 1])]
    y_pr = prof[k_pr, 1]
    chin_z = None
    for z, y in prof[k_pr:]:
        if y > y_pr + 0.02:                                  # the profile falls back to the neck: under the chin
            chin_z = z + 0.004
            break
    chin_z = float(chin_z if chin_z is not None else prof[k_pr, 0] - 0.012)
    top = float(ez + 0.022)
    cheek = _ray(bt, eL[0] + 0.004, ez - 0.040)
    ala = _ray(bt, 0.017, nose[2] - 0.008)
    V = _world_verts(head)
    ear = V[(V[:, 0] > 0.062) & (np.abs(V[:, 2] - (ez - 0.015)) < 0.03) & (V[:, 1] > eL[1] + 0.03)]
    ear_c = ear.mean(0) if len(ear) else np.array([0.075, eL[1] + 0.08, ez - 0.015])
    ctr = np.array([0.0, float(np.median([eL[1], eR[1], nose[1]])), 0.5 * (top + chin_z)])
    L = {'eye_plus_x': eL, 'eye_minus_x': eR, 'nose_tip': nose, 'chin': np.array([0.0, y_pr, chin_z]),
         'brow_top': np.array([0.0, eL[1], top]), 'cheek_key_side': cheek, 'ala_key_side': ala, 'ear_plus_x': ear_c,
         'face_ctr': ctr}
    return ctr, top - chin_z, (eL, eR), {k: (None if v is None else [round(float(x), 4) for x in v]) for k, v in L.items()}


def import_head(manifest, skin_params=None, use_dna=False, collection=None):
    import mh_skin
    path = manifest.get('head_dna') if use_dna else manifest.get('head_fbx')
    if not path or not os.path.exists(path):
        raise RuntimeError(f'no {"DNA" if use_dna else "FBX"} head in the manifest: {path}')
    new = _import_dna(path) if use_dna else _import_fbx(path)
    meshes = [o for o in new if o.type == 'MESH']
    if not meshes:
        raise RuntimeError(f'{path}: no meshes imported')
    roots = [o for o in new if o.parent is None]
    info = {'source': path, 'objects': [o.name for o in new]}
    info['normalise'] = normalise(meshes, roots)
    maps = manifest.get('maps', {})
    skin_mat, skin_info = mh_skin.build_skin_material(maps, skin_params, name=f"MH_Skin_{manifest.get('id', '')}")
    body_maps = {k.replace('body_', ''): v for k, v in maps.items() if k.startswith('body_')}
    body_mat = None
    assign = {}
    for o in meshes:
        for k, s in enumerate(o.material_slots):
            nm = (s.material.name if s.material else '') or s.name or o.name
            kind = slot_kind(nm)
            if kind == 'skin':
                s.material = skin_mat
            elif kind == 'body_skin':
                if body_mat is None:
                    body_mat = (mh_skin.build_skin_material(body_maps, skin_params, name='MH_BodySkin')[0]
                                if body_maps.get('basecolor') else skin_mat)
                s.material = body_mat
            else:
                s.material = mh_skin.simple_material(f'MH_{kind}', kind, maps)
            assign[f'{o.name}[{k}] {nm}'] = kind
        if not o.material_slots:
            o.data.materials.append(skin_mat)
            assign[o.name] = 'skin (no slots)'
    info['slots'] = assign
    info['skin'] = skin_info
    head = max(meshes, key=lambda o: len(_verts_of_kind(o, 'skin')))
    info['head_object'] = head.name
    ctr, span, eyes, L = landmarks(head, meshes)
    info['landmarks'] = L
    info['face_span_m'] = round(float(span), 4)
    if collection is not None:
        for o in new:
            for c in list(o.users_collection):
                c.objects.unlink(o)
            collection.objects.link(o)
    return head, new, info, (ctr, span, eyes)
