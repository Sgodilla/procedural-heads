"""An expression pose in the scene worker. chargen scene_server/prim; runs in Blender.

The scene always holds the NEUTRAL face: every part (eyes, hair, brows, skin, the light rig, the camera frame) is
built on it. A render with a pose calls apply(scene, posed) before its frames and apply(scene, None) after them:
  meshes   the posed positions of the 9 LOD0 meshes (the authority's rest + movement, float32 DNA cm) are written
           exactly as a rest is (worker.write_rest: vertices and the Basis key), without refreshing the head state:
           head.frame, the landmarks and neutral_co stay the neutral face's, so the camera frames the same head
  brows    the strand brows move with their root triangles (mh_brows.update on the build's own binding)
  hair     every scalp-hair strand moves by the movement of the skin vertex nearest its root (translation only;
           nothing where the skin under the hair moves less than FOLLOW_MIN_M). Strands do not collide: hair that
           hangs over skin that moves (a fringe over raised brows, side hair on a dropped jaw) is not pushed
  lashes, eye shell, tear line, teeth, saliva, eyeballs: meshes of the rig, moved with the rest
  mouth    the teeth and saliva meshes get the posed-frame materials of prim/mouth_look.py, and their own back after
  skin     Epic's animated wrinkle and colour maps by the rig's weights (prim/skin_anim.py), on a copy of the skin
           material that leaves with the pose
Not done: a tongue pose, a beard (no beard part).
"""
import time

import numpy as np

HEAD = 'head_lod0_mesh'
FOLLOW_MIN_M = 5e-5                      # hair follows only where its skin moves more than 0.05 mm


def _world(scene):
    """The head mesh's current world positions (float64 [nv, 3]) as written (no modifiers on the head's rest)."""
    ob = scene.head.head
    me = ob.data
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get('co', co)
    M = np.array(ob.matrix_world, np.float64)
    return co.reshape(-1, 3).astype(np.float64) @ M[:3, :3].T + M[:3, 3]


def _hair_binds(scene, V0):
    """Per hair object: (object name, neutral points float32 [n, 3], the root's nearest head vertex per point).
    Remembered per (object name, point count, first point): a rebuilt hair gets a new binding."""
    import bpy
    from mathutils import kdtree
    try:
        from prim import hair_build as HB
        names = list(HB.mods().bwrite.OBJ_OF.values())
    except Exception:  # noqa: BLE001  (a template without hairlib: no hair to move)
        return []
    memo = getattr(scene, 'expr_hair_memo', None)
    if memo is None:
        memo = scene.expr_hair_memo = {}
    out, tree = [], None
    for name in names:
        ob = bpy.data.objects.get(name)
        if ob is None or ob.type != 'CURVES' or not len(ob.data.points):
            memo.pop(name, None)
            continue
        cv = ob.data
        n = len(cv.points)
        P = np.empty(n * 3, np.float32)
        cv.position_data.foreach_get('vector', P)
        P = P.reshape(-1, 3)
        tag = (n, len(cv.curves), P[0].tobytes(), P[-1].tobytes())
        if memo.get(name, (None,))[0] != tag:
            off = np.empty(len(cv.curves) + 1, np.int32)
            cv.curve_offset_data.foreach_get('value', off)
            if tree is None:
                tree = kdtree.KDTree(len(V0))
                for i, v in enumerate(V0):
                    tree.insert(v, i)
                tree.balance()
            Mw = np.array(ob.matrix_world, np.float64)
            roots = P[off[:-1]].astype(np.float64) @ Mw[:3, :3].T + Mw[:3, 3]
            rv = np.fromiter((tree.find(r)[1] for r in roots), np.int64, len(roots))
            memo[name] = (tag, P.copy(), np.repeat(rv, np.diff(off)), np.linalg.inv(Mw)[:3, :3])
        out.append((name,) + memo[name][1:])
    return out


def apply(scene, posed_cm, write_rest, mouth=None, wm=None, masks_folder=None, sha_of=None):
    """Write the posed face (or, with None, the neutral one) and move what follows the skin. Returns the record.
    mouth: prim/mouth_look values for the posed frames' mouth materials (None: its own; the head's own materials
    come back with the neutral face). wm: the rig's animated-map weights of the pose, with the template's mask
    folder and a file hash (prim/skin_anim: the posed frames' skin; the skin's own material comes back as well)."""
    import bpy
    t = time.time()
    rest = scene.face_rest_cm
    if rest is None:
        raise ValueError('expression: the scene has no neutral rest to return to')
    V0 = np.asarray(scene.head.neutral_co[HEAD], np.float64)
    rec = {'brows': False, 'hair': {}}
    binds = _hair_binds(scene, V0) if posed_cm is not None else getattr(scene, '_expr_hair_live', [])
    write_rest(scene.head.meshes, rest if posed_cm is None else posed_cm, fallback_local=scene.tpl_local)
    V1 = _world(scene) if posed_cm is not None else V0
    move = V1 - V0
    rec['skin_moved_mm'] = round(float(np.linalg.norm(move, axis=1).max()) * 1000.0, 3)
    bb = getattr(scene, 'brows_bind', None)
    if bb is not None and bpy.data.objects.get(bb[0]) is not None:
        import mh_brows
        mh_brows.update(bpy.data.objects[bb[0]], bb[1], V1)
        rec['brows'] = True
    live = []
    for name, P0, rv, Rinv in binds:
        ob = bpy.data.objects.get(name)
        if ob is None or len(ob.data.points) != len(P0):
            continue
        d = move[rv]
        far = float(np.linalg.norm(d, axis=1).max()) if len(d) else 0.0
        if posed_cm is not None and far < FOLLOW_MIN_M:
            continue
        P = P0 if posed_cm is None else (P0.astype(np.float64) + d @ Rinv.T).astype(np.float32)
        ob.data.position_data.foreach_set('vector', np.ascontiguousarray(P, np.float32).ravel())
        ob.data.update_tag()
        ob.update_tag()
        if posed_cm is not None:
            live.append((name, P0, rv, Rinv))
            rec['hair'][name] = round(far * 1000.0, 3)
    scene._expr_hair_live = live
    from prim import mouth_look as ML
    from prim import skin_anim as SA
    if posed_cm is None:
        ML.restore(scene)
        SA.restore(scene)
    else:
        rec['mouth'] = ML.swap(scene, mouth)
        if wm and masks_folder and sha_of is not None:
            rec['skin'] = SA.swap(scene, SA.check_weights(wm), masks_folder, sha_of)
        else:
            SA.restore(scene)
            rec['skin'] = {'version': SA.VERSION, 'none': 'no weight' if masks_folder else 'no mask files'}
    bpy.context.view_layer.update()
    rec['seconds'] = round(time.time() - t, 3)
    return rec
