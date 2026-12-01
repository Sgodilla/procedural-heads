"""The shot, Blender side (P4; SPEC S39, S56, S58, S62, S64, S65, S68, Y-3; BUILD_PLAN M1 camera + shot). chargen
scene_server/prim. Runs in the scene worker only: bpy, mathutils and mh_* are imported inside the functions, and every
number of the shot record is computed here with Blender's bundled numpy (never the authority's).

One shot per (view, render): the camera spec (prim/camera.py, from the document) gives the slots, the held frame
(S56) and the white balance (S58); this module
  1. resolves the held frame when the spec has none: head.frame (ctr, span, eyes) and the S62 floors of the five named
     views on the current head_lod0 (prim/bust_edge.py), all returned to the authority, which holds them;
  2. places the camera with photostyle._camera (the generator's code path) on the HELD frame, or sets it from a
     shot record (replay: no framing, no metering);
  3. meters (P3's prim/env.meter when the env step left an EnvPrims; else the stage's fixed EV, eps None) and adds the
     EV offset; applies the white balance through mh_env EnvPrims.camera_white_balance;
  4. after the render: the clip shares (S64: any channel >= 254 in the 8-bit sRGB output), the projection, the bust
     edge on the current mesh, numpy's version and CPU dispatch (Y-3).
"""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # procedural-heads/scene_server
ROOT = os.path.dirname(HERE)
MH_ENV = os.path.join(ROOT, 'mh_env')
NAMED = ('front', 'left34', 'right34', 'left90', 'right90')
FLOOR_FRAME = (768, 1024)            # the 3:4 frame X10 used; the floor depends on the aspect only
CLIP_LEVEL = 254                     # S64 (v3.1): a pixel is clipped when any channel is >= 254 in 8-bit sRGB


def mh_env_path():
    if MH_ENV not in sys.path:
        sys.path.append(MH_ENV)       # appended: the worker's own modules stay first


def env_draw():
    mh_env_path()
    import env_draw as D
    return D


# ---------------------------------------------------------------------------------------------- frame and floors
def frame_json(frame):
    c, s, e = frame
    return {'ctr': [float(x) for x in c], 'span': float(s), 'eyes': [[float(x) for x in v] for v in e]}


def frame_geom(held):
    """photostyle._FACE_GEOM's form (numpy arrays) of a held frame."""
    import numpy as np
    return (np.array(held['ctr'], np.float64), float(held['span']),
            tuple(np.array(v, np.float64) for v in held['eyes']))


def head_topology(head):
    """(fs, fv, tris, loops) of head_lod0, read from Blender's mesh (polygon order by loop_start)."""
    import numpy as np
    from prim import bust_edge as BE
    me = head.meshes['head_lod0_mesh'].data
    n = len(me.polygons)
    ls, lt = np.empty(n, np.int64), np.empty(n, np.int64)
    me.polygons.foreach_get('loop_start', ls)
    me.polygons.foreach_get('loop_total', lt)
    vi = np.empty(len(me.loops), np.int64)
    me.loops.foreach_get('vertex_index', vi)
    o = np.argsort(ls, kind='stable')
    fs = lt[o]
    fv = np.concatenate([vi[s:s + t] for s, t in zip(ls[o], lt[o])])
    return fs, fv, BE.triangles(fs, fv), BE.boundary_loops(fs, fv)


def bust_of(scene):
    """The current head_lod0's cut edge and occluder (evaluated positions; matrix_world is the identity), cached per
    face rest."""
    import numpy as np
    from prim import bust_edge as BE
    key = (scene.face_rest_sha, scene.kind)
    if getattr(scene, '_bust', None) is not None and scene._bust[0] == key:
        return scene._bust[1]
    if getattr(scene, '_topo', None) is None:
        scene._topo = head_topology(scene.head)
    fs, fv, tris, loops = scene._topo
    meshes, _ = scene.eval_local(armature=True)
    V = np.asarray(meshes['head_lod0_mesh'], np.float64)
    b = BE.Bust(V, fs, fv, tris=tris, loops=loops)
    scene._bust = (key, b)
    return b


def floors(scene, held, cs):
    """{view: {'floor', 'floor_cons'}} of the five named views on the held frame, the slots' lens and framing."""
    from prim import bust_edge as BE
    from prim import camera as PC
    b = bust_of(scene)
    W, H = FLOOR_FRAME
    out = {}
    for v in NAMED:
        spec = PC.photostyle_spec(cs, PC.view_dir(cs, v))
        fl = BE.floor_search(b, BE.Cam.of_spec(held['ctr'], held['span'], spec, W, H))
        out[v] = {'floor': fl['floor'], 'floor_cons': fl['floor_cons']}
    return out


def resolve_held(scene, cs):
    """S56: the frame and floors at resolution (the first render after the slots or the world kind changed)."""
    held = frame_json(scene.head.frame)
    held['floors'] = floors(scene, held, cs)
    held['face_rest_sha'] = scene.face_rest_sha
    return held


def edge_in_frame(scene, held, spec, W, H, f):
    """(# cut-edge samples in frame, # in frame and visible) on the CURRENT mesh at the shot's camera."""
    from prim import bust_edge as BE
    return BE.edge_at(bust_of(scene), BE.Cam.of_spec(held['ctr'], held['span'], spec, W, H), f)


# ---------------------------------------------------------------------------------------------- camera
def place_camera(env, spec, res, held):
    """photostyle._camera on the held frame (the generator's code path); _FACE_GEOM is put back after. The camera's
    rotation_mode goes back to 'XYZ' first (review NIT 12): a replay or match set the record's mode, and photostyle
    writes rotation_euler only (Blender converts the rotation on a mode change, so the reset comes before it)."""
    import photostyle
    cam = getattr(env, 'camera', None)
    if cam is not None and cam.rotation_mode != 'XYZ':
        cam.rotation_mode = 'XYZ'
    keep = photostyle._FACE_GEOM
    photostyle._FACE_GEOM = frame_geom(held)
    try:
        return photostyle._camera(env, spec, res)
    finally:
        photostyle._FACE_GEOM = keep


def camera_dict(env, spec, dist):
    """The resolved camera, exact (float32 values as Python floats: a replay sets the same bytes)."""
    cam = env.camera
    cd = cam.data
    return {'location': [float(x) for x in cam.location], 'rotation_euler': [float(x) for x in cam.rotation_euler],
            'rotation_mode': cam.rotation_mode, 'lens_mm': float(cd.lens),
            'sensor': [cd.sensor_fit, float(cd.sensor_width), float(cd.sensor_height)],
            'shift': [float(cd.shift_x), float(cd.shift_y)], 'clip': [float(cd.clip_start), float(cd.clip_end)],
            'dof': {'use': bool(cd.dof.use_dof), 'focus_m': float(cd.dof.focus_distance),
                    'fstop': float(cd.dof.aperture_fstop), 'blades': int(cd.dof.aperture_blades)},
            'spec': dict(spec), 'distance_m': float(dist)}


def camera10(cd):
    """api.json shot.record camera: location (3), rotation (3), focal_mm, sensor_mm, shift_x, shift_y."""
    return cd['location'] + cd['rotation_euler'] + [cd['lens_mm'], cd['sensor'][2]] + cd['shift']


def replay_camera(env, rec, res):
    """Set the camera from a record (S68: rebuild reads the recorded camera and never frames again)."""
    cam_rec = rec['camera']
    place_camera(env, cam_rec['spec'], res, rec['held'])          # makes the camera object and the resolution
    cam = env.camera
    cd = cam.data
    cam.rotation_mode = cam_rec['rotation_mode']
    cam.location = cam_rec['location']
    cam.rotation_euler = cam_rec['rotation_euler']
    cd.lens = cam_rec['lens_mm']
    cd.sensor_fit, cd.sensor_width, cd.sensor_height = cam_rec['sensor']
    cd.shift_x, cd.shift_y = cam_rec['shift']
    cd.clip_start, cd.clip_end = cam_rec['clip']
    d = cam_rec['dof']
    cd.dof.use_dof, cd.dof.focus_distance, cd.dof.aperture_fstop = d['use'], d['focus_m'], d['fstop']
    cd.dof.aperture_blades = d['blades']
    return float(cam_rec['distance_m'])


def projection(env, held, nose_tip):
    """mh_render.cam_info at the held centre and the current nose tip (mm per pixel, pixel positions)."""
    import mh_render as R
    pts = {'face_ctr': held['ctr'], 'nose_tip': nose_tip}
    info = R.cam_info(env, env.camera, pts)
    return {k: info[k] for k in sorted(info) if k.startswith(('mm_per_px_', 'px_'))}


# ---------------------------------------------------------------------------------------------- light
def env_prims(scene):
    """P3's EnvPrims when the env step made one (scene.env_prims), else a local one on the stage scene (the M0 studio
    rig: white balance only)."""
    p = getattr(scene, 'env_prims', None)
    if p is not None:
        return p, True
    mh_env_path()
    import env_prims as EP
    return EP.EnvPrims(scene.stage.env, target=tuple(float(x) for x in scene.stage.ctr)), False


def p3_meter():
    """P3's prim/env.meter(prims, cam_yaw, cam_pitch, eps), or None before P3's stage C lands."""
    try:
        from prim import env as PE
    except ImportError:
        return None
    return getattr(PE, 'meter', None)


def exposure(scene, d, cs, seed, replay):
    """{'ev', 'ev_meter', 'eps', 'ev_offset', 'ev_clipped', 'face_box', 'metered'}; ev = what the frame uses."""
    D = env_draw()
    box = [float(x) for x in D.FACE_BOX]
    if replay is not None:
        return {'ev': float(replay['ev']), 'ev_meter': replay.get('ev_meter'), 'eps': replay.get('eps'),
                'ev_offset': replay.get('ev_offset'), 'ev_clipped': bool(replay.get('ev_clipped')),
                'face_box': replay.get('face_box', box), 'metered': False}
    off = float(cs['ev'])
    meter = p3_meter()
    prims, from_p3 = env_prims(scene)
    if from_p3 and meter is not None:
        import random
        mh_env_path()
        import env_meter
        eps = float(env_meter.draw_eps(random.Random(seed)))
        # 22 Nov 2026 (R3b next draw): the exposure noise narrowed and floored (prim/env.py EPS_*): mh_env's draw
        # scaled to the narrower sigma, then kept inside EPS_FLOOR_EV .. EPS_CLIP_EV
        from prim import env as PE2
        eps = round(max(PE2.EPS_FLOOR_EV, min(PE2.EPS_CLIP_EV, eps * PE2.EPS_SIGMA_EV / env_meter.EPS_SIGMA_EV)), 4)
        m = meter(prims, d['yaw'], d['pitch'], eps)
        ev0 = float(m['ev'])
        return {'ev': ev0 + off, 'ev_meter': ev0, 'eps': float(m['eps']), 'ev_offset': off,
                'ev_clipped': bool(m['ev_clipped']), 'face_box': [float(x) for x in m['face_box']], 'metered': True}
    ev0 = float(scene.stage.ev)
    return {'ev': ev0 + off, 'ev_meter': None, 'eps': None, 'ev_offset': off, 'ev_clipped': False, 'face_box': box,
            'metered': False}


def white_balance(scene, wb):
    """S58/S65: camera.white_balance (EnvPrims.camera_white_balance) with the clamped kelvin; returns what Blender
    holds after it."""
    prims, _from_p3 = env_prims(scene)
    prims.camera_white_balance(wb['kelvin_applied'], reference_k=wb['reference_k'], tint_offset=wb['tint_offset'])
    vs = scene.stage.env.view_settings
    on = bool(vs.use_white_balance)
    return {'use_white_balance': on, 'blender_temperature_k': float(vs.white_balance_temperature) if on else None,
            'blender_tint': float(vs.white_balance_tint) if on else None}


# ---------------------------------------------------------------------------------------------- after the render
def clip_shares(path, box):
    """S64: the share of pixels with any channel >= 254 in the 8-bit sRGB output, over the frame and inside the
    face box (pixels, origin top-left). The PNG's 8-bit values are read back exactly (round(x * 255))."""
    import bpy
    import numpy as np
    im = bpy.data.images.load(path, check_existing=False)
    try:
        w, h = im.size
        px = np.empty(w * h * 4, np.float32)
        im.pixels.foreach_get(px)
    finally:
        bpy.data.images.remove(im)
    clip = clipped(px.reshape(h, w, 4)[::-1, :, :3])                  # Blender rows run bottom-up
    out = {'clipped_share': round(float(clip.mean()), 6), 'face_clipped_share': None}
    if box:
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, max(x1, x0 + 1)), min(h, max(y1, y0 + 1))
        if x1 > x0 and y1 > y0:
            out['face_clipped_share'] = round(float(clip[y0:y1, x0:x1].mean()), 6)
    return out


def clipped(rgb01):
    """[h, w] bool: any channel >= 254 of 255 (the 8-bit values read back exactly from the 0-1 floats)."""
    import numpy as np
    return (np.rint(np.asarray(rgb01, np.float64) * 255.0) >= CLIP_LEVEL).any(-1)


def numpy_blender():
    import numpy as np
    from prim import camera as PC
    return PC.numpy_text(np)
