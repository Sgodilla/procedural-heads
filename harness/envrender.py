"""Environment-owned rendering. Every image the harness returns comes from a separate scene that the environment
builds fresh for each call: its own camera, lights, world and render settings. The agent's own cameras and lights
are never used, so moving the camera or adding a flattering light cannot change what the environment sees.

Preset names say which side of the character the camera sees. The character faces -Y (Blender's front view);
'left' means the character's left side (+X).
"""
import math
import os
import time
import bpy
from mathutils import Matrix, Vector

from sceneinfo import character_objects

ENV_SCENE = '__ENV__'
# name: (azimuth deg, elevation deg, framing)
PRESETS = {
    'front': (0, 5, 'body'), 'q34_left': (35, 5, 'body'), 'q34_right': (-35, 5, 'body'),
    'profile_left': (90, 5, 'body'), 'profile_right': (-90, 5, 'body'), 'back': (180, 5, 'body'),
    'head_front': (0, 3, 'head'), 'head_q34_left': (35, 3, 'head'), 'head_q34_right': (-35, 3, 'head'),
    'head_profile_left': (90, 3, 'head'), 'head_profile_right': (-90, 3, 'head'), 'head_back': (180, 3, 'head'),
    # Scoring-only views (held out from the agent's render tool): in-between angles, camera slightly higher.
    # Face close-ups (brows to chin, about 0.36 mm/px at 512 px instead of about 0.83): same lights as the head views.
    'face_front': (0, 3, 'face'), 'face_q34_left': (35, 3, 'face'), 'face_q34_right': (-35, 3, 'face'),
    'eval_head_l20': (20, 9, 'head'), 'eval_head_r20': (-20, 9, 'head'), 'eval_head_l55': (55, 6, 'head'),
    'eval_body_l20': (20, 9, 'body'), 'eval_body_r50': (-50, 6, 'body'),
}
SCORING_ONLY = {p for p in PRESETS if p.startswith('eval_')}
LIGHTS = ('studio', 'lowkey', 'flat')
ENERGY = 190.0  # key-light watts at 3 m, scaled with distance squared; an 18% grey card facing the camera reads L* 50 (studio)


def engine_id(name):
    items = bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items.keys()
    name = name.lower()
    if name == 'cycles':
        return 'CYCLES'
    if name == 'workbench':
        return 'BLENDER_WORKBENCH'
    if name == 'eevee':
        for k in ('BLENDER_EEVEE', 'BLENDER_EEVEE_NEXT'):
            if k in items:
                return k
    raise ValueError(f'unknown engine {name!r}; use cycles, eevee or workbench')


_GPU_STATE = {}


def setup_cycles_device(want):
    """want: 'CPU' or 'GPU'. Returns the device actually used."""
    if want != 'GPU':
        return 'CPU'
    if 'ok' in _GPU_STATE:
        return 'GPU' if _GPU_STATE['ok'] else 'CPU'
    try:
        prefs = bpy.context.preferences.addons['cycles'].preferences
        for kind in ('OPTIX', 'CUDA'):
            try:
                prefs.compute_device_type = kind
            except TypeError:
                continue
            prefs.get_devices()
            devs = [d for d in prefs.devices if d.type == kind]
            if devs:
                for d in prefs.devices:
                    d.use = d.type == kind
                _GPU_STATE.update(ok=True, kind=kind)
                return 'GPU'
    except Exception:
        pass
    _GPU_STATE['ok'] = False
    return 'CPU'


def _bounds(objs):
    dg = bpy.context.evaluated_depsgraph_get()
    pts = []
    for o in objs:
        if o.type == 'ARMATURE':
            continue
        oe = o.evaluated_get(dg)
        mw = oe.matrix_world
        pts.extend(mw @ Vector(c) for c in oe.bound_box)
    if not pts:
        return Vector((-0.3, -0.3, 0)), Vector((0.3, 0.3, 1.8))
    mn = Vector((min(p[i] for p in pts) for i in range(3)))
    mx = Vector((max(p[i] for p in pts) for i in range(3)))
    return mn, mx


def purge_env():
    """Remove the environment scene and every __env_ datablock, so nothing the agent could have edited survives."""
    sc = bpy.data.scenes.get(ENV_SCENE)
    if sc is not None:
        bpy.data.scenes.remove(sc)
    for coll in (bpy.data.objects, bpy.data.lights, bpy.data.cameras, bpy.data.worlds):
        for d in list(coll):
            if d.name.startswith('__env_'):
                coll.remove(d)


def _env_scene():
    purge_env()
    env = bpy.data.scenes.new(ENV_SCENE)
    vs = env.view_settings
    for vt in ('AgX', 'Filmic', 'Standard'):
        try:
            vs.view_transform = vt
            break
        except TypeError:
            continue
    try:
        vs.look = 'None'
    except TypeError:
        pass
    vs.exposure, vs.gamma = 0.0, 1.0
    vs.use_curve_mapping = False
    try:
        env.display_settings.display_device = 'sRGB'
    except TypeError:
        pass
    env.render.use_compositing = False
    env.render.use_sequencer = False
    return env


def _new_obj(env, name, data):
    o = bpy.data.objects.new(name, data)
    env.collection.objects.link(o)
    return o


def _aim(o, target):
    o.rotation_euler = (target - o.location).to_track_quat('-Z', 'Y').to_euler()


def _lights(env, kind, ctr, height, az_offset=0.0):
    d = max(height, 0.5) * 1.8
    rigs = {
        'studio': (('key', 40, 35, 1.0), ('fill', -55, 15, 0.35), ('rim', 160, 40, 0.6)),
        'lowkey': (('key', 75, 20, 1.0), ('rim', -150, 35, 0.3)),
        'flat': (),
    }[kind]
    for o in [o for o in env.collection.objects if o.type == 'LIGHT']:
        bpy.data.objects.remove(o)
    for name, az, el, rel in rigs:
        ld = bpy.data.lights.get(f'__env_{name}') or bpy.data.lights.new(f'__env_{name}', 'AREA')
        ld.size = max(height, 0.5) * 0.8
        ld.energy = ENERGY * rel * (d / 3.0) ** 2
        lo = _new_obj(env, f'__env_{name}', ld)
        a, e = math.radians(az + az_offset), math.radians(el)
        lo.location = ctr + Vector((math.sin(a) * math.cos(e) * d, -math.cos(a) * math.cos(e) * d, math.sin(e) * d))
        _aim(lo, ctr)
    w = bpy.data.worlds.get('__env_world') or bpy.data.worlds.new('__env_world')
    w.use_nodes = True
    bg = w.node_tree.nodes.get('Background')
    level = {'studio': 0.35, 'lowkey': 0.06, 'flat': 2.0}[kind]
    bg.inputs[0].default_value = (0.5, 0.5, 0.52, 1)
    bg.inputs[1].default_value = level
    env.world = w


_LMK68 = None


def _face_frame(objs):
    """Centre and frame height of the face from the ICT head's 68 landmark vertices (brows to chin plus a margin),
    or None when the character has no ICT head."""
    global _LMK68
    head = next((o for o in objs if o.name == 'ICT_Head' and o.type == 'MESH'), None)
    if head is None:
        return None
    if _LMK68 is None:
        import json
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets', 'ict', 'landmarks68_calibrated.json')
        _LMK68 = json.load(open(p))['landmarks68']
    dg = bpy.context.evaluated_depsgraph_get()
    ev = head.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        P = [head.matrix_world @ me.vertices[i].co for i in _LMK68]
    finally:
        ev.to_mesh_clear()
    top, chin = max(q.z for q in P[17:27]), P[8].z
    xs, ys = [q.x for q in P], [q.y for q in P]
    span = max(top - chin, 0.05)
    ctr = Vector(((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, (top + chin) / 2 + 0.10 * span))
    return ctr, 1.55 * span


def _rodrigues(r):
    r = [float(x) for x in r]
    th = math.sqrt(sum(x * x for x in r))
    if th < 1e-12:
        return Matrix.Identity(3)
    k = [x / th for x in r]
    K = Matrix(((0, -k[2], k[1]), (k[2], 0, -k[0]), (-k[1], k[0], 0)))
    return Matrix.Identity(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)


def camera_matrix(c):
    """OpenCV camera (x_cam = R x_world + t; x right, y down, z forward; fit_head.py's per-photo pose, whose model
    frame is the scene's world frame) -> Blender camera-to-world matrix (camera looks down its -Z, +Y up)."""
    R = _rodrigues(c['rvec'])
    t = Vector([float(x) for x in c['tvec']])
    Rt = R.transposed()
    C = -(Rt @ t)
    Rw = Rt @ Matrix(((1, 0, 0), (0, -1, 0), (0, 0, -1)))
    M = Rw.to_4x4()
    M.translation = C
    return M


def render(out_dir, presets=('front',), engine='cycles', res=512, samples=64, light='studio', device='CPU',
           objects=None, prefix='', light_az=0.0, denoise=True, denoise_gpu=None, adaptive=True, cameras=None):
    """Render the agent scene's character from environment presets. Returns {preset: {path, seconds}}.
    light_az rotates the whole light rig about the vertical axis (degrees); scoring uses it to vary the lighting.
    Cycles only: denoise, denoise_gpu (None = Blender's default for the device), adaptive (adaptive sampling).
    cameras: {name: {rvec, tvec, focal, width, height[, cx, cy]}} extra views from photo cameras estimated by
    fit_head.py (env v2 compare: the head seen from each reference photo's own pose); the longest image side = res."""
    src = bpy.context.scene
    if src.name == ENV_SCENE:
        raise RuntimeError('the agent scene is the environment scene')
    for p in presets:
        if p not in PRESETS:
            raise ValueError(f'unknown preset {p!r}; choose from {sorted(PRESETS)}')
    for name, c in (cameras or {}).items():
        if not all(k in c for k in ('rvec', 'tvec', 'focal', 'width', 'height')):
            raise ValueError(f'camera {name!r} needs rvec, tvec, focal, width and height')
    if light not in LIGHTS:
        raise ValueError(f'unknown light {light!r}; choose from {LIGHTS}')
    os.makedirs(out_dir, exist_ok=True)
    objs = objects if objects is not None else character_objects(src)
    face = _face_frame(objs) if any(PRESETS[p][2] == 'face' for p in presets) else None
    env = _env_scene()
    for o in objs:
        env.collection.objects.link(o)
    env.frame_current = src.frame_current
    eng = engine_id(engine)
    r = env.render
    r.engine = eng
    r.resolution_percentage = 100
    r.film_transparent = False
    r.image_settings.file_format = 'PNG'
    r.image_settings.color_mode = 'RGB'
    used_device = None
    if eng == 'CYCLES':
        used_device = setup_cycles_device(device)
        env.cycles.device = used_device
        env.cycles.samples = int(samples)
        env.cycles.use_denoising = bool(denoise)
        env.cycles.use_adaptive_sampling = bool(adaptive)
        if denoise_gpu is not None and hasattr(env.cycles, 'denoising_use_gpu'):
            env.cycles.denoising_use_gpu = bool(denoise_gpu)
    elif eng == 'BLENDER_WORKBENCH':
        env.display.shading.light = 'STUDIO'
        env.display.shading.color_type = 'MATERIAL'
    else:
        try:
            env.eevee.taa_render_samples = int(samples)
        except AttributeError:
            pass
    mn, mx = _bounds(objs)
    ctr, height = (mn + mx) / 2, max((mx - mn).z, 0.05)
    cd = bpy.data.cameras.get('__env_cam') or bpy.data.cameras.new('__env_cam')
    cd.lens, cd.sensor_width = 85, 36
    cd.sensor_fit, cd.shift_x, cd.shift_y = 'AUTO', 0.0, 0.0      # a photo camera (below) changes these
    cam = _new_obj(env, '__env_cam', cd)
    env.camera = cam
    fov = 2 * math.atan((cd.sensor_width / 2) / cd.lens)
    out = {}
    for p in presets:
        az, el, framing = PRESETS[p]
        if framing in ('head', 'face') and height > 0.6:
            hctr, hfh, hmargin = Vector((ctr.x, ctr.y, mx.z - 0.098 * height)), 0.20 * height, 1.0
        else:
            hctr, hfh, hmargin = ctr, height, 1.18
        if framing == 'face':
            fctr, fh, margin = (face[0], face[1], 1.0) if face else (hctr, hfh * 0.55, hmargin)
        else:
            fctr, fh, margin = hctr, hfh, hmargin
        _lights(env, light, hctr, hfh if framing in ('head', 'face') else height, float(light_az))
        dist = (fh / 2) / math.tan(fov / 2) * margin
        a, e = math.radians(az), math.radians(el)
        cam.location = fctr + Vector((math.sin(a) * math.cos(e) * dist, -math.cos(a) * math.cos(e) * dist,
                                      math.sin(e) * dist))
        _aim(cam, fctr)
        cd.clip_start, cd.clip_end = max(dist * 0.01, 0.01), dist * 10 + 10
        if framing in ('head', 'face'):
            r.resolution_x = r.resolution_y = int(res)
        else:
            r.resolution_x, r.resolution_y = int(res * 2 / 3) // 2 * 2, int(res)
        path = os.path.join(out_dir, f'{prefix}{p}.png')
        r.filepath = path
        t = time.time()
        bpy.ops.render.render(write_still=True, scene=env.name)
        out[p] = {'path': path, 'seconds': round(time.time() - t, 2)}
    if cameras:
        hctr, hfh = (Vector((ctr.x, ctr.y, mx.z - 0.098 * height)), 0.20 * height) if height > 0.6 else (ctr, height)
        _lights(env, light, hctr, hfh, float(light_az))
        for name, c in cameras.items():
            w, h = float(c['width']), float(c['height'])
            k = res / max(w, h)
            r.resolution_x, r.resolution_y = max(2, int(round(w * k))), max(2, int(round(h * k)))
            cam.matrix_world = camera_matrix(c)
            cd.sensor_fit, cd.sensor_width = 'HORIZONTAL', 36
            cd.lens = float(c['focal']) * 36 / w
            cd.shift_x = (w / 2 - float(c.get('cx', w / 2))) / w
            cd.shift_y = (float(c.get('cy', h / 2)) - h / 2) / w
            dist = (cam.matrix_world.translation - hctr).length
            cd.clip_start, cd.clip_end = max(dist * 0.01, 0.01), dist * 10 + 10
            path = os.path.join(out_dir, f'{prefix}{name}.png')
            r.filepath = path
            t = time.time()
            bpy.ops.render.render(write_still=True, scene=env.name)
            out[name] = {'path': path, 'seconds': round(time.time() - t, 2),
                         'resolution': [r.resolution_x, r.resolution_y]}
        cd.sensor_fit, cd.shift_x, cd.shift_y = 'AUTO', 0.0, 0.0
    view = env.view_settings.view_transform
    purge_env()
    return {'images': out, 'engine': eng, 'device': used_device, 'light': light, 'light_az': light_az, 'res': res,
            'samples': samples if eng != 'BLENDER_WORKBENCH' else None, 'view_transform': view}
