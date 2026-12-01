"""Cycles renderer for the likeness work (runs inside Blender 5.2.3; scene_server worker for the head and parts).

  blender -b --factory-startup -t 6 --python-exit-code 1 -P lk_render.py -- --spec JOB.json

JOB.json: {template, lib, out_dir, heads: [{name, rest_npy, clay, eyes, hair, brows, skin, albedo_png, env, views}]}
  skin        {'index', 'tone', ...} a library skin set (pores, roughness, scatter maps; base colour too unless
              albedo_png is given)
  albedo_png  optional: the head's own base colour map in DiffuseUV layout (photo-painted); it feeds the BSDF's Base
              Color and the SSS radius (every reader of the library's base colour feed)
  clay        true: grey material override, no hair, brows, lashes or eye shell
  views       [{name, cam: {W, H, R, t, f}, center, scale}] the fitted OpenCV camera (X_cam = R (X - center) + t, DNA
              cm) rendered at scale * (W, H); or {name, yaw, pitch, ...} for the worker's own camera
"""
import argparse
import hashlib
import json
import os
import sys
import time

import bpy
import numpy as np

CHARGEN = os.path.expandvars('${CHARGEN_REPO}')
SS = os.path.join(CHARGEN, 'scene_server')
for p in (SS, os.path.join(CHARGEN, 'mh_hair'), os.path.join(CHARGEN, 'mh_hair2')):
    if p not in sys.path:
        sys.path.insert(0, p)

import worker  # noqa: E402
from prim import camera as PC  # noqa: E402
from prim import eyes as PE  # noqa: E402
from prim import hair as PH  # noqa: E402
from prim import hair_build as HB  # noqa: E402
from prim import skinlib as SKL  # noqa: E402
from prim import skinspec as SKS  # noqa: E402

A = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])     # DNA (x, y up, z front) -> Blender (x, -z, y)


def parse_args():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', required=True)
    return ap.parse_args(argv)


def set_camera(env, view):
    from mathutils import Matrix
    cam = env.camera
    c = view['cam']
    R = np.array(c['R'], np.float64)
    t = np.array(c['t'], np.float64)
    ctr = np.array(view['center'], np.float64)
    C = ctr - R.T @ t                                         # camera centre, DNA cm
    cols = np.stack([R[0], -R[1], -R[2]], 1)                  # Blender camera axes in DNA
    Rb = A @ cols
    M = np.eye(4)
    M[:3, :3] = Rb
    M[:3, 3] = 0.01 * (A @ C)
    cam.matrix_world = Matrix(M.tolist())
    s = float(view.get('scale', 1.0))
    W, H = int(round(c['W'] * s)), int(round(c['H'] * s))
    r = env.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = W, H, 100
    r.pixel_aspect_x = r.pixel_aspect_y = 1.0
    cd = cam.data
    cd.type = 'PERSP'
    cd.sensor_fit = 'HORIZONTAL'
    cd.sensor_width = 36.0
    cd.lens = float(c['f']) * 36.0 / float(c['W'])
    cd.shift_x = cd.shift_y = 0.0
    cd.clip_start = 0.01
    cd.clip_end = 100.0
    cd.dof.use_dof = False
    return W, H


def custom_albedo(scene, png):
    mat = scene.head.skin_material
    nt = mat.node_tree
    b = nt.nodes.get('skin_bsdf')
    src = b.inputs['Base Color'].links[0].from_socket
    readers = [lk.to_socket for lk in src.links]
    img = bpy.data.images.load(png, check_existing=False)
    img.colorspace_settings.name = 'sRGB'
    tex = nt.nodes.new('ShaderNodeTexImage')
    tex.name = tex.label = 'lk_albedo'
    tex.image = img
    tex.interpolation = 'Cubic'
    uv = nt.nodes.new('ShaderNodeUVMap')
    uv.uv_map = 'DiffuseUV'
    nt.links.new(uv.outputs['UV'], tex.inputs['Vector'])
    for s in readers:
        nt.links.new(tex.outputs['Color'], s)
    return len(readers)


def scale_sss(scene, mult):
    """Multiply the skin BSDF's subsurface weight (a photo-painted albedo already holds the skin's own scattering)."""
    nt = scene.head.skin_material.node_tree
    b = nt.nodes.get('skin_bsdf')
    sock = b.inputs['Subsurface Weight']
    m = nt.nodes.new('ShaderNodeMath')
    m.operation = 'MULTIPLY'
    m.inputs[1].default_value = float(mult)
    if sock.links:
        nt.links.new(sock.links[0].from_socket, m.inputs[0])
    else:
        m.inputs[0].default_value = sock.default_value
    nt.links.new(m.outputs['Value'], sock)


def build_head(scene, skinlib, h):
    rest_cm = np.load(h['rest_npy']).astype(np.float32)
    scene.write_face(rest_cm)
    scene.face_rest_sha = hashlib.sha256(rest_cm.tobytes()).hexdigest()
    scene._held_memo = None
    clay = bool(h.get('clay'))
    iris = dict(PE.DEFAULTS)
    iris.update(h.get('eyes') or {})
    scene.build_eyes({'version': PE.VERSION, 'iris': iris, 'pattern_sha256': None, 'occlusion': dict(PE.OCC_DEFAULT),
                      'world': PE.WORLD_VERSION, 'cornea': 'off'})
    hcfg = None if clay else h.get('hair')
    if hcfg is None:
        HB.remove_hair()
        scene.hair_tint = None
        hair_key = 'absent'
    else:
        hair_spec = {'version': PH.VERSION, 'style': hcfg['style'], 'seed': int(hcfg.get('seed', 0)),
                     'colour': {'melanin': float(hcfg['melanin']), 'redness': float(hcfg['redness']),
                                'grey_frac': float(hcfg.get('grey_frac', 0.0))}, 'lane': 'all'}
        hair_key = hashlib.sha256(json.dumps(hair_spec, sort_keys=True).encode()).hexdigest()
        scene.build_hair(hair_spec)
    bcfg = None if clay else h.get('brows')
    if bcfg is None:
        try:
            HB.remove_brows()
        except Exception:  # noqa: BLE001
            pass
        scene.brow_tint = None
        brows_key = 'absent'
    else:
        brows_spec = {'version': PH.BROWS_VERSION, 'colour': {'melanin': float(bcfg['melanin']),
                      'redness': float(bcfg['redness']), 'grey_frac': float(bcfg.get('grey_frac', 0.0))}, 'seed': 0}
        brows_key = hashlib.sha256(json.dumps(brows_spec, sort_keys=True).encode()).hexdigest()
        scene.build_brows(brows_spec)
    scfg = h['skin']
    slots = {('skin.set_texture', ()): {'index': int(scfg['index'])},
             ('skin.set_tone', ()): {'tone': scfg['tone']},
             ('skin.set_tone_offset', ()): {'lighter_share': float(scfg.get('lighter_share', 0.0)),
                                            'warmer_share': float(scfg.get('warmer_share', 0.0))},
             ('skin.set_oiliness', ()): {'share': float(scfg.get('oiliness', 0.5))},
             ('skin.set_detail', ()): {'strength': float(scfg.get('detail', 1.0))}}
    up = {'face': scene.face_rest_sha, 'hair': hair_key, 'brows': brows_key, 'beard': 'absent', 'top': 'absent'}
    recs = HB.local_tints(scene, up)
    spec = SKS.build_spec(slots, None, skinlib, records=recs)
    spec['up'] = up
    scene.build_skin(spec, recs)
    n = 0
    if h.get('albedo_png') and not clay:
        n = custom_albedo(scene, h['albedo_png'])
    if h.get('sss_mult') is not None and not clay:
        scale_sss(scene, h['sss_mult'])
    scene.build_env(h.get('env') or {'rig': 'studio', 'az_offset_deg': 20.0})
    return n


def orbit_frames(env, v, out_dir):
    """Turntable: the camera and every light turn together about the vertical axis through the head centre, so the
    picture is the same as the head turning in front of a fixed camera and fixed lights. Frames -> out_dir/<name>/."""
    from mathutils import Matrix
    o = v['orbit']
    ctr = 0.01 * (A @ np.array(v['center'], np.float64))
    objs = [env.camera] + [ob for ob in env.objects if ob.type == 'LIGHT']
    base = {ob.name: ob.matrix_world.copy() for ob in objs}
    fdir = os.path.join(out_dir, v['name'])
    os.makedirs(fdir, exist_ok=True)
    n = int(o['frames'])
    T0 = Matrix.Translation(tuple(-ctr))
    T1 = Matrix.Translation(tuple(ctr))
    try:
        for k in range(n):
            yaw = float(o.get('yaw0', 0.0)) + (float(o.get('yaw1', 360.0)) - float(o.get('yaw0', 0.0))) * k / n
            Rz = Matrix.Rotation(np.radians(yaw), 4, 'Z')
            for ob in objs:
                ob.matrix_world = T1 @ Rz @ T0 @ base[ob.name]
            env.render.filepath = os.path.join(fdir, f'f{k:04d}.png')
            bpy.ops.render.render(write_still=True, scene=env.name)
            if k % 10 == 0:
                print(f'  orbit {v["name"]} frame {k}/{n}', flush=True)
    finally:
        for ob in objs:
            ob.matrix_world = base[ob.name]


def render_view(scene, h, v, out_dir):
    env = scene.stage.env
    name = v['name']
    out_png = os.path.join(out_dir, f'{name}.png')
    clay = bool(h.get('clay'))
    # one small render through the worker sets the look, exposure and white balance for this head
    cs = dict(PC.DEFAULTS)
    cs.update({'yaw_deg': float(v.get('yaw', 0.0)), 'pitch_deg': float(v.get('pitch', 0.0)), 'roll_deg': 0.0,
               'focal_mm': float(v.get('focal_mm', 105.0)), 'face_frac': float(v.get('face_frac', 0.40)),
               'face_y': float(v.get('face_y', 0.47)), 'offset_x': 0.0, 'dof': False, 'ev': 0.0})
    scene.camera_spec = {'slots': cs, 'held': None, 'hdri_shot': False, 'policy': 'report',
                         'wb': {'kelvin_applied': 6500.0, 'reference_k': 6500.0, 'tint_offset': 0.0}}
    scene._held_memo = None
    pre = 'cam' in v
    worker.TIERS['CUSTOM'] = {'res': 160 if pre else int(v.get('res', 768)), 'spp': 4 if pre else int(v.get('spp', 64)),
                              'denoise': True, 'clay': False, 'adaptive': True}
    tmp = os.path.join(out_dir, f'_pre_{name}.png') if pre else out_png
    r = scene.render('CUSTOM', 'front', tmp, face_key=scene.face_rest_sha, parts={})
    ev = env.view_settings.exposure
    if not pre:
        return r
    W, H = set_camera(env, v)
    if 'ev' in v:
        env.view_settings.exposure = float(v['ev'])
        ev = float(v['ev'])
    c = env.cycles
    c.samples = int(v.get('spp', 96))
    c.use_adaptive_sampling = True
    c.use_denoising = True
    env.render.filepath = out_png
    vl = env.view_layers[0]
    hidden = []
    if clay:
        vl.material_override = scene.grey()
        for nme in ('eyelashes_lod0_mesh', 'eyeshell_lod0_mesh', 'eyeEdge_lod0_mesh'):
            o = scene.head.meshes.get(nme)
            if o is not None and not o.hide_render:
                o.hide_render = True
                hidden.append(o)
    try:
        t = time.time()
        if 'orbit' in v:
            orbit_frames(env, v, out_dir)
        else:
            bpy.ops.render.render(write_still=True, scene=env.name)
        secs = time.time() - t
    finally:
        vl.material_override = None
        for o in hidden:
            o.hide_render = False
    try:
        os.remove(tmp)
    except OSError:
        pass
    print(f'  rendered {name} {W}x{H} ev {ev:.2f} in {secs:.1f}s', flush=True)
    return {'path': out_png, 'ev': ev, 'secs': secs}


def main():
    a = parse_args()
    spec = json.load(open(a.spec))
    out_dir = spec['out_dir']
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    scene = worker.Scene({'device': spec.get('device', 'GPU'), 'lib': spec['lib'], 'out': out_dir, 'raw': out_dir})
    info = scene.load_template('mh', char=spec['template'])
    print(f'[lk_render] template {info["seconds"]}s device={info["device"]}', flush=True)
    skinlib = SKL.Library(os.path.join(spec['lib'], 'skins2k'), sha_fn=worker.file_sha256)
    for h in spec['heads']:
        th = time.time()
        n = build_head(scene, skinlib, h)
        print(f'[lk_render] head {h["name"]} built ({n} albedo readers) in {time.time() - th:.1f}s', flush=True)
        for v in h['views']:
            render_view(scene, h, v, out_dir)
    print(f'[lk_render] ALL DONE in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
