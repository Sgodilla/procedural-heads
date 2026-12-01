"""MetaHuman-in-Cycles trial renders (inside Blender 5.2.3). chargen mh_trial, 2026-11-10.

  blender -b --factory-startup -P mh_trial/blender/mh_render.py -- --manifest <ue_out>/mh01/manifest.json
          --out <renders>/mh01 [--ld-diag <skin_diag run>/<person>/diag.json] [--device GPU] [--spp 128]
          [--macro-spp 256] [--res 1024] [--only judged,close,side,back,nose,ear,macro] [--arms cur,off,F1,r05,r2,ue]
          [--skin-params params.json] [--ev meter|ld]

Same render path as skin_diag/render_diag.py: build the scene once (Persistent Data on), then render every panel from
it, changing only material inputs, lights and camera, and restoring the material after each variant. Tags, cameras and
light rigs are render_diag's, so a MetaHuman image and an LD image with the same tag are directly comparable:

  a_judged_*   the LD person's judged camera (diag.json 'spec': focal, f-stop, aspect, yaw/pitch/roll, face_frac,
               offset, face_y; DOF on the near eye) and the photostyle studio rig turned by the camera yaw
  a_close_*    the same camera with face_frac x 2, DOF off
  c_side_*     hard key (4 cm area light, 0.9 m, az +70, el 15), world 0.03, frontal 85 mm camera
  b_front_* / b_ear_*   back pair (az 160/200, el 15, 1 m, 3x key irradiance), world 0.35; frontal and 3/4 ear cameras
  b_nose_*     hard light from az -80 aimed at the nose tip, camera on +x
  f_macro_dn   100 mm lens, 51.2 mm field (0.05 mm/px at 1024), studio rig, macro spp
Arms (temporary patches): cur = the port as built; off = Subsurface Weight 0; F1 = constant F1 radius for the tone;
r05 / r2 = radius x 0.5 / x 2; ue = ld from the UE Subsurface Profile instead of Weyrich (only when the manifest has it).
Exposure: metered on the judged framing exactly as photostyle.render does (tiny Standard-view preview, median face
luminance -> EV for the spec's face target, LD1 rim rule on the albedo), then kept for every panel. --ev ld uses the LD
image's EV instead (same light, same exposure: a light-following comparison).
Outputs <out>/<tag>.png (16-bit, AgX + the spec's look) and <tag>.exr (multilayer, linear, AOVs v_rad, v_sssw, v_spec,
v_rough, v_coatw) and <out>/mh_diag.json.
"""
import json
import math
import os
import sys
import time
import traceback

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
HERE = os.path.dirname(os.path.abspath(__file__))
TRIAL = os.path.dirname(HERE)
ROOT = os.path.dirname(TRIAL)
for p in (HERE, os.path.join(ROOT, 'harness'), os.path.join(ROOT, 'photoreal')):
    if p not in sys.path:
        sys.path.insert(0, p)
import argparse  # noqa: E402

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402

import envrender  # noqa: E402
import photostyle  # noqa: E402
import mh_import  # noqa: E402
import mh_skin  # noqa: E402
import sss_calib  # noqa: E402

KEY_E = envrender.ENERGY * 1.0 * (0.9 / 3.0) ** 2          # photostyle studio key at 0.9 m = 17.1 W (as render_diag)
DEFAULT_SPEC = {'kind': 'camera', 'focal_mm': 85.0, 'fstop': 8.0, 'aspect': '3:4', 'yaw': 0.0, 'pitch': 2.0,
                'roll': 0.0, 'face_frac': 0.45, 'offset_x': 0.0, 'face_y': 0.45, 'face_target': 0.18,
                'look': 'AgX - Medium Contrast', 'flash': False}
FRONT = dict(kind='camera', focal_mm=85.0, fstop=16.0, aspect='3:4', yaw=0.0, pitch=2.0, roll=0.0, face_frac=0.6,
             offset_x=0.0, face_y=0.5, flash=False)


def parse():
    ap = argparse.ArgumentParser(prog='mh_render.py')
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--ld-diag', default='', help="LD person's diag.json (skin_diag run): judged spec, EV, cycles")
    ap.add_argument('--device', default='GPU', choices=['GPU', 'CPU'])
    ap.add_argument('--spp', type=int, default=128)
    ap.add_argument('--macro-spp', type=int, default=256)
    ap.add_argument('--res', type=int, default=1024)
    ap.add_argument('--only', default='')
    ap.add_argument('--arms', default='cur,off,F1,r05,r2,ue')
    ap.add_argument('--skin-params', default='', help='JSON overriding mh_skin.DEFAULTS')
    ap.add_argument('--ev', default='meter', choices=['meter', 'ld'])
    ap.add_argument('--use-dna', action='store_true')
    ap.add_argument('--threads', type=int, default=0, help='CPU threads (0 = Blender default)')
    ap.add_argument('--maps-override', default='', help='folder of maps (e.g. the 8K dcc_8k export) that replace the '
                    "manifest's maps of the same kind (classified by ue/mh_generate.classify)")
    a = ap.parse_args(argv)
    a.only = {x for x in a.only.split(',') if x}
    a.arms = [x for x in a.arms.split(',') if x]
    return a


# ------------------------------------------------------------------------------------------------ helpers (render_diag)
class Patch:
    """Temporary socket changes on the skin material; restore() puts links and defaults back exactly."""

    def __init__(self, nt):
        self.nt, self.ops, self.nodes = nt, [], []

    def _save(self, sock):
        dv = sock.default_value
        try:
            dv = tuple(dv)
        except TypeError:
            pass
        self.ops.append((sock, [lk.from_socket for lk in sock.links], dv))

    def const(self, sock, v):
        self._save(sock)
        for lk in list(sock.links):
            self.nt.links.remove(lk)
        sock.default_value = v

    def link(self, sock, from_socket):
        self._save(sock)
        for lk in list(sock.links):
            self.nt.links.remove(lk)
        self.nt.links.new(from_socket, sock)

    def vscale(self, sock, k):
        """sock <- (what fed sock) x k, for a vector input (linked or constant)."""
        if not sock.links:
            self.const(sock, tuple(float(x) * k for x in sock.default_value))
            return
        src = sock.links[0].from_socket
        m = self.nt.nodes.new('ShaderNodeVectorMath')
        m.operation = 'SCALE'
        m.inputs['Scale'].default_value = float(k)
        self.nodes.append(m)
        self.nt.links.new(src, m.inputs[0])
        self.link(sock, m.outputs['Vector'])

    def restore(self):
        for sock, froms, dv in reversed(self.ops):
            for lk in list(sock.links):
                self.nt.links.remove(lk)
            sock.default_value = dv
            for fs in froms:
                self.nt.links.new(fs, sock)
        for n in self.nodes:
            self.nt.nodes.remove(n)
        self.ops, self.nodes = [], []


def cam_info(env, cam, pts):
    from bpy_extras.object_utils import world_to_camera_view
    bpy.context.view_layer.update()
    env.view_layers[0].update()                     # the camera lives in the env scene: refresh its matrices
    rx, ry = env.render.resolution_x, env.render.resolution_y
    right = cam.matrix_world.to_3x3() @ Vector((1.0, 0.0, 0.0))
    out = {'lens_mm': round(cam.data.lens, 2), 'res': [rx, ry], 'dof': bool(cam.data.dof.use_dof),
           'location': [round(x, 4) for x in cam.location]}
    for k, p in pts.items():
        if p is None:
            continue
        p = Vector([float(x) for x in p])
        c0 = world_to_camera_view(env, cam, p)
        c1 = world_to_camera_view(env, cam, p + right * 0.01)
        d = math.hypot((c1.x - c0.x) * rx, (c1.y - c0.y) * ry)
        out[f'mm_per_px_{k}'] = round(10.0 / max(d, 1e-6), 4)
        out[f'px_{k}'] = [round(c0.x * rx, 1), round((1 - c0.y) * ry, 1)]
    return out


def manual_cam(env, target, az_deg, el_deg, field_mm, lens=85.0, res=(1024, 1024)):
    cam = env.camera
    cd = cam.data
    a, e = math.radians(az_deg), math.radians(el_deg)
    d = (field_mm * 1e-3) * lens / 24.0
    t = Vector([float(x) for x in target])
    cam.location = t + Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))) * d
    cam.rotation_euler = (t - cam.location).to_track_quat('-Z', 'Y').to_euler()
    cd.lens, cd.sensor_fit, cd.sensor_height, cd.sensor_width = lens, 'VERTICAL', 24.0, 36.0
    cd.shift_x = cd.shift_y = 0.0
    cd.dof.use_dof = False
    cd.clip_start, cd.clip_end = 0.01, 200.0
    env.render.resolution_x, env.render.resolution_y = res
    return d


def set_lights(env, ctr, rig, info):
    for o in [o for o in env.collection.objects if o.type == 'LIGHT']:
        bpy.data.objects.remove(o)
    c = Vector([float(x) for x in ctr])
    lights = []

    def bg(level):
        b = env.world.node_tree.nodes.get('Background') if env.world and env.world.node_tree else None
        if b is not None:
            b.inputs[1].default_value = level

    def area(name, az, el, dist, size, energy, tgt=None):
        ld = bpy.data.lights.new(f'__env_diag_{name}', 'AREA')
        ld.size, ld.energy = size, energy
        lo = envrender._new_obj(env, f'__env_diag_{name}', ld)
        a, e = math.radians(az), math.radians(el)
        t = c if tgt is None else Vector([float(x) for x in tgt])
        lo.location = t + Vector((math.sin(a) * math.cos(e) * dist, -math.cos(a) * math.cos(e) * dist, math.sin(e) * dist))
        envrender._aim(lo, t)
        lo.visible_camera = False
        lights.append({'name': name, 'az': az, 'el': el, 'dist_m': dist, 'size_m': size, 'energy_w': round(energy, 2)})
    envrender._lights(env, 'studio', c, 0.25, rig[1] if rig[0] == 'studio' else 0.0)   # world grey + studio rig
    if rig[0] == 'studio':
        info['lights'] = {'rig': 'photostyle studio', 'az_offset': rig[1], 'key': [40, 35, 1.0], 'fill': [-55, 15, 0.35],
                          'rim': [160, 40, 0.6], 'size_m': 0.4, 'dist_m': 0.9, 'key_w': round(KEY_E, 2), 'world': 0.35}
        return
    for o in [o for o in env.collection.objects if o.type == 'LIGHT']:
        bpy.data.objects.remove(o)
    if rig[0] == 'side':
        bg(0.03)
        area('side_key', 70.0, 15.0, 0.9, 0.04, KEY_E)
        info['lights'] = {'rig': 'hard side key', 'world': 0.03, 'lights': lights}
    elif rig[0] == 'nose':
        bg(0.03)
        area('nose_key', -80.0, 0.0, 0.9, 0.04, KEY_E, tgt=rig[1])
        info['lights'] = {'rig': 'hard light az -80 aimed at the nose tip; camera on +x', 'world': 0.03, 'lights': lights}
    elif rig[0] == 'back':
        bg(0.35)
        e = 3.0 * KEY_E * (1.0 / 0.9) ** 2
        area('back_a', 160.0, 15.0, 1.0, 0.15, e)
        area('back_b', 200.0, 15.0, 1.0, 0.15, e)
        info['lights'] = {'rig': 'back pair (3x key irradiance each), studio ambient world', 'world': 0.35, 'lights': lights}


def rim_target(base_rgb):
    """ld1/render_ld1.py _rim_target (v6.1 rim rule), copied: (albedo luminance / 0.30) ** 0.5 in [0.4, 1]."""
    lum = float(np.asarray(base_rgb, np.float64) @ np.array([0.2126, 0.7152, 0.0722]))
    return float(np.clip((lum / 0.30) ** 0.5, 0.4, 1.0))


def face_albedo(head, maps, L):
    """Median linear base colour of the skin texels under the front of the face (UVs of face polygons)."""
    m = maps.get('basecolor')
    if not m or not os.path.exists(m['path']):
        return None
    im = bpy.data.images.load(m['path'], check_existing=False)
    sm = im.copy()
    sm.scale(256, 256)
    px = np.empty(256 * 256 * 4, np.float32)
    sm.pixels.foreach_get(px)
    px = px.reshape(256, 256, 4)[..., :3]
    bpy.data.images.remove(sm)
    bpy.data.images.remove(im)
    if m.get('colorspace', 'sRGB') == 'sRGB':
        px = np.where(px <= 0.04045, px / 12.92, ((px + 0.055) / 1.055) ** 2.4)
    me = head.data
    uvl = me.uv_layers.active
    if uvl is None:
        return None
    Mw = np.array(head.matrix_world)
    ez = L['eye_plus_x'][2]
    cz = L['chin'][2]
    uvs = []
    for p in me.polygons:
        c = Mw @ np.array([*p.center, 1.0])
        if abs(c[0]) < 0.05 and cz + 0.01 < c[2] < ez + 0.015 and c[1] < L['eye_plus_x'][1] + 0.005:
            uvs.extend(uvl.data[li].uv[:] for li in p.loop_indices)
    if not uvs:
        return None
    uv = np.clip(np.array(uvs), 0, 0.9999)
    s = px[(uv[:, 1] * 256).astype(int), (uv[:, 0] * 256).astype(int)]
    return [round(float(x), 4) for x in np.median(s, 0)]


# ------------------------------------------------------------------------------------------------ main
def main():
    a = parse()
    t_all = time.time()
    os.makedirs(a.out, exist_ok=True)
    mfst = json.load(open(a.manifest))
    if a.maps_override:
        mfst['maps'] = dict(mfst.get('maps', {}), **override_maps(a.maps_override))
    ld = json.load(open(a.ld_diag)) if a.ld_diag and os.path.exists(a.ld_diag) else None
    spec = dict(DEFAULT_SPEC, **(ld['spec'] if ld else {}))
    params = json.load(open(a.skin_params)) if a.skin_params else {}
    sk = (mfst.get('spec') or {}).get('skin', {})
    params.setdefault('roughness_mult', float(sk.get('roughness', 1.0)))
    ue_mfp = ue_profile_ld(mfst)
    if ue_mfp:
        params.setdefault('ue_mfp_mm', ue_mfp)
    rec = {'manifest': a.manifest, 'id': mfst.get('id'), 'ld_diag': a.ld_diag or None, 'args': vars(a) | {'only': sorted(a.only)},
           'spec': {k: v for k, v in spec.items() if not str(k).startswith('_')}, 'renders': [], 'setups': {}}
    src = bpy.context.scene
    head, objs, info, (ctr, span, eyes) = mh_import.import_head(mfst, params, use_dna=a.use_dna)
    rec['import'] = info
    photostyle._FACE_GEOM = (np.asarray(ctr, np.float64), float(span), tuple(np.asarray(e, np.float64) for e in eyes))
    L = {k: (None if v is None else np.array(v)) for k, v in info['landmarks'].items()}
    env = envrender._env_scene()
    for o in objs:
        if o.name not in env.collection.objects:
            env.collection.objects.link(o)
    r = env.render
    r.engine = 'CYCLES'
    r.resolution_percentage = 100
    r.film_transparent = False
    r.use_persistent_data = True
    c = env.cycles
    c.device = envrender.setup_cycles_device(a.device)
    c.use_adaptive_sampling = True
    if a.threads:
        r.threads_mode, r.threads = 'FIXED', a.threads
    lc = (ld or {}).get('cycles') or {}
    if lc.get('bounces_max_diff_gloss_trans'):
        c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces = lc['bounces_max_diff_gloss_trans']
    if lc.get('clamp_direct_indirect'):
        c.sample_clamp_direct, c.sample_clamp_indirect = lc['clamp_direct_indirect']
    if 'adaptive_threshold' in lc:
        c.adaptive_threshold = float(lc['adaptive_threshold'])
    rec['cycles'] = {'device': c.device, 'bounces': [c.max_bounces, c.diffuse_bounces, c.glossy_bounces,
                                                     c.transmission_bounces], 'from_ld': bool(lc)}
    mat = bpy.data.materials[f"MH_Skin_{mfst.get('id', '')}"]
    nt = mat.node_tree
    b = next(n for n in nt.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled')
    # ---- AOVs: what reaches the BSDF
    vl = env.view_layers[0]

    def src_of(sock):
        if sock.links:
            return sock.links[0].from_socket
        v = nt.nodes.new('ShaderNodeValue' if not hasattr(sock.default_value, '__len__') else 'ShaderNodeCombineXYZ')
        if v.bl_idname == 'ShaderNodeValue':
            v.outputs[0].default_value = float(sock.default_value)
        else:
            for k in range(3):
                v.inputs[k].default_value = float(sock.default_value[k])
        return v.outputs[0]
    for nm, sock, typ in (('v_rad', b.inputs['Subsurface Radius'], 'COLOR'), ('v_sssw', b.inputs['Subsurface Weight'], 'VALUE'),
                          ('v_spec', b.inputs['Specular IOR Level'], 'VALUE'), ('v_rough', b.inputs['Roughness'], 'VALUE'),
                          ('v_coatw', b.inputs['Coat Weight'], 'VALUE')):
        if nm not in [x.name for x in vl.aovs]:
            ao = vl.aovs.add()
            ao.name, ao.type = nm, typ
        o = nt.nodes.new('ShaderNodeOutputAOV')
        o.aov_name = nm
        nt.links.new(src_of(sock), o.inputs['Color' if typ == 'COLOR' else 'Value'])
    # ---- albedo, face target, exposure
    alb = face_albedo(head, mfst.get('maps', {}), L)
    rec['face_albedo_linear'] = alb
    tgt = float(spec.get('face_target', 0.18))
    if 'face_target_v6' in spec and alb is not None:
        tgt = float(spec['face_target_v6']) * rim_target(alb)
    rec['face_target'] = round(tgt, 4)
    snapshot_rad = tuple(b.inputs['Subsurface Radius'].default_value)
    tone = tone_of(alb)
    rad_f1 = sss_calib.F1_CONSTANT_MM[tone]
    rec['f1'] = {'tone': tone, 'radius_mm': rad_f1}
    pts = {'face_ctr': ctr, 'nose_tip': L['nose_tip'], 'cheek_key_side': L['cheek_key_side'], 'ear_plus_x': L['ear_plus_x']}
    P = Patch(nt)
    ims = r.image_settings
    vs = env.view_settings

    def look():
        vs.view_transform = 'AgX'
        try:
            vs.look = spec.get('look', 'None')
        except TypeError:
            vs.look = 'None'

    def save_exr(path):
        try:
            ims.media_type = 'MULTI_LAYER_IMAGE'
            ims.file_format = 'OPEN_EXR_MULTILAYER'
            ims.color_depth = '16'
            ims.exr_codec = 'ZIP'
            bpy.data.images['Render Result'].save_render(path, scene=env)
        finally:
            ims.media_type, ims.file_format, ims.color_mode, ims.color_depth = 'IMAGE', 'PNG', 'RGB', '16'

    def shoot(tag, panel, setup, change, spp=None, denoise=True):
        c.samples = int(spp or a.spp)
        c.use_denoising = bool(denoise)
        ims.media_type, ims.file_format, ims.color_mode, ims.color_depth = 'IMAGE', 'PNG', 'RGB', '16'
        png = os.path.join(a.out, f'{tag}.png')
        r.filepath = png
        t = time.time()
        bpy.ops.render.render(write_still=True, scene=env.name)
        dt = time.time() - t
        save_exr(os.path.join(a.out, f'{tag}.exr'))
        rec['renders'].append({'tag': tag, 'panel': panel, 'setup': setup, 'change': change, 'spp': int(c.samples),
                               'denoise': bool(denoise), 'render_s': round(dt, 2), 'ev': float(vs.exposure),
                               'res': [r.resolution_x, r.resolution_y], 'view': [vs.view_transform, vs.look]})
        print('[mh_render]', mfst.get('id'), tag, f'{dt:.1f} s', flush=True)
        json.dump(rec, open(os.path.join(a.out, 'mh_diag.json'), 'w'), indent=1, default=str)

    arms = {
        'cur': (None, 'MetaHuman port as built'),
        'off': (lambda: P.const(b.inputs['Subsurface Weight'], 0.0), 'Subsurface Weight 0'),
        'F1': (lambda: P.const(b.inputs['Subsurface Radius'], rad_f1), f'constant F1 radius ({tone})'),
        'r05': (lambda: P.vscale(b.inputs['Subsurface Radius'], 0.5), 'Subsurface Radius x 0.5'),
        'r2': (lambda: P.vscale(b.inputs['Subsurface Radius'], 2.0), 'Subsurface Radius x 2'),
    }
    if ue_mfp:
        kue = [u / w for u, w in zip(ue_mfp, sss_calib.LD_WEYRICH_MM)]

        def _ue():
            src = b.inputs['Subsurface Radius']
            if src.links:
                m = nt.nodes.new('ShaderNodeVectorMath')
                m.operation = 'MULTIPLY'
                m.inputs[1].default_value = kue
                P.nodes.append(m)
                nt.links.new(src.links[0].from_socket, m.inputs[0])
                P.link(src, m.outputs['Vector'])
        arms['ue'] = (_ue, f'ld from the UE Subsurface Profile {ue_mfp} mm')

    def variant(tag, panel, setup, arm, **kw):
        fn, change = arms[arm]
        if fn is not None:
            fn()
        try:
            shoot(tag, panel, setup, change, **kw)
        finally:
            P.restore()

    def run_arms(prefix, panel, setup, allowed, **kw):
        for arm in a.arms:
            if arm in arms and arm in allowed:
                variant(f'{prefix}_{"on" if arm == "cur" else arm}', panel, setup, arm, **kw)

    def want(s):
        return not a.only or s in a.only
    yaw_rig = float((spec.get('studio_rig') or {}).get('az_offset_deg', spec.get('yaw', 0.0)))
    # judged framing: meter here; every panel keeps this EV
    cam, dist = photostyle._camera(env, spec, a.res)
    info_j = {}
    set_lights(env, ctr, ('studio', yaw_rig), info_j)
    ev_meter = meter(env, spec, tgt, a.out)
    ev = float(ld['ev']) if (a.ev == 'ld' and ld and 'ev' in ld) else ev_meter
    rec.update(ev_metered=round(ev_meter, 3), ev_used=round(ev, 3), ev_mode=a.ev, ev_ld=(ld or {}).get('ev'))
    look()
    vs.exposure = ev
    if want('judged'):
        rec['setups']['judged'] = dict(info_j, camera=cam_info(env, env.camera, pts))
        run_arms('a_judged', 'a', 'judged', {'cur', 'off', 'F1', 'ue'})
    snap = (env.camera.location.copy(), env.camera.rotation_euler.copy())
    if want('close'):
        s2 = dict(spec, face_frac=round(2.0 * float(spec['face_frac']), 4))
        photostyle._camera(env, s2, a.res)
        env.camera.data.dof.use_dof = False
        rec['setups']['close'] = dict(info_j, camera=cam_info(env, env.camera, pts), face_frac=s2['face_frac'])
        run_arms('a_close', 'a', 'close', {'cur', 'off', 'F1', 'ue'})
        P.const(b.inputs['Coat Weight'], 0.0)
        try:
            shoot('d_close_coat0', 'd', 'close', 'Coat Weight 0 (sharp lobe off)')
        finally:
            P.restore()
    if want('side'):
        photostyle._camera(env, FRONT, a.res)
        env.camera.data.dof.use_dof = False
        inf = {'camera': cam_info(env, env.camera, pts)}
        set_lights(env, ctr, ('side',), inf)
        rec['setups']['side'] = inf
        run_arms('c_side', 'c', 'side', {'cur', 'off', 'F1', 'r05', 'r2', 'ue'})
    if want('back'):
        photostyle._camera(env, dict(FRONT, face_frac=0.42, face_y=0.45), a.res)
        env.camera.data.dof.use_dof = False
        inf = {'camera': cam_info(env, env.camera, pts)}
        set_lights(env, ctr, ('back',), inf)
        rec['setups']['back_front'] = inf
        run_arms('b_front', 'b', 'back_front', {'cur', 'off', 'F1', 'ue'})
    if want('nose') and L.get('nose_tip') is not None:
        d = manual_cam(env, L['nose_tip'] + np.array([0.0, 0.012, 0.004]), 90.0, 0.0, 70.0, res=(a.res, a.res))
        inf = {'camera': dict(cam_info(env, env.camera, pts), az=90.0, el=0.0, field_mm=70.0, dist_m=round(d, 4))}
        set_lights(env, ctr, ('nose', L['nose_tip']), inf)
        rec['setups']['back_nose'] = inf
        run_arms('b_nose', 'b', 'back_nose', {'cur', 'off', 'F1', 'ue'})
    if want('ear'):
        d = manual_cam(env, L['ear_plus_x'], 55.0, 5.0, 110.0, res=(a.res, a.res))
        inf = {'camera': dict(cam_info(env, env.camera, pts), az=55.0, el=5.0, field_mm=110.0, dist_m=round(d, 4))}
        set_lights(env, ctr, ('back',), inf)
        rec['setups']['back_ear'] = inf
        run_arms('b_ear', 'b', 'back_ear', {'cur', 'off', 'F1', 'ue'})
    if want('macro') and L.get('ala_key_side') is not None and L.get('cheek_key_side') is not None:
        tg = 0.5 * (L['ala_key_side'] + L['cheek_key_side'])
        field = 0.05 * a.res
        d = manual_cam(env, tg, 30.0, 8.0, field, lens=100.0, res=(a.res, a.res))
        inf = {'camera': dict(cam_info(env, env.camera, dict(pts, macro_target=tg)), az=30.0, el=8.0, field_mm=field,
                              dist_m=round(d, 4))}
        set_lights(env, ctr, ('studio', 0.0), inf)
        rec['setups']['macro'] = inf
        variant('f_macro_dn', 'f', 'macro', 'cur', spp=a.macro_spp, denoise=True)
    env.camera.location, env.camera.rotation_euler = snap
    rec['total_s'] = round(time.time() - t_all, 1)
    rec['radius_default_socket'] = list(snapshot_rad)
    json.dump(rec, open(os.path.join(a.out, 'mh_diag.json'), 'w'), indent=1, default=str)
    print('@@MH_RENDER_DONE@@', mfst.get('id'), len(rec['renders']), 'renders', rec['total_s'], 's', flush=True)
    del src


def override_maps(folder):
    sys.path.insert(0, os.path.join(TRIAL, 'ue'))
    import mh_maps as mh_generate                                    # importable without unreal (plan mode)
    out = {}
    for r_, _, fs in os.walk(folder):
        for f in sorted(fs):
            k = mh_generate.classify(f)
            if k and k not in out and f.lower().endswith(('.png', '.exr', '.tga')):
                cs = 'sRGB' if k in ('basecolor', 'cm1', 'cm2', 'cm3', 'eyes_color', 'teeth_color', 'lashes_color') else 'Non-Color'
                out[k] = {'path': os.path.join(r_, f), 'colorspace': cs, 'source': 'override'}
    return out


def tone_of(alb):
    if alb is None:
        return 'medium'
    lum = 0.2126 * alb[0] + 0.7152 * alb[1] + 0.0722 * alb[2]
    return 'light' if lum > 0.30 else ('medium' if lum > 0.15 else 'dark')


def ue_profile_ld(mfst):
    """ld (mm) from the UE Subsurface Profile read in mh_generate (MFP colour x MFP distance, cm -> mm). TODO: the field
    names come from SubsurfaceProfileStruct (search extract); the world-unit-scale meaning is unverified, so the value
    is only used by the 'ue' arm and only when it lands in a plausible 0.2-10 mm range."""
    sp = mfst.get('sss_profile') or {}
    st = sp.get('settings') or {}
    try:
        col = st.get('mean_free_path_color')
        dist = float(st.get('mean_free_path_distance'))
        nums = [float(x) for x in str(col).replace('(', ' ').replace(')', ' ').replace(',', ' ').replace('=', ' ').split()
                if _isnum(x)][:3]
        ld = [x * dist * 10.0 for x in nums]
        return ld if len(ld) == 3 and all(0.2 <= x <= 10.0 for x in ld) else None
    except Exception:  # noqa: BLE001
        return None


def _isnum(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def meter(env, spec, target, out):
    """photostyle.render's metering, copied: tiny Standard-view preview, 8 spp, median linear luminance of the central
    face box -> EV = log2(target / lum) in [-6, 6]."""
    r = env.render
    vs = env.view_settings
    vs.view_transform, vs.look, vs.exposure = 'Standard', 'None', 0.0
    full = (r.resolution_x, r.resolution_y)
    r.resolution_x, r.resolution_y = max(16, full[0] // 10), max(16, full[1] // 10)
    env.cycles.samples, env.cycles.use_denoising = 8, False
    cd = env.camera.data
    dof = cd.dof.use_dof
    cd.dof.use_dof = False
    prev = os.path.join(out, '_meter.png')
    r.image_settings.file_format, r.image_settings.color_mode, r.image_settings.color_depth = 'PNG', 'RGB', '8'
    r.filepath = prev
    bpy.ops.render.render(write_still=True, scene=env.name)
    px, w, h = photostyle._meter(env, prev)
    os.remove(prev)
    lin = np.where(px <= 0.04045, px / 12.92, ((px + 0.055) / 1.055) ** 2.4)
    lum = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    fx, fy = 0.5 + float(spec['offset_x']), 1 - float(spec['face_y'])
    bw, bh = 0.18 * min(w, h) / w, 0.18 * min(w, h) / h
    x0, x1 = int((fx - bw) * w), int((fx + bw) * w)
    y0, y1 = int((fy - bh) * h), int((fy + bh) * h)
    face_lum = float(np.median(lum[max(0, y0):max(y0 + 1, y1), max(0, x0):max(x0 + 1, x1)]))
    cd.dof.use_dof = dof
    r.resolution_x, r.resolution_y = full
    r.image_settings.color_depth = '16'
    return float(np.clip(math.log2(float(target) / max(face_lum, 1e-5)), -6, 6))


if __name__ == '__main__':
    try:
        main()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print('@@MH_RENDER_FAIL@@', flush=True)
        sys.exit(1)
