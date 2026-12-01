"""Photo-style references (notes/realism.md). Runs inside Blender after the head is built (head.sync()).

What it changes, all inside the environment scene or on the built head's own datablocks (rebuilt by head.sync):
  * light and background: a CC0 Poly Haven HDRI (assets/hdri) at a random rotation, visible behind the person,
    exposure metered on the face from a tiny preview render (centre-weighted metering, like a camera);
    optionally an on-camera flash
  * camera: phone (wide lens close up, deep focus) or camera (50-135 mm, shallow depth of field), random yaw, pitch,
    roll, framing offset and aspect ratio; focus on the near eye
  * clothing: a lofted torso garment from the neck down that hides the bust cut (crew neck to turtleneck), fabric
    material with weave and fold bump
  * skin: pores and fine bump, roughness variation, skin IOR 1.4
  * lashes: the ICT lash-card mesh (an opaque dark ring around each eye) is hidden; the strand lashes stay
  * view transform AgX with a random contrast look
Post-processing (noise, JPEG, white balance, vignetting, chromatic aberration) is photoreal/postfx.py.
"""
import hashlib
import json
import math
import os
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector

import envrender
from sceneinfo import character_objects

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HDRI_DIR = os.path.join(ROOT, 'assets', 'hdri')
# Optional folder with 8K copies of the same Poly Haven HDRIs (<name>_8k.hdr). Realism v4: the spec still
# names the 4K file, so every draw matches v3; only the loaded texture is sharper (backgrounds were upsampled 2-4x).
HDRI_HI = os.environ.get('CHARGEN_HDRI_HI', '')
_HDRI_MEAN = {}
LOOKS = ('AgX - Base Contrast', 'AgX - Medium Contrast', 'AgX - Medium High Contrast', 'AgX - Punchy')
CLOTH_RGB = [(0.02, 0.02, 0.02), (0.75, 0.75, 0.73), (0.25, 0.25, 0.26), (0.03, 0.05, 0.12), (0.10, 0.17, 0.30),
             (0.12, 0.14, 0.07), (0.25, 0.04, 0.05), (0.45, 0.38, 0.28), (0.55, 0.12, 0.10), (0.06, 0.20, 0.18),
             (0.50, 0.45, 0.60), (0.80, 0.62, 0.18), (0.14, 0.08, 0.05), (0.40, 0.48, 0.60)]


def hdri_list():
    mfst = json.load(open(os.path.join(HDRI_DIR, 'manifest.json')))
    return [dict(m, path=os.path.join(HDRI_DIR, m['file'])) for m in mfst]


def hdri_mean(path):
    """Cosine-weighted mean luminance of an equirectangular HDR (cached in HDRI_DIR/hdri_stats.json)."""
    if not _HDRI_MEAN:
        p = os.path.join(HDRI_DIR, 'hdri_stats.json')
        if os.path.exists(p):
            _HDRI_MEAN.update(json.load(open(p)))
    k = os.path.basename(path)
    if k not in _HDRI_MEAN:
        img = bpy.data.images.load(path, check_existing=True)
        w, h = img.size
        px = np.empty(w * h * 4, np.float32)
        img.pixels.foreach_get(px)
        px = px.reshape(h, w, 4)
        lum = 0.2126 * px[..., 0] + 0.7152 * px[..., 1] + 0.0722 * px[..., 2]
        lat = ((np.arange(h) + 0.5) / h - 0.5) * math.pi
        wt = np.cos(lat)[:, None]
        _HDRI_MEAN[k] = float((lum * wt).sum() / (wt.sum() * w))
    return _HDRI_MEAN[k]


def sample_spec(rng, hdris, style=1):
    """One photo's random settings (all plain numbers, saved next to the image). Style 3 settings come from a second
    generator seeded by the spec's own seed, so the shared draws (camera, light, garment colour) match style 1-2."""
    spec = _sample_spec12(rng, hdris)
    if style >= 3:
        r3 = np.random.default_rng([spec['seed'], 3])
        spec.update(style=3, frizz=round(float(r3.uniform(0.6, 1.4)), 3), flyaway=round(float(r3.uniform(0.005, 0.02)), 4))
        if r3.random() < 0.3:                                       # portrait setting: studio rig and a paper backdrop
            spec.update(setting='studio', backdrop=list(BACKDROPS[int(r3.integers(len(BACKDROPS)))]),
                        rig='studio' if r3.random() < 0.8 else 'lowkey', rig_az=round(float(r3.uniform(-60, 60)), 1),
                        backdrop_dist=round(float(r3.uniform(1.2, 2.0)), 2), flash=False)
            if os.environ.get('CHARGEN_STUDIO_HDRI'):
                # Realism v5: the fixed judge reads the synthetic rig + paper backdrop as a render (51% photo vs 73%
                # scene-lit on the same v3 draws); portraits instead use a real photo studio captured as an HDRI.
                st = [h for h in hdris if h.get('group') == 'studio'] or hdris
                r5 = np.random.default_rng([spec['seed'], 5])
                h = st[int(r5.integers(len(st)))]
                for k in ('backdrop', 'rig', 'rig_az', 'backdrop_dist'):
                    spec.pop(k, None)
                spec.update(setting='hdri', portrait_hdri=True, hdri=h['file'], hdri_group=h['group'],
                            hdri_rot=round(float(r5.uniform(0, 360)), 1), flash=False)
        else:
            spec['setting'] = 'hdri'
    return spec


def _sample_spec12(rng, hdris):
    kind = 'phone' if rng.random() < 0.55 else 'camera'
    if kind == 'phone':
        focal = float(rng.choice([26, 26, 35, 52, 77], p=[0.3, 0.2, 0.15, 0.25, 0.1]))
        fstop = float(rng.uniform(2.8, 4.5)) if focal >= 52 and rng.random() < 0.5 else float(rng.uniform(8, 16))
    else:
        focal = float(rng.choice([50, 85, 105, 135], p=[0.3, 0.35, 0.15, 0.2]))
        fstop = float(np.exp(rng.uniform(np.log(1.8), np.log(5.6))))
    aspect = str(rng.choice(['3:4', '1:1', '4:3', '2:3'], p=[0.5, 0.2, 0.15, 0.15]))
    h = hdris[int(rng.integers(len(hdris)))]
    return {
        'kind': kind, 'focal_mm': focal, 'fstop': round(fstop, 2), 'aspect': aspect,
        'yaw': round(float(np.clip(rng.normal(0, 22), -45, 45)), 1), 'pitch': round(float(np.clip(rng.normal(3, 6), -10, 18)), 1),
        'roll': round(float(rng.normal(0, 3)), 1), 'face_frac': round(float(rng.uniform(0.24, 0.42)), 3),
        'offset_x': round(float(rng.normal(0, 0.06)), 3), 'face_y': round(float(rng.uniform(0.36, 0.5)), 3),
        'hdri': h['file'], 'hdri_group': h['group'], 'hdri_rot': round(float(rng.uniform(0, 360)), 1),
        'flash': bool(kind == 'phone' and rng.random() < 0.12), 'face_target': round(float(rng.uniform(0.13, 0.26)), 3),
        'look': str(rng.choice(LOOKS)), 'garment_rgb': [round(float(c), 3) for c in CLOTH_RGB[int(rng.integers(len(CLOTH_RGB)))]],
        'collar_drop': round(float(rng.uniform(0.04, 0.085)), 3), 'build': round(float(rng.uniform(0.92, 1.1)), 3),
        'skin_rough': round(float(rng.uniform(0.40, 0.52)), 3), 'pore_strength': round(float(rng.uniform(0.15, 0.35)), 3),
        'seed': int(rng.integers(1 << 30)),
    }


# ----------------------------------------------------------------------------------------------- head-side fixes

def hide_lash_cards():
    o = bpy.data.objects.get('ICT_Lashes')
    if o is not None:
        o.hide_render = True


def photo_eyes():
    """Sclera about 20% darker than the tool renders' (0.78, 0.74, 0.70): with no eye-occlusion shading the
    eyes otherwise read as pasted on."""
    import head
    import headtools
    headtools.iris_material(tuple(head._STATE['iris_rgb']), sclera_rgb=(0.62, 0.58, 0.54))


def _unit_scale(obj):
    s = obj.matrix_world.to_scale()
    return 1.0 / max((s.x + s.y + s.z) / 3, 1e-9)            # object units per metre


def upgrade_skin(spec, coord='object'):
    """coord='rest' (G3 REST) reads the patterns' coordinates from the head's 'rest' attribute (neutral object-space
    positions, set by set_rest_attr) instead of Object coordinates, so pores and blotches stay on the skin when
    expressions move it. 'object' is v5."""
    head = bpy.data.objects['ICT_Head']
    m = head.active_material
    nt = m.node_tree
    b = next(n for n in nt.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled')
    for n in [n for n in nt.nodes if n.get('photostyle')]:
        nt.nodes.remove(n)
    u = _unit_scale(head)

    def node(kind, **kw):
        n = nt.nodes.new(kind)
        n['photostyle'] = True
        for k, v in kw.items():
            setattr(n, k, v)
        return n
    b.inputs['IOR'].default_value = 1.4
    tc = node('ShaderNodeTexCoord')
    co = tc.outputs['Object'] if coord != 'rest' else node('ShaderNodeAttribute', attribute_name='rest').outputs['Vector']
    vor = node('ShaderNodeTexVoronoi', feature='F1')
    vor.inputs['Scale'].default_value = 1100.0 / u           # pore cells about 0.9 mm
    vor.inputs['Randomness'].default_value = 0.9
    nt.links.new(co, vor.inputs['Vector'])
    pore = node('ShaderNodeMapRange')                         # dimple in the middle of each cell
    pore.inputs['From Min'].default_value, pore.inputs['From Max'].default_value = 0.0, 0.35
    pore.inputs['To Min'].default_value, pore.inputs['To Max'].default_value = 0.0, 1.0
    nt.links.new(vor.outputs['Distance'], pore.inputs['Value'])
    fine = node('ShaderNodeTexNoise')
    fine.inputs['Scale'].default_value = 3000.0 / u
    fine.inputs['Detail'].default_value = 3.0
    nt.links.new(co, fine.inputs['Vector'])
    mix = node('ShaderNodeMath', operation='MULTIPLY_ADD')    # height = pore * 0.7 + fine * 0.3 (approx.)
    mix.inputs[1].default_value = 0.7
    fine_s = node('ShaderNodeMath', operation='MULTIPLY')
    fine_s.inputs[1].default_value = 0.3
    nt.links.new(fine.outputs['Fac'], fine_s.inputs[0])
    nt.links.new(pore.outputs['Result'], mix.inputs[0])
    nt.links.new(fine_s.outputs[0], mix.inputs[2])
    bump = node('ShaderNodeBump')
    bump.inputs['Strength'].default_value = float(spec['pore_strength'])
    bump.inputs['Distance'].default_value = 0.0004 * u
    nt.links.new(mix.outputs[0], bump.inputs['Height'])
    nt.links.new(bump.outputs['Normal'], b.inputs['Normal'])
    tex = next((n for n in nt.nodes if n.bl_idname == 'ShaderNodeTexImage'), None)
    if tex is not None:                                       # blotchy redness and evenness, a few cm across
        cn = node('ShaderNodeTexNoise')
        cn.inputs['Scale'].default_value = 18.0 / u
        cn.inputs['Detail'].default_value = 3.0
        nt.links.new(co, cn.inputs['Vector'])
        cr = node('ShaderNodeMapRange')
        cr.inputs['From Min'].default_value, cr.inputs['From Max'].default_value = 0.35, 0.75
        nt.links.new(cn.outputs['Fac'], cr.inputs['Value'])
        cm = node('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY')
        csock = lambda socks, name: next(x for x in socks if x.name == name and x.type == 'RGBA')
        nt.links.new(cr.outputs['Result'], cm.inputs['Factor'])
        nt.links.new(tex.outputs['Color'], csock(cm.inputs, 'A'))
        csock(cm.inputs, 'B').default_value = (1.0, 0.9, 0.9, 1.0)
        fn = node('ShaderNodeTexNoise')                       # finer mottling, a few mm: breaks the even airbrushed look
        fn.inputs['Scale'].default_value = 160.0 / u
        fn.inputs['Detail'].default_value = 4.0
        nt.links.new(co, fn.inputs['Vector'])
        fr = node('ShaderNodeMapRange')
        fr.inputs['From Min'].default_value, fr.inputs['From Max'].default_value = 0.3, 0.7
        fr.inputs['To Min'].default_value, fr.inputs['To Max'].default_value = 0.93, 1.05
        nt.links.new(fn.outputs['Fac'], fr.inputs['Value'])
        fm = node('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY')
        fm.inputs['Factor'].default_value = 1.0
        nt.links.new(csock(cm.outputs, 'Result'), csock(fm.inputs, 'A'))
        cb = node('ShaderNodeCombineColor')
        nt.links.new(fr.outputs['Result'], cb.inputs[0])
        nt.links.new(fr.outputs['Result'], cb.inputs[1])
        nt.links.new(fr.outputs['Result'], cb.inputs[2])
        nt.links.new(cb.outputs[0], csock(fm.inputs, 'B'))
        nt.links.new(csock(fm.outputs, 'Result'), b.inputs['Base Color'])
    rn = node('ShaderNodeTexNoise')
    rn.inputs['Scale'].default_value = 35.0 / u               # oily / dry patches of a few cm
    rn.inputs['Detail'].default_value = 2.0
    nt.links.new(co, rn.inputs['Vector'])
    rr = node('ShaderNodeMapRange')
    r0 = float(spec['skin_rough'])
    rr.inputs['From Min'].default_value, rr.inputs['From Max'].default_value = 0.3, 0.7
    rr.inputs['To Min'].default_value, rr.inputs['To Max'].default_value = r0 - 0.08, r0 + 0.08
    nt.links.new(rn.outputs['Fac'], rr.inputs['Value'])
    nt.links.new(rr.outputs['Result'], b.inputs['Roughness'])


def _head_verts(head):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = head.evaluated_get(dg)
    me = ev.to_mesh()
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get('co', co)
    ev.to_mesh_clear()
    M = np.array(head.matrix_world)
    return (M[:3, :3] @ co.reshape(-1, 3).T).T + M[:3, 3]


def _lmk68():
    p = os.path.join(ROOT, 'assets', 'ict', 'landmarks68_calibrated.json')
    return json.load(open(p))['landmarks68']


def build_garment(spec, name='__photo_garment', coord='object'):
    """A lofted torso from the neck down: the top ring hugs the neck, then shoulders and chest; every ring encloses the
    bust's own vertices at that height (plus 5 mm), so the bust cut never shows."""
    old = bpy.data.objects.get(name)
    if old is not None:
        bpy.data.objects.remove(old)
    head = bpy.data.objects['ICT_Head']
    V = _head_verts(head)
    L = V[_lmk68()]
    chin = float(L[8, 2])
    z0 = chin - float(spec['collar_drop'])
    band = np.abs(V[:, 2] - z0) < 0.004
    neck = V[band & (V[:, 1] > L[:, 1].min() - 0.02)]
    if len(neck) < 20:
        neck = V[band]
    cx, cy = float(np.median(neck[:, 0])), float((neck[:, 1].min() + neck[:, 1].max()) / 2)
    T = 64
    th = np.linspace(0, 2 * math.pi, T, endpoint=False)
    dirs = np.c_[np.cos(th), np.sin(th)]

    def radial(P, c):
        if len(P) == 0:
            return np.zeros(T)
        d = P[:, :2] - c
        ang = (np.arctan2(d[:, 1], d[:, 0]) % (2 * math.pi)) / (2 * math.pi) * T
        r = np.linalg.norm(d, axis=1)
        out = np.zeros(T)
        np.maximum.at(out, ang.astype(int) % T, r)
        for _ in range(2):                                      # fill empty bins from their neighbours
            out = np.maximum(out, np.maximum(np.roll(out, 1), np.roll(out, -1)) * (out == 0))
        return np.maximum(out, np.maximum(np.roll(out, 1), np.roll(out, -1)))

    k = float(spec['build'])
    # (drop below the collar m, half-width m, half-depth m): neck, trapezius, shoulders, chest
    # trapezius slope about 20 deg from the collar, a fairly tight shoulder corner, then chest and arms
    prof = [(0.0, None, None, 2.0), (0.006, 0.068, 0.06, 2.2), (0.018, 0.1 * k, 0.07, 2.4),
            (0.035, 0.14 * k, 0.085, 2.6), (0.055, 0.172 * k, 0.098, 2.8), (0.075, 0.19 * k, 0.106, 2.8),
            (0.095, 0.197 * k, 0.11, 2.6), (0.13, 0.19 * k, 0.115, 2.4), (0.2, 0.175 * k, 0.118, 2.3),
            (0.35, 0.17 * k, 0.115, 2.3), (0.7, 0.165 * k, 0.11, 2.3)]
    rings = []
    zmin = float(V[:, 2].min())
    for i, (dz, a, bb, n) in enumerate(prof):
        z = z0 - dz
        c = np.array([cx, cy + min(0.012, dz * 0.4)])
        if a is None:
            r = radial(neck, c) + 0.004
        else:
            r = (np.abs(np.cos(th) / a) ** n + np.abs(np.sin(th) / bb) ** n) ** (-1 / n)
            if i == 1:
                r = np.maximum(r, rings[0][:, :2].__sub__(c).__pow__(2).sum(1) ** 0.5 + 0.002)
            if z > zmin - 0.005:
                sl = V[np.abs(V[:, 2] - z) < 0.006]
                r = np.maximum(r, radial(sl, c) + 0.005)
        rings.append(np.c_[c[0] + r * dirs[:, 0], c[1] + r * dirs[:, 1], np.full(T, z)])
    verts = np.concatenate(rings)
    faces = []
    for i in range(len(rings) - 1):
        for j in range(T):
            a0, a1 = i * T + j, i * T + (j + 1) % T
            faces.append((a0, a0 + T, a1 + T, a1))            # outward normals (solidify grows outward)
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts.tolist(), [], faces)
    me.update()
    for p in me.polygons:
        p.use_smooth = True
    if coord == 'rest':                                         # G3 REST: pattern coordinates fixed to the cloth
        at = me.attributes.new('rest', 'FLOAT_VECTOR', 'POINT')
        at.data.foreach_set('vector', verts.astype(np.float32).ravel())
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    sub = o.modifiers.new('sub', 'SUBSURF')
    sub.levels = sub.render_levels = 2
    sol = o.modifiers.new('sol', 'SOLIDIFY')
    sol.thickness, sol.offset = 0.004, 1.0
    o.data.materials.append(cloth_material(spec, z0, coord=coord))
    return o


def make_brows(spec, n_per=340, name='__photo_brows'):
    """Strand eyebrows over the painted ones: roots in a band around each brow line (68-landmark points 17-21 and 22-26),
    snapped to the skin; hairs lie along the skin, pointing up at the inner end and sideways further out, curving back
    toward the skin; about 4-8 mm long. Colour follows the head hair (a little darker)."""
    import head as headlib
    import hairtools
    from mathutils.bvhtree import BVHTree
    old = bpy.data.objects.get(name)
    if old is not None:
        bpy.data.objects.remove(old)
    hd = bpy.data.objects['ICT_Head']
    dg = bpy.context.evaluated_depsgraph_get()
    bvh = BVHTree.FromObject(hd, dg)
    Mw = hd.matrix_world.copy()
    Mi = Mw.inverted()
    V = _head_verts(hd)
    L = V[_lmk68()]
    mid_x = float(np.median(L[27:36, 0]))
    rng = np.random.default_rng(int(spec['seed']) % (1 << 31))
    curves = []
    for idx in (list(range(17, 22)), list(range(22, 27))):
        P = L[idx]
        if abs(P[0, 0] - mid_x) > abs(P[-1, 0] - mid_x):
            P = P[::-1]                                         # medial end first
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        cum = np.r_[0, np.cumsum(seg)] / max(seg.sum(), 1e-9)
        lat = P[-1] - P[0]
        lat /= np.linalg.norm(lat) + 1e-9
        for _ in range(n_per):
            t = float(rng.uniform(0, 1))
            c = np.array([np.interp(t, cum, P[:, k]) for k in range(3)])
            h = 0.009 * (1 - t) + 0.0035 * t                    # brow height: 9 mm inside, 3.5 mm at the tail
            up = np.array([0.0, 0.0, 1.0])
            root = c + up * float(rng.uniform(-0.5, 0.5)) * h - up * 0.001
            loc, nrm, _, _ = bvh.find_nearest(Mi @ Vector(root.tolist()))
            if loc is None:
                continue
            loc = np.array(Mw @ loc)
            nrm = np.array((Mw.to_3x3() @ nrm).normalized())
            if nrm[1] > 0.3:                                    # facing backwards: not the brow
                continue
            ang = math.radians((65 if t < 0.2 else 30 if t < 0.6 else -5) + rng.normal(0, 10))
            d = math.cos(ang) * lat + math.sin(ang) * up
            d = d - (d @ nrm) * nrm
            d /= np.linalg.norm(d) + 1e-9
            d = d + 0.25 * nrm
            d /= np.linalg.norm(d)
            length = float(rng.uniform(0.004, 0.0065) if t < 0.2 else rng.uniform(0.005, 0.0085))
            pts, q = [loc + nrm * 0.0001], loc + nrm * 0.0001
            for k in range(1, 5):
                d = d - 0.14 * nrm
                d /= np.linalg.norm(d)
                q = q + d * length / 4
                pts.append(q.copy())
            curves.append(np.array(pts))
    if not curves:
        return None
    cv = bpy.data.hair_curves.new(name)
    cv.add_curves([5] * len(curves))
    cv.position_data.foreach_set('vector', np.concatenate(curves).astype(np.float32).ravel())
    r = np.linspace(0.00004, 0.000012, 5, dtype=np.float32)
    rad = cv.attributes.get('radius') or cv.attributes.new('radius', 'FLOAT', 'POINT')
    rad.data.foreach_set('value', np.tile(r, len(curves)))
    obj = bpy.data.objects.new(name, cv)
    bpy.context.scene.collection.objects.link(obj)
    hs = headlib._STATE.get('hair', {})
    hairtools.hair_material(obj, melanin=float(min(1.0, hs.get('melanin', 0.8) + 0.05)), redness=float(hs.get('redness', 0.3)),
                            roughness=0.4, name='__photo_brow_mat')
    return obj


def cloth_material(spec, z0, name='__photo_cloth', coord='object'):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    b = nt.nodes.new('ShaderNodeBsdfPrincipled')
    nt.links.new(b.outputs['BSDF'], out.inputs['Surface'])
    rgb = spec['garment_rgb']
    tc = nt.nodes.new('ShaderNodeTexCoord')
    if coord == 'rest':                                         # G3 REST: the mesh's 'rest' attribute replaces Object
        ra = nt.nodes.new('ShaderNodeAttribute')
        ra.attribute_name = 'rest'
        co = ra.outputs['Vector']
    else:
        co = tc.outputs['Object']
    wv = nt.nodes.new('ShaderNodeTexNoise')                       # weave: fine anisotropic-looking noise
    wv.inputs['Scale'].default_value = 900.0
    wv.inputs['Detail'].default_value = 1.0
    nt.links.new(co, wv.inputs['Vector'])
    fold = nt.nodes.new('ShaderNodeTexNoise')                     # folds: soft large-scale undulation
    fold.inputs['Scale'].default_value = 9.0
    fold.inputs['Detail'].default_value = 3.0
    fold.inputs['Distortion'].default_value = 1.5
    nt.links.new(co, fold.inputs['Vector'])
    sq = nt.nodes.new('ShaderNodeMapping')                         # wrinkles: noise stretched sideways
    sq.inputs['Scale'].default_value = (5.0, 5.0, 22.0)
    nt.links.new(co, sq.inputs['Vector'])
    wr = nt.nodes.new('ShaderNodeTexNoise')
    wr.inputs['Scale'].default_value = 1.0
    wr.inputs['Detail'].default_value = 4.0
    wr.inputs['Distortion'].default_value = 0.6
    nt.links.new(sq.outputs['Vector'], wr.inputs['Vector'])
    add = nt.nodes.new('ShaderNodeMath')
    add.operation = 'MULTIPLY_ADD'
    add.inputs[1].default_value = 4.0
    nt.links.new(fold.outputs['Fac'], add.inputs[0])
    nt.links.new(wv.outputs['Fac'], add.inputs[2])
    add2 = nt.nodes.new('ShaderNodeMath')
    add2.operation = 'MULTIPLY_ADD'
    add2.inputs[1].default_value = 2.5
    nt.links.new(wr.outputs['Fac'], add2.inputs[0])
    nt.links.new(add.outputs[0], add2.inputs[2])
    rib = nt.nodes.new('ShaderNodeTexWave')                        # ribbed collar band (top 1.4 cm)
    rib.wave_type, rib.bands_direction = 'BANDS', 'X'
    rib.inputs['Scale'].default_value = 90.0
    rib.inputs['Distortion'].default_value = 0.0
    nt.links.new(co, rib.inputs['Vector'])
    sep = nt.nodes.new('ShaderNodeSeparateXYZ')
    nt.links.new(co, sep.inputs['Vector'])
    band = nt.nodes.new('ShaderNodeMapRange')
    band.inputs['From Min'].default_value, band.inputs['From Max'].default_value = z0 - 0.016, z0 - 0.012
    band.inputs['To Min'].default_value, band.inputs['To Max'].default_value = 0.0, 1.0
    nt.links.new(sep.outputs['Z'], band.inputs['Value'])
    mixh = nt.nodes.new('ShaderNodeMix')
    mixh.data_type = 'FLOAT'
    nt.links.new(band.outputs['Result'], mixh.inputs['Factor'])
    fsock = lambda socks, name: next(x for x in socks if x.name == name and x.type == 'VALUE')
    nt.links.new(add2.outputs[0], fsock(mixh.inputs, 'A'))
    rs = nt.nodes.new('ShaderNodeMath')
    rs.operation = 'MULTIPLY'
    rs.inputs[1].default_value = 0.6
    nt.links.new(rib.outputs['Fac'], rs.inputs[0])
    nt.links.new(rs.outputs[0], fsock(mixh.inputs, 'B'))
    bump = nt.nodes.new('ShaderNodeBump')
    bump.inputs['Strength'].default_value = 0.6
    bump.inputs['Distance'].default_value = 0.003
    nt.links.new(fsock(mixh.outputs, 'Result'), bump.inputs['Height'])
    nt.links.new(bump.outputs['Normal'], b.inputs['Normal'])
    var = nt.nodes.new('ShaderNodeMapRange')                      # slight colour variation with the weave
    var.inputs['To Min'].default_value, var.inputs['To Max'].default_value = 0.85, 1.1
    nt.links.new(wv.outputs['Fac'], var.inputs['Value'])
    mul = nt.nodes.new('ShaderNodeMix')
    mul.data_type = 'RGBA'
    mul.blend_type = 'MULTIPLY'
    mul.inputs['Factor'].default_value = 1.0
    sock = lambda socks, name: next(x for x in socks if x.name == name and x.type == 'RGBA')
    sock(mul.inputs, 'A').default_value = (*rgb, 1)
    nt.links.new(var.outputs['Result'], sock(mul.inputs, 'B'))
    nt.links.new(sock(mul.outputs, 'Result'), b.inputs['Base Color'])
    b.inputs['Roughness'].default_value = 0.88
    b.inputs['Sheen Weight'].default_value = 0.5
    b.inputs['Sheen Roughness'].default_value = 0.5
    return m


# ----------------------------------------------------------------------------------------------- scene and camera

def hdri_file(name):
    """The file to load for a spec's 'hdri' (a 4K name): its 8K copy when CHARGEN_HDRI_HI has one, else the 4K file."""
    if HDRI_HI:
        p = os.path.join(HDRI_HI, name.replace('_4k.', '_8k.'))
        if os.path.exists(p):
            return p
    return os.path.join(HDRI_DIR, name)


def _world(env, spec, keep_images=False):
    """keep_images=True (G3 session) leaves unused HDRIs loaded; the session frees them itself, two images later, so
    a freed image's address can never be handed to a new image while Persistent Data still holds the old one."""
    path = os.path.join(HDRI_DIR, spec['hdri'])                  # exposure normalisation: the cached 4K mean
    tex_path = hdri_file(spec['hdri'])
    spec['hdri_loaded'] = os.path.basename(tex_path)
    w = bpy.data.worlds.get('__env_world') or bpy.data.worlds.new('__env_world')
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    for im in list(bpy.data.images) if not keep_images else []:   # drop unused HDRIs (8K: 0.5 GB each in RAM)
        if im.users == 0 and im.filepath.lower().endswith('.hdr'):
            bpy.data.images.remove(im)
    out = nt.nodes.new('ShaderNodeOutputWorld')
    bg = nt.nodes.new('ShaderNodeBackground')
    tex = nt.nodes.new('ShaderNodeTexEnvironment')
    tex.image = bpy.data.images.load(tex_path, check_existing=True)
    mp = nt.nodes.new('ShaderNodeMapping')
    tc = nt.nodes.new('ShaderNodeTexCoord')
    mp.inputs['Rotation'].default_value = (0, 0, math.radians(spec['hdri_rot']))
    nt.links.new(tc.outputs['Generated'], mp.inputs['Vector'])
    nt.links.new(mp.outputs['Vector'], tex.inputs['Vector'])
    nt.links.new(tex.outputs['Color'], bg.inputs['Color'])
    nt.links.new(bg.outputs['Background'], out.inputs['Surface'])
    bg.inputs['Strength'].default_value = 1.0 / max(hdri_mean(path), 1e-4)
    env.world = w


_FACE_GEOM = None             # G3 Session: the person's neutral face geometry, so expressions never move the framing


def _face_geometry():
    if _FACE_GEOM is not None:                                  # set by a G3 Session (neutral head); None in v5
        return _FACE_GEOM
    head = bpy.data.objects['ICT_Head']
    V = _head_verts(head)
    L = V[_lmk68()]
    top, chin = float(L[17:27, 2].max()), float(L[8, 2])
    ctr = np.array([(L[:, 0].min() + L[:, 0].max()) / 2, float(np.median(L[:, 1])), (top + chin) / 2])
    eyes = (L[36:42].mean(0), L[42:48].mean(0))
    return ctr, top - chin, eyes


def _camera(env, spec, res):
    ctr, span, eyes = _face_geometry()
    cd = bpy.data.cameras.get('__env_cam') or bpy.data.cameras.new('__env_cam')
    cam = env.collection.objects.get('__env_cam')               # kept by a persistent G3 session; None in v5
    if cam is None or cam.data is not cd:
        cam = envrender._new_obj(env, '__env_cam', cd)
    env.camera = cam
    aw, ah = (int(x) for x in spec['aspect'].split(':'))
    if aw >= ah:
        env.render.resolution_x, env.render.resolution_y = int(res), int(round(res * ah / aw)) // 2 * 2
    else:
        env.render.resolution_x, env.render.resolution_y = int(round(res * aw / ah)) // 2 * 2, int(res)
    cd.sensor_fit, cd.sensor_height, cd.sensor_width = 'VERTICAL', 24.0, 36.0
    cd.lens = float(spec['focal_mm'])
    vis_h = 1.25 * span / float(spec['face_frac'])               # forehead-chin is about 1.25 x brow-chin
    dist = vis_h * cd.lens / 24.0
    a, e = math.radians(spec['yaw']), math.radians(spec['pitch'])
    fwd = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
    c = Vector(ctr.tolist())
    cam.location = c + fwd * dist
    rot = (c - cam.location).to_track_quat('-Z', 'Y')
    cam.rotation_euler = (rot @ Matrix.Rotation(math.radians(spec['roll']), 4, 'Z').to_quaternion()).to_euler()
    # framing: shift the frame so the face centre lands at (0.5 + offset_x, face_y from the top)
    ar = env.render.resolution_x / env.render.resolution_y
    cd.shift_x = -float(spec['offset_x']) * ar / max(ar, 1.0)
    cd.shift_y = (float(spec['face_y']) - 0.5) / max(ar, 1.0) if ar >= 1 else (float(spec['face_y']) - 0.5)
    cd.clip_start, cd.clip_end = 0.02, 200.0
    near_eye = min(eyes, key=lambda p: (Vector(p.tolist()) - cam.location).length)
    cd.dof.use_dof = True
    cd.dof.focus_distance = (Vector(near_eye.tolist()) - cam.location).length
    cd.dof.aperture_fstop = float(spec['fstop'])
    cd.dof.aperture_blades = 0
    return cam, dist


def _flash(env, cam, dist):
    ld = bpy.data.lights.get('__env_flash') or bpy.data.lights.new('__env_flash', 'POINT')
    ld.shadow_soft_size = 0.008
    ld.energy = 2.2 * dist ** 2 * 40
    lo = envrender._new_obj(env, '__env_flash', ld)
    lo.location = cam.matrix_world @ Vector((0.0, 0.04, 0.0))


def _meter(env, path):
    """Mean linear luminance of the central face box of a small preview (sRGB-encoded PNG, Standard view)."""
    img = bpy.data.images.load(path, check_existing=False)
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    px = px.reshape(h, w, 4)[..., :3]
    return px, w, h


def render(out_path, spec, res=1024, samples=96, device='GPU', studio=False):
    """Render one photo-style image of the built head. studio=True keeps everything except the HDRI: the old
    three-light studio rig on a grey background (ablation)."""
    src = bpy.context.scene
    hide_lash_cards()
    photo_eyes()
    upgrade_skin(spec)
    off = {x for x in os.environ.get('CHARGEN_V3_OFF', '').split(',') if x}    # ablation: switch single v3 changes off
    if int(spec.get('style', 1)) >= 3:
        garment = build_garment(spec) if 'garment' in off else build_garment_v3(spec)
        if 'skin' not in off:
            skin_regions(spec)
        if 'hair' not in off:
            hair_v3(spec)
            scalp_shade()
        if off:
            spec['v3_off'] = sorted(off)
    else:
        garment = build_garment(spec)
    brows = make_brows(spec) if spec.get('brows', True) else None
    s0 = s0_switches()                       # Stage 0 settings ablation (CHARGEN_S0); unset = v5 unchanged
    if s0:
        s0_head(spec, s0)
    objs = list(character_objects(src)) + [garment] + ([brows] if brows else [])
    env = envrender._env_scene()
    for o in objs:
        if o.name not in env.collection.objects:
            env.collection.objects.link(o)
    r = env.render
    r.engine = 'CYCLES'
    r.resolution_percentage = 100
    r.film_transparent = False
    r.image_settings.file_format = 'PNG'
    r.image_settings.color_mode = 'RGB'
    r.image_settings.color_depth = '16'
    env.cycles.device = envrender.setup_cycles_device(device)
    env.cycles.use_adaptive_sampling = True
    if s0:
        s0_scene(env, spec, s0)
    cam, dist = _camera(env, spec, res)
    ctr, span, _ = _face_geometry()
    if studio:
        envrender._lights(env, 'studio', Vector(ctr.tolist()), 0.25, float(spec['hdri_rot']) % 120 - 60)
    elif spec.get('setting') == 'studio':
        envrender._lights(env, spec.get('rig', 'studio'), Vector(ctr.tolist()), 0.25, float(spec.get('rig_az', 0.0)))
        _backdrop(env, spec, cam, ctr)
    else:
        _world(env, spec)
        if spec.get('flash'):
            _flash(env, cam, dist)
    # metering preview: Standard view, tiny, few samples
    env.view_settings.view_transform = 'Standard'
    env.view_settings.look = 'None'
    env.view_settings.exposure = 0.0
    full = (r.resolution_x, r.resolution_y)
    r.resolution_x, r.resolution_y = max(16, full[0] // 10), max(16, full[1] // 10)
    env.cycles.samples, env.cycles.use_denoising = 8, False
    cd = cam.data
    dof = cd.dof.use_dof
    cd.dof.use_dof = False
    prev = out_path + '.meter.png'
    r.image_settings.color_depth = '8'
    r.filepath = prev
    bpy.ops.render.render(write_still=True, scene=env.name)
    px, w, h = _meter(env, prev)
    os.remove(prev)
    lin = np.where(px <= 0.04045, px / 12.92, ((px + 0.055) / 1.055) ** 2.4)
    lum = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    fx, fy = 0.5 + float(spec['offset_x']), 1 - float(spec['face_y'])      # pixel rows run bottom to top
    bw, bh = 0.18 * min(w, h) / w, 0.18 * min(w, h) / h
    x0, x1 = int((fx - bw) * w), int((fx + bw) * w)
    y0, y1 = int((fy - bh) * h), int((fy + bh) * h)
    face_lum = float(np.median(lum[max(0, y0):max(y0 + 1, y1), max(0, x0):max(x0 + 1, x1)]))
    ev = float(np.clip(math.log2(float(spec['face_target']) / max(face_lum, 1e-5)), -6, 6))
    # final render
    cd.dof.use_dof = dof
    r.resolution_x, r.resolution_y = full
    r.image_settings.color_depth = '16'
    env.view_settings.view_transform = 'AgX'
    try:
        env.view_settings.look = spec['look']
    except TypeError:
        env.view_settings.look = 'None'
    env.view_settings.exposure = ev
    env.cycles.samples, env.cycles.use_denoising = int(samples), True
    if 'N' in s0:
        env.cycles.samples, env.cycles.use_denoising = S0_SPP, False
    r.filepath = out_path
    bpy.ops.render.render(write_still=True, scene=env.name)
    envrender.purge_env()
    return {'path': out_path, 'exposure_ev': round(ev, 3), 'face_lum_preview': round(face_lum, 5),
            'resolution': list(full), 'camera_distance_m': round(dist, 3), 'studio': bool(studio),
            'garment': spec.pop('_garment', None), 'hair': spec.pop('_hair', None)}


# ----------------------------------------------------------------------------------------------- style 3
# Style 3 (notes/realism.md "v3"): the bust skin below a fitted collar line is hidden and replaced by a garment with
# real shoulder slopes; hair gets uneven tips, frizz and flyaways; skin gets regional colour (nose and cheek redness,
# under-eye shadow, lash lines) and an oily T-zone sheen.

_HAIR_ORIG = {}


def _lowpass(x, k):
    F = np.fft.rfft(x)
    F[k + 1:] = 0
    return np.fft.irfft(F, len(x))


def _fill_circular(x):
    ok = ~np.isnan(x)
    if ok.all() or not ok.any():
        return x
    i = np.arange(len(x))
    return np.interp(i, i[ok], x[ok], period=len(x))


def _outer_radius(hd, c, zs, T):
    """Outer surface radius of the head mesh around the vertical axis through c, for each height in zs and T angles
    (rays cast inward from 0.5 m). NaN where the ray misses (below the bust)."""
    from mathutils.bvhtree import BVHTree
    dg = bpy.context.evaluated_depsgraph_get()
    bvh = BVHTree.FromObject(hd, dg)
    Mw = hd.matrix_world
    Mi = Mw.inverted()
    M3 = Mi.to_3x3()
    th = np.linspace(0, 2 * math.pi, T, endpoint=False)
    R = np.full((len(zs), T), np.nan)
    for j, t in enumerate(th):
        ct, st = math.cos(t), math.sin(t)
        d = (M3 @ Vector((-ct, -st, 0.0))).normalized()
        for i, z in enumerate(zs):
            loc, _, _, _ = bvh.ray_cast(Mi @ Vector((c[0] + 0.5 * ct, c[1] + 0.5 * st, float(z))), d, 0.5)
            if loc is not None:
                p = Mw @ loc
                R[i, j] = math.hypot(p.x - c[0], p.y - c[1])
    return th, R


def collar_curve(hd, V, L, T=96):
    """Where the neck meets the shoulders and chest, per angle around the neck: going down from the jaw, the first
    height at which the outer radius exceeds the narrowest neck radius by 10 mm. Smoothed (Fourier, 3 harmonics) and
    kept 1.5-10 cm below the chin. Returns neck centre (x, y), angles, heights zs, radius table R, collar heights."""
    chin = float(L[8, 2])
    band = (V[:, 2] < chin - 0.02) & (V[:, 2] > chin - 0.04)
    P = V[band] if band.sum() > 10 else V[V[:, 2] < chin]
    c = np.array([float(np.median(L[27:36, 0])), float((P[:, 1].min() + P[:, 1].max()) / 2)])
    zs = chin - np.arange(0.004, 0.14, 0.002)
    th, R = _outer_radius(hd, c, zs, T)
    win = (zs <= chin - 0.012) & (zs >= chin - 0.075)
    zc = np.full(T, np.nan)
    for j in range(T):
        col = R[:, j]
        ok = ~np.isnan(col)
        cand = np.where(win & ok)[0]
        if len(cand) == 0:
            continue
        i0 = cand[np.argmin(col[cand])]
        later = [i for i in range(i0, len(zs)) if ok[i] and col[i] > col[i0] + 0.010]
        i1 = later[0] if later else max(i for i in range(len(zs)) if ok[i])
        zc[j] = zs[i1]
    zc = _fill_circular(zc)
    if np.isnan(zc).all():
        zc = np.full(T, chin - 0.05)
    zc = np.clip(_lowpass(zc, 3), chin - 0.10, chin - 0.015)
    return c, th, zs, R, zc


def _r_at(R, zs, j, z):
    col = R[:, j]
    ok = ~np.isnan(col)
    if not ok.any():
        return np.nan
    return float(np.interp(z, zs[ok][::-1], col[ok][::-1]))


def hide_bust(hd, c, th, zc, chin, name='photo_hide'):
    """Per-vertex flag (1 = below the collar line): the skin shader turns those vertices transparent, so the ICT bust
    (short, narrow shoulders, cut at the back) never shows outside the garment."""
    me = hd.data
    V = _head_verts(hd)
    if len(V) != len(me.vertices):
        return False
    ang = np.arctan2(V[:, 1] - c[1], V[:, 0] - c[0]) % (2 * math.pi)
    zv = np.interp(ang, np.r_[th, 2 * math.pi], np.r_[zc, zc[0]])
    hide = ((V[:, 2] < zv - 0.003) & (V[:, 2] < chin - 0.01)).astype(np.float32)
    at = me.attributes.get(name) or me.attributes.new(name, 'FLOAT', 'POINT')
    at.data.foreach_set('value', hide)
    m = hd.active_material
    nt = m.node_tree
    b = next(n for n in nt.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled')
    an = nt.nodes.new('ShaderNodeAttribute')
    an['photostyle'] = True
    an.attribute_name = name
    mr = nt.nodes.new('ShaderNodeMapRange')
    mr['photostyle'] = True
    mr.inputs['From Min'].default_value, mr.inputs['From Max'].default_value = 0.35, 0.65
    mr.inputs['To Min'].default_value, mr.inputs['To Max'].default_value = 1.0, 0.0
    nt.links.new(an.outputs['Fac'], mr.inputs['Value'])
    nt.links.new(mr.outputs['Result'], b.inputs['Alpha'])
    return True


def build_garment_v3(spec, name='__photo_garment'):
    """Crew-neck top: a ribbed band hugging the neck along the collar line (low at the front, over the trapezius at the
    sides), a slope down to the shoulder outline (about 21 deg at the sides, steeper at the chest and back), a rounded
    shoulder, then straight down with a slight chest and waist. Shoulder half-width follows neck width (16.5-23.5 cm)
    times build. The bust skin under it is hidden (hide_bust)."""
    old = bpy.data.objects.get(name)
    if old is not None:
        bpy.data.objects.remove(old)
    hd = bpy.data.objects['ICT_Head']
    V = _head_verts(hd)
    L = V[_lmk68()]
    chin = float(L[8, 2])
    c, th, zs, R, zc = collar_curve(hd, V, L)
    T = len(th)
    zcol = zc + 0.004
    rc = np.array([_r_at(R, zs, j, zcol[j]) for j in range(T)])
    rt = np.array([max(_r_at(R, zs, j, z) for z in np.linspace(zcol[j], zcol[j] + 0.014, 5)) for j in range(T)])
    rc = _lowpass(_fill_circular(rc), 6) + 0.003
    rt = np.maximum(_lowpass(_fill_circular(rt), 6) + 0.003, rc)
    sel = (V[:, 2] < chin - 0.075) & (V[:, 2] > chin - 0.115) & (np.abs(V[:, 0] - c[0]) < 0.05)
    front_y = float(V[sel, 1].min()) if sel.any() else float(c[1] - 0.06)
    k = float(spec['build'])
    neck_hw = float(np.median(rc[np.cos(th) ** 2 > 0.8]))
    S = float(np.clip(0.18 + 1.1 * (neck_hw - 0.065), 0.165, 0.235)) * k
    D = 0.105 * k
    cyt = front_y - 0.012 + D
    phi = np.linspace(0, 2 * math.pi, 1440, endpoint=False)
    n = 2.6
    rr = (np.abs(np.cos(phi) / S) ** n + np.abs(np.sin(phi) / D) ** n) ** (-1 / n)
    ox, oy = c[0] + rr * np.cos(phi), cyt + rr * np.sin(phi)
    oang = np.arctan2(oy - c[1], ox - c[0]) % (2 * math.pi)
    orad = np.hypot(ox - c[0], oy - c[1])
    o = np.argsort(oang)
    Ro = np.interp(th, oang[o], orad[o], period=2 * math.pi)
    Ro = np.maximum(Ro, rc + 0.02)
    sn = np.sin(th)
    slope = np.radians(21 + np.where(sn < 0, 34, 22) * sn ** 2)
    zsh = zcol - (Ro - rc) * np.tan(slope)
    zbot = chin - 0.75
    prof, rib = [], []
    for j in range(T):
        pts = [(rt[j], zcol[j] + 0.014), (0.5 * (rt[j] + rc[j]), zcol[j] + 0.007), (rc[j], zcol[j])]
        rb = [1.0, 1.0, 1.0]
        C0, K = np.array([rc[j], zcol[j]]), np.array([Ro[j], zsh[j]])
        dK = float(np.linalg.norm(K - C0))
        cr = min(0.035, 0.45 * dK)
        u = (K - C0) / max(dK, 1e-9)
        A, B = K - u * cr, K + np.array([0.0, -cr])
        for s in np.linspace(0, 1, 9)[1:]:
            pts.append(tuple(C0 + (A - C0) * s))
            rb.append(0.5 if s < 0.15 else 0.0)
        for s in np.linspace(0, 1, 9)[1:]:
            pts.append(tuple((1 - s) ** 2 * A + 2 * (1 - s) * s * K + s ** 2 * B))
            rb.append(0.0)
        for z in np.r_[np.linspace(B[1], B[1] - 0.12, 7)[1:], np.linspace(B[1] - 0.12, zbot, 7)[1:]]:
            dzc = B[1] - z
            bulge = 1 + 0.035 * max(0.0, -sn[j]) * math.exp(-((dzc - 0.08) / 0.07) ** 2)
            waist = 1 - 0.05 * math.cos(th[j]) ** 2 * float(np.clip((dzc - 0.2) / 0.3, 0, 1))
            pts.append((Ro[j] * bulge * waist, z))
            rb.append(0.0)
        prof.append(pts)
        rib.append(rb)
    NS = len(prof[0])
    verts = [(c[0] + r * math.cos(th[j]), c[1] + r * math.sin(th[j]), z) for j in range(T) for (r, z) in prof[j]]
    faces = []
    for j in range(T):
        j1 = (j + 1) % T
        for s in range(NS - 1):
            a0, a1 = j * NS + s, j1 * NS + s
            faces.append((a0, a0 + 1, a1 + 1, a1))
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    for p in me.polygons:
        p.use_smooth = True
    at = me.attributes.new('rib', 'FLOAT', 'POINT')
    at.data.foreach_set('value', np.array(rib, np.float32).ravel())
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    sub = ob.modifiers.new('sub', 'SUBSURF')
    sub.levels, sub.render_levels = 1, 2
    sol = ob.modifiers.new('sol', 'SOLIDIFY')
    sol.thickness, sol.offset = 0.003, 1.0
    ob.data.materials.append(cloth_material_v3(spec, c, S, float(zsh.min())))
    hide_bust(hd, c, th, zc, chin)
    spec['_garment'] = {'shoulder_half_m': round(S, 3), 'neck_half_m': round(neck_hw, 3),
                        'collar_below_chin_m': [round(float(chin - zc.max()), 3), round(float(chin - zc.min()), 3)]}
    return ob


def cloth_material_v3(spec, c, S, z_sh, name='__photo_cloth3'):
    """Fabric as cloth_material, but the rib band comes from the mesh's 'rib' attribute with ribs running around the
    neck (by angle), and a groove where the sleeves meet the body below the armpits."""
    m = cloth_material(spec, 0.0, name=name)
    nt = m.node_tree
    N, Lk = nt.nodes.new, nt.links.new
    mixh = next(x for x in nt.nodes if x.bl_idname == 'ShaderNodeMix' and x.data_type == 'FLOAT')
    band = next(x for x in nt.nodes if x.bl_idname == 'ShaderNodeMapRange' and x.inputs['From Min'].default_value < -0.01)
    rib = next(x for x in nt.nodes if x.bl_idname == 'ShaderNodeTexWave')
    for x in (band, rib):
        nt.nodes.remove(x)
    tc = next(x for x in nt.nodes if x.bl_idname == 'ShaderNodeTexCoord')
    an = N('ShaderNodeAttribute')
    an.attribute_name = 'rib'
    Lk(an.outputs['Fac'], mixh.inputs['Factor'])
    sep = N('ShaderNodeSeparateXYZ')
    Lk(tc.outputs['Object'], sep.inputs['Vector'])
    dx = N('ShaderNodeMath'); dx.operation = 'SUBTRACT'; dx.inputs[1].default_value = float(c[0])
    dy = N('ShaderNodeMath'); dy.operation = 'SUBTRACT'; dy.inputs[1].default_value = float(c[1])
    Lk(sep.outputs['X'], dx.inputs[0]); Lk(sep.outputs['Y'], dy.inputs[0])
    at2 = N('ShaderNodeMath'); at2.operation = 'ARCTAN2'
    Lk(dy.outputs[0], at2.inputs[0]); Lk(dx.outputs[0], at2.inputs[1])
    fr = N('ShaderNodeMath'); fr.operation = 'MULTIPLY'; fr.inputs[1].default_value = 170.0      # about 2.5 mm ribs
    Lk(at2.outputs[0], fr.inputs[0])
    sw = N('ShaderNodeMath'); sw.operation = 'SINE'
    Lk(fr.outputs[0], sw.inputs[0])
    rs = N('ShaderNodeMath'); rs.operation = 'MULTIPLY_ADD'; rs.inputs[1].default_value = 0.3; rs.inputs[2].default_value = 0.3
    Lk(sw.outputs[0], rs.inputs[0])
    fsock = lambda socks, nm: next(x for x in socks if x.name == nm and x.type == 'VALUE')
    Lk(rs.outputs[0], fsock(mixh.inputs, 'B'))
    # sleeve groove: |x - cx| near 0.78 S, below the armpit (z_sh - 6 cm)
    ax = N('ShaderNodeMath'); ax.operation = 'ABSOLUTE'; Lk(dx.outputs[0], ax.inputs[0])
    gx = N('ShaderNodeMath'); gx.operation = 'SUBTRACT'; gx.inputs[1].default_value = 0.78 * S; Lk(ax.outputs[0], gx.inputs[0])
    gd = N('ShaderNodeMath'); gd.operation = 'DIVIDE'; gd.inputs[1].default_value = 0.007; Lk(gx.outputs[0], gd.inputs[0])
    g2 = N('ShaderNodeMath'); g2.operation = 'MULTIPLY'; Lk(gd.outputs[0], g2.inputs[0]); Lk(gd.outputs[0], g2.inputs[1])
    gn = N('ShaderNodeMath'); gn.operation = 'MULTIPLY'; gn.inputs[1].default_value = -1.0; Lk(g2.outputs[0], gn.inputs[0])
    ge = N('ShaderNodeMath'); ge.operation = 'EXPONENT'; Lk(gn.outputs[0], ge.inputs[0])
    zm = N('ShaderNodeMapRange')
    zm.inputs['From Min'].default_value, zm.inputs['From Max'].default_value = z_sh - 0.06, z_sh - 0.09
    Lk(sep.outputs['Z'], zm.inputs['Value'])
    gm = N('ShaderNodeMath'); gm.operation = 'MULTIPLY'; Lk(ge.outputs[0], gm.inputs[0]); Lk(zm.outputs['Result'], gm.inputs[1])
    gs = N('ShaderNodeMath'); gs.operation = 'MULTIPLY_ADD'; gs.inputs[1].default_value = -1.5
    Lk(gm.outputs[0], gs.inputs[0])
    bump = next(x for x in nt.nodes if x.bl_idname == 'ShaderNodeBump')
    Lk(fsock(mixh.outputs, 'Result'), gs.inputs[2])
    Lk(gs.outputs[0], bump.inputs['Height'])
    return m


def hair_breakup(spec):
    """Uneven tips (70% of strands up to 15% shorter, resampled along their own length), frizz growing toward the tip
    (0.2-0.8 mm x frizz) and flyaways (about 1.2% of strands pushed out by 4-16 mm at the tip). Positions are restored
    from the built hair before each image, so the effect never accumulates."""
    hair = bpy.data.objects.get('Hair')
    if hair is None or hair.type != 'CURVES':
        return
    cv = hair.data
    n = len(cv.curves)
    if n == 0:
        return
    key = cv.session_uid
    if key not in _HAIR_ORIG:
        P = np.empty(len(cv.points) * 3, np.float32)
        cv.position_data.foreach_get('vector', P)
        _HAIR_ORIG.clear()
        _HAIR_ORIG[key] = P.copy()
    P = _HAIR_ORIG[key].astype(np.float64)
    S = len(cv.points) // n
    P = P.reshape(n, S, 3)
    rng = np.random.default_rng([int(spec['seed']) % (1 << 31), 5])
    seg = np.linalg.norm(np.diff(P, axis=1), axis=2)
    cum = np.c_[np.zeros(n), np.cumsum(seg, 1)]
    f = np.where(rng.random(n) < 0.7, rng.uniform(0.85, 1.0, n), 1.0)
    tgt = cum[:, -1:] * f[:, None] * np.linspace(0, 1, S)[None]
    idx = np.clip((cum[:, None, :] <= tgt[:, :, None] + 1e-12).sum(2) - 1, 0, S - 2)
    c0, c1 = np.take_along_axis(cum, idx, 1), np.take_along_axis(cum, idx + 1, 1)
    w = np.clip((tgt - c0) / np.maximum(c1 - c0, 1e-12), 0, 1)[..., None]
    i3 = idx[..., None].repeat(3, 2)
    P = np.take_along_axis(P, i3, 1) * (1 - w) + np.take_along_axis(P, i3 + 1, 1) * w
    t = np.linspace(0, 1, S)[None, :, None]
    amp = rng.uniform(0.0002, 0.0008, (n, 1, 1)) * float(spec.get('frizz', 1.0))
    ph = rng.uniform(0, 2 * math.pi, (n, 1, 3))
    fq = rng.uniform(3, 8, (n, 1, 3))
    P = P + amp * t ** 0.8 * np.sin(2 * math.pi * fq * t + ph)
    fly = rng.random(n) < float(spec.get('flyaway', 0.012))
    if fly.any():
        ctr = P[:, 0].mean(0)
        d = P[fly] - ctr
        d /= np.linalg.norm(d, axis=2, keepdims=True) + 1e-9
        P[fly] = (P[fly] + d * rng.uniform(0.004, 0.016, (int(fly.sum()), 1, 1)) * t ** 2
                  + rng.normal(0, 0.0015, (int(fly.sum()), 1, 3)) * t ** 1.5)
    cv.position_data.foreach_set('vector', P.astype(np.float32).ravel())
    cv.update_tag()
    m = cv.materials[0] if len(cv.materials) else None
    if m is not None and m.use_nodes:
        nt = m.node_tree
        for x in [x for x in nt.nodes if x.get('photostyle')]:
            nt.nodes.remove(x)
        h = next((x for x in nt.nodes if x.bl_idname == 'ShaderNodeBsdfHairPrincipled'), None)
        if h is not None:
            mel = float(h.inputs['Melanin'].default_value)
            info = nt.nodes.new('ShaderNodeHairInfo')
            info['photostyle'] = True
            mr = nt.nodes.new('ShaderNodeMapRange')
            mr['photostyle'] = True
            mr.inputs['To Min'].default_value = min(1.0, mel + 0.03)          # roots a little darker
            mr.inputs['To Max'].default_value = max(0.0, mel - 0.05)          # tips a little lighter
            nt.links.new(info.outputs['Intercept'], mr.inputs['Value'])
            nt.links.new(mr.outputs['Result'], h.inputs['Melanin'])
            h.inputs['Random Color'].default_value = 0.18
            h.inputs['Random Roughness'].default_value = 0.25


def skin_regions(spec):
    """Regional skin colour as a per-vertex multiplier (photo_tint): redness on the nose, alae and cheeks (a random
    amount per person), shadow under the eyes, dark lash lines on the lid margins; and an oily T-zone (photo_oil) that
    drives a thin clear coat (sharper highlights on forehead, nose and chin)."""
    if skin_region_attrs(spec) is None:
        return
    skin_region_nodes()


def skin_region_attrs(spec):
    """skin_regions' per-vertex attributes (photo_tint, photo_oil) from the current head geometry, seeded by
    spec['seed'] (rng tag 11: redness, then the oil gain). Returns (redness, oil gain), or None when skipped."""
    import hairtools
    hd = bpy.data.objects['ICT_Head']
    me = hd.data
    V = _head_verts(hd)
    if len(V) != len(me.vertices):
        return None
    L = V[_lmk68()]
    rng = np.random.default_rng([int(spec['seed']) % (1 << 31), 11])
    tint = np.ones((len(V), 3))

    def g(p, s):
        return np.exp(-0.5 * (np.linalg.norm(V - p, axis=1) / s) ** 2)

    def apply(w, col):
        w = np.clip(w, 0, 1)[:, None]
        tint[:] = tint * ((1 - w) + w * np.array(col))
    red = float(rng.uniform(0.4, 1.0))
    apply(0.55 * red * g(L[30], 0.011), (1.0, 0.80, 0.80))
    apply(0.45 * red * (g(L[31], 0.007) + g(L[35], 0.007)), (1.0, 0.80, 0.80))
    for a, bb in ((L[2], L[31]), (L[14], L[35])):
        apply(0.35 * red * g(0.5 * (a + bb) + np.array([0.0, 0.0, 0.008]), 0.02), (1.0, 0.85, 0.85))
    for e in (L[36:42], L[42:48]):
        apply(0.40 * g(e.mean(0) + np.array([0.0, 0.0, -0.009]), 0.008), (0.84, 0.80, 0.84))
    try:
        mg = hairtools.lid_margins(hd)
    except Exception:
        mg = {}
    for eye in mg.values():
        for lid, wmax, col in (('upper', 0.8, (0.28, 0.25, 0.24)), ('lower', 0.35, (0.55, 0.5, 0.48))):
            line = eye[lid]
            tt = np.linspace(0, 1, 120)
            seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
            seg /= max(seg[-1], 1e-9)
            Pl = np.c_[[np.interp(tt, seg, line[:, q]) for q in range(3)]].T
            near = np.linalg.norm(V - eye['centre'], axis=1) < 0.03
            dm = np.full(len(V), 1.0)
            dm[near] = np.min(np.linalg.norm(V[near, None] - Pl[None], axis=2), axis=1)
            apply(wmax * np.clip(1 - (dm - 0.0006) / 0.0014, 0, 1), col)
    at = me.color_attributes.get('photo_tint') or me.color_attributes.new('photo_tint', 'FLOAT_COLOR', 'POINT')
    at.data.foreach_set('color', np.c_[tint, np.ones(len(V))].astype(np.float32).ravel())
    fh = 0.5 * (L[19] + L[24]) + np.array([0.0, 0.0, 0.025])
    oil = np.clip(g(fh, 0.028) + g(L[30], 0.014) + 0.8 * g(L[28], 0.010) + 0.6 * g(L[8] + np.array([0, 0, 0.012]), 0.012), 0, 1)
    oil_gain = float(rng.uniform(0.5, 1.0))
    oil *= oil_gain
    ao = me.attributes.get('photo_oil') or me.attributes.new('photo_oil', 'FLOAT', 'POINT')
    ao.data.foreach_set('value', oil.astype(np.float32))
    return red, oil_gain


def skin_region_nodes():
    """skin_regions' material part: photo_tint multiplies the base colour, photo_oil drives a thin clear coat."""
    hd = bpy.data.objects['ICT_Head']
    m = hd.active_material
    nt = m.node_tree
    b = next(x for x in nt.nodes if x.bl_idname == 'ShaderNodeBsdfPrincipled')

    def node(kind, **kw):
        x = nt.nodes.new(kind)
        x['photostyle'] = True
        for kk, vv in kw.items():
            setattr(x, kk, vv)
        return x
    csock = lambda socks, nm: next(x for x in socks if x.name == nm and x.type == 'RGBA')
    lk = b.inputs['Base Color'].links
    src = lk[0].from_socket if lk else None
    an = node('ShaderNodeAttribute', attribute_name='photo_tint')
    mul = node('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY')
    mul.inputs['Factor'].default_value = 1.0
    if src is not None:
        nt.links.new(src, csock(mul.inputs, 'A'))
    else:
        csock(mul.inputs, 'A').default_value = b.inputs['Base Color'].default_value
    nt.links.new(an.outputs['Color'], csock(mul.inputs, 'B'))
    nt.links.new(csock(mul.outputs, 'Result'), b.inputs['Base Color'])
    ao_n = node('ShaderNodeAttribute', attribute_name='photo_oil')
    cw = node('ShaderNodeMath', operation='MULTIPLY')
    cw.inputs[1].default_value = 0.35
    nt.links.new(ao_n.outputs['Fac'], cw.inputs[0])
    nt.links.new(cw.outputs[0], b.inputs['Coat Weight'])
    b.inputs['Coat Roughness'].default_value = 0.28
    b.inputs['Coat IOR'].default_value = 1.45


BACKDROPS = [(0.5, 0.5, 0.5), (0.75, 0.75, 0.74), (0.88, 0.88, 0.86), (0.07, 0.07, 0.075), (0.25, 0.25, 0.26),
             (0.58, 0.5, 0.41), (0.33, 0.4, 0.48), (0.16, 0.22, 0.2)]


def _hair_seed(key):
    import hashlib
    return int(hashlib.md5(key.encode()).hexdigest()[:8], 16)


def hair_v3(spec):
    """Rebuild the head hair once per person for photo-style images: the same guides as the head library (same length,
    style and colour), but 60,000 thinner strands that clump harder into locks (so locks and the gaps between them
    show), a per-lock melanin offset (streaks), darker roots and lighter tips, uneven tips, frizz and flyaways. The
    head library's hair stays the truth for scoring; this only changes how references look."""
    import head as headlib
    import hairtools
    hs = dict(headlib._STATE.get('hair', {}))
    hd = bpy.data.objects['ICT_Head']
    if float(hs.get('length_m', 0)) <= 0:
        return None
    V = _head_verts(hd)
    key = json.dumps(hs, sort_keys=True) + f':{float(V[::97].sum()):.6f}'
    cur = bpy.data.objects.get('Hair')
    if cur is not None and cur.get('photo_v3_key') == key:
        spec['_hair'] = dict(cur.get('photo_v3_info', {}))
        return cur
    for o in [o for o in bpy.data.objects if o.name.startswith('Hair')]:
        bpy.data.objects.remove(o)
    rng = np.random.default_rng(_hair_seed(key))
    scalp = hairtools.scalp_region(hd)
    g = hairtools.grow_guides(hd, scalp, n=500, length=max(float(hs['length_m']), 0.01), style=hs['style'], lift=0.2,
                              layer=0.01)
    nC = 60000
    roots, _ = hairtools.sample_roots(scalp, nC, int(rng.integers(1 << 30)))
    G = g['points']
    gr = G[:, 0]
    S = G.shape[1]
    glab = g.get('labels', np.zeros(len(gr), np.int64))
    clab = hairtools.part_labels(roots, g['frame'], g.get('style', ''))
    k = 4
    idx = np.zeros((nC, k), np.int64)
    dst = np.zeros((nC, k))
    for s in range(0, nC, 4096):
        d = np.linalg.norm(roots[s:s + 4096, None] - gr[None], axis=2)
        d = np.where((clab[s:s + 4096, None] * glab[None, :]) < 0, 1e3, d)
        j = np.argpartition(d, k, axis=1)[:, :k]
        idx[s:s + 4096] = j
        dst[s:s + 4096] = np.take_along_axis(d, j, 1)
    w = 1 / (dst + 1e-4) ** 2
    w /= w.sum(1, keepdims=True)
    shape = G - gr[:, None]
    P = roots[:, None] + np.einsum('nk,nksd->nsd', w, shape[idx])
    t = np.linspace(0, 1, S)[None, :, None]
    near = idx[np.arange(nC), dst.argmin(1)]
    cl = 0.82 * rng.uniform(0.7, 1.0, (nC, 1, 1))
    P = P + (cl * t ** 1.1) * (G[near] - P)
    ph = rng.uniform(0, 2 * math.pi, (nC, 1, 3))
    fq = rng.uniform(1.0, 3.0, (nC, 1, 1))
    P = P + 0.004 * t * np.sin(2 * math.pi * fq * t + ph)
    # uneven tips
    seg = np.linalg.norm(np.diff(P, axis=1), axis=2)
    cum = np.c_[np.zeros(nC), np.cumsum(seg, 1)]
    f = np.where(rng.random(nC) < 0.7, rng.uniform(0.85, 1.0, nC), 1.0)
    tgt = cum[:, -1:] * f[:, None] * np.linspace(0, 1, S)[None]
    ii = np.clip((cum[:, None, :] <= tgt[:, :, None] + 1e-12).sum(2) - 1, 0, S - 2)
    c0, c1 = np.take_along_axis(cum, ii, 1), np.take_along_axis(cum, ii + 1, 1)
    ww = np.clip((tgt - c0) / np.maximum(c1 - c0, 1e-12), 0, 1)[..., None]
    i3 = ii[..., None].repeat(3, 2)
    P = np.take_along_axis(P, i3, 1) * (1 - ww) + np.take_along_axis(P, i3 + 1, 1) * ww
    # frizz and flyaways
    frizz, flyaway = float(spec.get('frizz', 1.0)), float(spec.get('flyaway', 0.012))
    amp = rng.uniform(0.0002, 0.0008, (nC, 1, 1)) * frizz
    ph = rng.uniform(0, 2 * math.pi, (nC, 1, 3))
    fq = rng.uniform(3, 8, (nC, 1, 3))
    P = P + amp * t ** 0.8 * np.sin(2 * math.pi * fq * t + ph)
    fly = rng.random(nC) < flyaway
    if fly.any():
        ctr = roots.mean(0)
        d = P[fly] - ctr
        d /= np.linalg.norm(d, axis=2, keepdims=True) + 1e-9
        P[fly] = (P[fly] + d * rng.uniform(0.004, 0.016, (int(fly.sum()), 1, 1)) * t ** 2
                  + rng.normal(0, 0.0015, (int(fly.sum()), 1, 3)) * t ** 1.5)
    cv = bpy.data.hair_curves.new('Hair')
    cv.add_curves([S] * nC)
    cv.position_data.foreach_set('vector', P.astype(np.float32).ravel())
    rad = cv.attributes.get('radius') or cv.attributes.new('radius', 'FLOAT', 'POINT')
    rad.data.foreach_set('value', np.tile(np.linspace(0.00005, 0.000015, S, dtype=np.float32), nC))
    lock = rng.normal(0, 1, len(gr))[near].astype(np.float32)
    at = cv.attributes.new('lock_rand', 'FLOAT', 'CURVE')
    at.data.foreach_set('value', lock)
    obj = bpy.data.objects.new('Hair', cv)
    bpy.context.scene.collection.objects.link(obj)
    mel, red = float(hs.get('melanin', 0.8)), float(hs.get('redness', 0.3))
    m = hairtools.hair_material(obj, melanin=mel, redness=red, random_color=0.15, random_roughness=0.25)
    nt = m.node_tree
    h = next(x for x in nt.nodes if x.bl_idname == 'ShaderNodeBsdfHairPrincipled')
    info = nt.nodes.new('ShaderNodeHairInfo')
    mr = nt.nodes.new('ShaderNodeMapRange')
    mr.inputs['To Min'].default_value, mr.inputs['To Max'].default_value = mel + 0.03, mel - 0.05
    nt.links.new(info.outputs['Intercept'], mr.inputs['Value'])
    la = nt.nodes.new('ShaderNodeAttribute')
    la.attribute_name = 'lock_rand'
    lm = nt.nodes.new('ShaderNodeMath')
    lm.operation = 'MULTIPLY_ADD'
    lm.inputs[1].default_value = 0.035
    nt.links.new(la.outputs['Fac'], lm.inputs[0])
    nt.links.new(mr.outputs['Result'], lm.inputs[2])
    lc = nt.nodes.new('ShaderNodeClamp')
    nt.links.new(lm.outputs[0], lc.inputs['Value'])
    nt.links.new(lc.outputs['Result'], h.inputs['Melanin'])
    info_d = {'strands': nC, 'clump': 0.82, 'frizz': round(frizz, 3), 'flyaway': round(flyaway, 4)}
    obj['photo_v3_key'] = key
    obj['photo_v3_info'] = info_d
    spec['_hair'] = info_d
    return obj


def scalp_shade():
    """Darken the scalp skin toward the hair colour (55%), so skin seen between strands reads as shaded scalp, not as
    bare light skin. Multiplies into photo_tint (call after skin_regions)."""
    import head as headlib
    import hairtools
    hs = headlib._STATE.get('hair', {})
    hd = bpy.data.objects['ICT_Head']
    me = hd.data
    at = me.color_attributes.get('photo_tint')
    if float(hs.get('length_m', 0)) <= 0 or at is None:
        return
    mask = hairtools.scalp_region(hd)['mask']
    if len(mask) != len(me.vertices):
        return
    v = 1 - float(hs.get('melanin', 0.8))
    hair_rgb = np.array([0.08 + 0.6 * v, 0.06 + 0.5 * v, 0.05 + 0.35 * v])
    col = np.empty(len(me.vertices) * 4, np.float32)
    at.data.foreach_get('color', col)
    col = col.reshape(-1, 4)
    wgt = 0.55 * mask.astype(np.float32)
    col[:, :3] *= (1 - wgt[:, None]) + wgt[:, None] * hair_rgb[None]
    at.data.foreach_set('color', col.ravel())


def _backdrop(env, spec, cam, ctr):
    """Portrait setting: a matte paper backdrop 1.2-2 m behind the head, square to the camera, lit by the studio rig."""
    me = bpy.data.meshes.get('__env_backdrop_mesh')
    if me is None:
        me = bpy.data.meshes.new('__env_backdrop_mesh')
        me.from_pydata([(-5, -5, 0), (5, -5, 0), (5, 5, 0), (-5, 5, 0)], [], [(0, 1, 2, 3)])
    ob = envrender._new_obj(env, '__env_backdrop', me)
    c = Vector(ctr.tolist())
    d = (c - cam.location).normalized()
    ob.location = c + d * float(spec.get('backdrop_dist', 1.5))
    ob.rotation_euler = (-d).to_track_quat('Z', 'Y').to_euler()
    m = bpy.data.materials.get('__env_backdrop_mat') or bpy.data.materials.new('__env_backdrop_mat')
    m.use_nodes = True
    b = next(x for x in m.node_tree.nodes if x.bl_idname == 'ShaderNodeBsdfPrincipled')
    b.inputs['Base Color'].default_value = (*spec['backdrop'], 1.0)
    b.inputs['Roughness'].default_value = 0.95
    me.materials.clear()
    me.materials.append(m)


# ----------------------------------------------------------------------------------------------- Stage 0 ablation
# Cycles settings ceiling test, Stage 0 (out/stage0/README.md; research note renderer_options.md, section 7).
# CHARGEN_S0=<names>, comma-separated. Unset or empty: none of this code runs and render() behaves exactly as in v5.
#   S1  skin subsurface: Subsurface Weight 1.0, Anisotropy 0.8, Subsurface IOR 1.4, Random Walk (Skin), radius set A
#       (1.8, 1.0, 0.65) mm (Weyrich 2006 mean free path; deck6/render_hero.py:557-564)
#   S2  as S1 with radius set B from physicallybased.info (Jensen 2001 mean free paths): Skin I-III (4.82, 1.69, 1.09) mm,
#       Skin IV-VI (3.67, 1.37, 0.68) mm, chosen by the person's albedo luminance (split halfway between the page's
#       Skin III and Skin IV colours)
#   SP  a second, sharper specular lobe through Coat over all skin, plus regional roughness (s0_spec_lobes)
#   N   CHARGEN_S0_SPP samples (default 1024) with the denoiser off, instead of 96 samples with OIDN
#   H1  curves rendered as 3D Curves (THICK) instead of Rounded Ribbons (scene setting: head hair, brows and lashes)
#   H2  curves rendered as Linear 3D Curves (THICK_LINEAR)
#   H3  Principled Hair BSDF model Huang instead of Chiang (same colour inputs; hair, brows, lashes) and raised bounce
#       limits (total 32, glossy 16, transmission 32), as the note's Stage 0 hair item asks
#   E   eyes: ICT_EyeOcclusion shown as a soft, dark, see-through shadow along the lids; ICT_Lacrimal shown as a wet tear
#       line; cornea roughness 0.02 -> 0; the cornea dome casts shadows (the shell over the sclera stays shadow-free)
S0_NAMES = ('S1', 'S2', 'SP', 'N', 'H1', 'H2', 'H3', 'E')
S0_SPP = int(os.environ.get('CHARGEN_S0_SPP', '1024'))
S0_RADIUS_A = (1.8, 1.0, 0.65)                                            # mm
S0_RADIUS_B = {'I-III': (4.82, 1.69, 1.09), 'IV-VI': (3.67, 1.37, 0.68)}  # mm (the page lists cm)
S0_SKIN_LUM_SPLIT = 0.366                       # luminance halfway between the page's Skin III (0.467) and IV (0.265)
S0_DOME_DEG = (24.0, 28.0)                      # cornea dome: casts shadows inside 24 deg of the gaze axis, none past 28


def s0_switches():
    s = {x.strip() for x in os.environ.get('CHARGEN_S0', '').split(',') if x.strip()}
    bad = s - set(S0_NAMES)
    if bad:
        raise ValueError(f'CHARGEN_S0: unknown {sorted(bad)}; known {S0_NAMES}')
    for a, b in (('S1', 'S2'), ('H1', 'H2')):
        if a in s and b in s:
            raise ValueError(f'CHARGEN_S0: {a} and {b} change the same setting')
    return s


def s0_head(spec, s0):
    """Head-side Stage 0 changes. Runs after the v5 skin, hair and brow passes and before the objects are collected."""
    info = {}
    if 'S1' in s0 or 'S2' in s0:
        info['sss'] = s0_skin_sss(s0)
    if 'SP' in s0:
        info['spec_lobes'] = s0_spec_lobes()
    if 'H3' in s0:
        info['hair_model'] = s0_hair_huang()
    if 'E' in s0:
        info['eyes'] = s0_eyes()
    spec['s0'] = sorted(s0)
    spec['s0_info'] = info


def s0_scene(env, spec, s0):
    if 'H1' in s0:
        env.cycles_curves.shape = 'THICK'
    if 'H2' in s0:
        env.cycles_curves.shape = 'THICK_LINEAR'
    if 'H3' in s0:
        env.cycles.max_bounces, env.cycles.glossy_bounces, env.cycles.transmission_bounces = 32, 16, 32
    spec.setdefault('s0_info', {})['scene'] = {
        'curve_shape': env.cycles_curves.shape, 'bounces_total_glossy_transmission':
        [env.cycles.max_bounces, env.cycles.glossy_bounces, env.cycles.transmission_bounces],
        'final_spp_denoise': [S0_SPP, False] if 'N' in s0 else 'cli spp, OIDN'}


def _skin_bsdf():
    hd = bpy.data.objects['ICT_Head']
    nt = hd.active_material.node_tree
    return hd, nt, next(n for n in nt.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled')


def s0_skin_sss(s0):
    import head as headlib
    _, _, b = _skin_bsdf()
    if 'S1' in s0:
        rad, which = S0_RADIUS_A, 'A: Weyrich 2006 (deck6/render_hero.py)'
    else:
        rgb = np.asarray(headlib._STATE['skin'].get('base_rgb') or headlib.tone_rgb(0.35), np.float64)
        lum = float(rgb @ np.array([0.2126, 0.7152, 0.0722]))
        grp = 'I-III' if lum >= S0_SKIN_LUM_SPLIT else 'IV-VI'
        rad, which = S0_RADIUS_B[grp], f'B: physicallybased.info Skin {grp} (albedo luminance {lum:.3f})'
    b.subsurface_method = 'RANDOM_WALK_SKIN'
    b.inputs['Subsurface Weight'].default_value = 1.0
    b.inputs['Subsurface Radius'].default_value = rad
    b.inputs['Subsurface Scale'].default_value = 0.001          # radius in mm; the scene unit is the metre
    b.inputs['Subsurface IOR'].default_value = 1.4
    b.inputs['Subsurface Anisotropy'].default_value = 0.8
    return {'radius_mm': list(rad), 'set': which, 'weight': 1.0, 'anisotropy': 0.8, 'subsurface_ior': 1.4}


def s0_spec_lobes():
    """SP. v5 skin specular: one lobe (IOR 1.4, Specular IOR Level 0.5, Roughness = noise map r0 +- 0.08) plus the oil coat
    (Coat Weight 0.35 x photo_oil, zero outside forehead, nose and chin; Coat Roughness 0.28; Coat IOR 1.45).
    SP changes three things and keeps IOR, Specular IOR Level and Coat IOR:
      base Roughness += -0.10 x nose - 0.05 x max(forehead, chin) + 0.08 x cheeks, clamped to 0.2-0.8
      Coat Weight     = 0.35 x photo_oil + 0.15 x (1 - 0.6 x cheeks): a second lobe over all skin, weakest on the cheeks
      Coat Roughness  = 0.75 x the local base roughness (clamped 0.15-0.6) instead of the constant 0.28
    (Weyrich 2006: nose smoothest, nose and forehead most specular; two lobes as in MetaHuman and d'Eon & Luebke)."""
    hd, nt, b = _skin_bsdf()
    me = hd.data
    V = _head_verts(hd)
    if len(V) != len(me.vertices):
        return {'skipped': 'vertex count'}
    L = V[_lmk68()]

    def g(p, s):
        return np.exp(-0.5 * (np.linalg.norm(V - p, axis=1) / s) ** 2)
    nose = np.clip(g(L[30], 0.012) + g(L[29], 0.010) + 0.8 * g(L[28], 0.010) + 0.6 * g(L[27], 0.009), 0, 1)
    fore = g(0.5 * (L[19] + L[24]) + np.array([0.0, 0.0, 0.025]), 0.030)
    chin = g(L[8] + np.array([0.0, 0.0, 0.012]), 0.012)
    cheek = np.clip(sum(g(0.5 * (p + q) + np.array([0.0, 0.0, 0.008]), 0.022) for p, q in ((L[2], L[31]), (L[14], L[35]))),
                    0, 1)
    dr = -0.10 * nose - 0.05 * np.maximum(fore, chin) + 0.08 * cheek
    c2 = 0.15 * (1 - 0.6 * cheek)
    for nm, val in (('s0_rough', dr), ('s0_coat2', c2)):
        at = me.attributes.get(nm) or me.attributes.new(nm, 'FLOAT', 'POINT')
        at.data.foreach_set('value', val.astype(np.float32))

    def node(kind, **kw):
        x = nt.nodes.new(kind)
        x['photostyle'] = True                                  # removed with the other photo nodes by upgrade_skin
        for k, v in kw.items():
            setattr(x, k, v)
        return x
    rl = b.inputs['Roughness'].links
    if rl:
        rsrc = rl[0].from_socket
    else:
        vn = node('ShaderNodeValue')
        vn.outputs[0].default_value = b.inputs['Roughness'].default_value
        rsrc = vn.outputs[0]
    ar = node('ShaderNodeAttribute', attribute_name='s0_rough')
    add = node('ShaderNodeMath', operation='ADD')
    nt.links.new(rsrc, add.inputs[0])
    nt.links.new(ar.outputs['Fac'], add.inputs[1])
    cl = node('ShaderNodeClamp')
    cl.inputs['Min'].default_value, cl.inputs['Max'].default_value = 0.2, 0.8
    nt.links.new(add.outputs[0], cl.inputs['Value'])
    nt.links.new(cl.outputs['Result'], b.inputs['Roughness'])
    cr = node('ShaderNodeMath', operation='MULTIPLY')
    cr.inputs[1].default_value = 0.75
    nt.links.new(cl.outputs['Result'], cr.inputs[0])
    cc = node('ShaderNodeClamp')
    cc.inputs['Min'].default_value, cc.inputs['Max'].default_value = 0.15, 0.6
    nt.links.new(cr.outputs[0], cc.inputs['Value'])
    nt.links.new(cc.outputs['Result'], b.inputs['Coat Roughness'])
    cw = b.inputs['Coat Weight'].links
    a2 = node('ShaderNodeAttribute', attribute_name='s0_coat2')
    cadd = node('ShaderNodeMath', operation='ADD', use_clamp=True)
    if cw:
        nt.links.new(cw[0].from_socket, cadd.inputs[0])
    else:
        cadd.inputs[0].default_value = b.inputs['Coat Weight'].default_value
    nt.links.new(a2.outputs['Fac'], cadd.inputs[1])
    nt.links.new(cadd.outputs[0], b.inputs['Coat Weight'])
    face = np.linalg.norm(V - L[30], axis=1) < 0.09
    return {'d_rough_min_max': [round(float(dr.min()), 3), round(float(dr.max()), 3)],
            'coat2_min_max': [round(float(c2.min()), 3), round(float(c2.max()), 3)],
            'oil_coat_linked': bool(cw), 'face_mean_d_rough': round(float(dr[face].mean()), 4)}


def s0_hair_huang():
    n, mats = 0, set()
    for o in bpy.data.objects:
        if o.type != 'CURVES' or o.hide_render:
            continue
        for m in o.data.materials:
            if m is None or not m.use_nodes:
                continue
            for x in m.node_tree.nodes:
                if x.bl_idname == 'ShaderNodeBsdfHairPrincipled':
                    x.model = 'HUANG'
                    n += 1
                    mats.add(m.name)
    return {'nodes': n, 'materials': sorted(mats)}


def s0_follow_regional(obj):
    """The regional shape dials (headtools.apply_regional) move ICT_Head only. Give an ICT helper mesh the same
    displacement field (regional.basis at its own rest vertices, in the head's object space) so it stays on the lids.
    Returns the largest displacement in mm."""
    import head as headlib
    import regional
    vals = {k: float(v) for k, v in (headlib._STATE.get('regional') or {}).items() if v}
    me = obj.data
    kb = me.shape_keys.key_blocks.get('s0_regional') if me.shape_keys else None
    if not vals:
        if kb is not None:
            kb.value = 0.0
        return 0.0
    if me.shape_keys is None:
        obj.shape_key_add(name='Basis', from_mix=False)
    if kb is None:
        kb = obj.shape_key_add(name='s0_regional', from_mix=False)
    n = len(me.vertices)
    base = np.empty(n * 3, np.float32)
    me.shape_keys.key_blocks[0].data.foreach_get('co', base)
    base = base.reshape(n, 3).astype(np.float64)
    M = np.array(bpy.data.objects['ICT_Head'].matrix_world.inverted() @ obj.matrix_world)
    P = base @ M[:3, :3].T + M[:3, 3]
    D = sum(v * regional.basis(k, P) for k, v in vals.items())
    kb.data.foreach_set('co', (base + D @ np.linalg.inv(M[:3, :3]).T).astype(np.float32).ravel())
    kb.slider_min, kb.slider_max, kb.value = -1.0, 1.0, 1.0
    me.update_tag()
    return round(float(np.abs(D).max() * 1000), 3)


def _s0_dmin(P, Q):
    return np.min(np.linalg.norm(P[:, None] - Q[None], axis=2), axis=1)


def s0_eyes():
    import headtools
    hd = bpy.data.objects['ICT_Head']
    info = {}
    # cornea: roughness 0; the dome (within S0_DOME_DEG of the gaze axis, -Y at rest) blocks shadow rays like the glass
    # it is; the outer shell over the sclera keeps the v5 shadow pass-through
    cor = headtools.cornea_material()
    nt = cor.node_tree
    next(x for x in nt.nodes if x.bl_idname == 'ShaderNodeBsdfPrincipled').inputs['Roughness'].default_value = 0.0
    mix = next(x for x in nt.nodes if x.bl_idname == 'ShaderNodeMixShader')
    lp = next(x for x in nt.nodes if x.bl_idname == 'ShaderNodeLightPath')
    ad = nt.nodes.new('ShaderNodeAttribute')
    ad.attribute_name = 'eye_dir'
    sep = nt.nodes.new('ShaderNodeSeparateXYZ')
    nt.links.new(ad.outputs['Vector'], sep.inputs[0])
    outside = nt.nodes.new('ShaderNodeMapRange')                # eye_dir.y = -cos(angle from the gaze axis)
    outside.inputs['From Min'].default_value = -math.cos(math.radians(S0_DOME_DEG[0]))
    outside.inputs['From Max'].default_value = -math.cos(math.radians(S0_DOME_DEG[1]))
    outside.inputs['To Min'].default_value, outside.inputs['To Max'].default_value = 0.0, 1.0
    nt.links.new(sep.outputs['Y'], outside.inputs['Value'])
    fac = nt.nodes.new('ShaderNodeMath')
    fac.operation = 'MULTIPLY'
    nt.links.new(lp.outputs['Is Shadow Ray'], fac.inputs[0])
    nt.links.new(outside.outputs['Result'], fac.inputs[1])
    nt.links.new(fac.outputs[0], mix.inputs['Fac'])
    info['cornea'] = {'roughness': 0.0, 'shadow_dome_deg': list(S0_DOME_DEG), 'mnee': False}
    occ = bpy.data.objects.get('ICT_EyeOcclusion')
    if occ is not None:
        info['occlusion_regional_mm'] = s0_follow_regional(occ)
        bpy.context.view_layer.update()
        w, nloops = _s0_occ_weights(occ, _head_verts(occ))
        at = occ.data.attributes.get('s0_occ') or occ.data.attributes.new('s0_occ', 'FLOAT', 'POINT')
        at.data.foreach_set('value', w.astype(np.float32))
        occ.data.materials.clear()
        occ.data.materials.append(_s0_occlusion_material())
        occ.hide_render = False
        info['occlusion'] = {'verts': int(len(w)), 'rim_verts': nloops, 'w_mean': round(float(w.mean()), 3),
                             'w_max': round(float(w.max()), 3), 'share_w_over_0.1': round(float((w > 0.1).mean()), 3)}
    lac = bpy.data.objects.get('ICT_Lacrimal')
    if lac is not None:
        info['lacrimal_regional_mm'] = s0_follow_regional(lac)
        lac.data.materials.clear()
        lac.data.materials.append(_s0_tear_material())
        lac.hide_render = False
        info['lacrimal'] = True
    bpy.context.view_layer.update()
    return info


def _s0_occ_weights(obj, Vw):
    """Shadow strength on ICT's eye-occlusion mesh, which is one cap per eye over the whole eye opening with its rim
    tucked under the lids: exp(-(d / 2.5 mm)^2) of the distance d to the rim, scaled 0.25 under the lower lid and 0.6
    under the upper lid (smooth over +-2 mm around the cap's mid height), plus up to 0.15 toward the corners; capped at
    0.75 (first test renders at 0.5 / 0.75 / 0.9 read as eyeliner). Returns the weights and the number of rim vertices."""
    me = obj.data
    cnt = {}
    for p in me.polygons:
        vs = list(p.vertices)
        for i in range(len(vs)):
            e = (min(vs[i], vs[i - 1]), max(vs[i], vs[i - 1]))
            cnt[e] = cnt.get(e, 0) + 1
    rim_all = np.array(sorted({v for e, c in cnt.items() if c == 1 for v in e}), np.int64)
    w = np.zeros(len(Vw))
    for side in (-1.0, 1.0):
        idx = np.where(np.sign(Vw[:, 0]) == side)[0]
        rim = rim_all[np.sign(Vw[rim_all, 0]) == side]
        if len(rim) < 3 or len(idx) == 0:
            continue
        d = _s0_dmin(Vw[idx], Vw[rim])
        c = Vw[idx].mean(0)
        up = np.clip(0.5 + (Vw[idx, 2] - c[2]) / 0.004, 0, 1)
        half = max(float(np.ptp(Vw[idx][:, 0])) / 2, 1e-6)
        corner = np.clip((np.abs(Vw[idx, 0] - c[0]) / half - 0.6) / 0.4, 0, 1)
        w[idx] = np.clip((0.25 + 0.35 * up + 0.15 * corner) * np.exp(-(d / 0.0025) ** 2), 0, 0.75)
    return w, int(len(rim_all))


def _s0_occlusion_material(name='__s0_eye_occlusion'):
    """See-through darkening (a neutral-density layer tinted warm): colour = mix(white, tint, s0_occ) for camera and
    bounce rays; white (no effect) for shadow rays, so the lids' real shadows are not counted twice."""
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    at = nt.nodes.new('ShaderNodeAttribute')
    at.attribute_name = 's0_occ'
    lp = nt.nodes.new('ShaderNodeLightPath')
    inv = nt.nodes.new('ShaderNodeMath')
    inv.operation = 'SUBTRACT'
    inv.inputs[0].default_value = 1.0
    nt.links.new(lp.outputs['Is Shadow Ray'], inv.inputs[1])
    f = nt.nodes.new('ShaderNodeMath')
    f.operation = 'MULTIPLY'
    nt.links.new(at.outputs['Fac'], f.inputs[0])
    nt.links.new(inv.outputs[0], f.inputs[1])
    mx = nt.nodes.new('ShaderNodeMix')
    mx.data_type = 'RGBA'
    csock = lambda socks, nm: next(x for x in socks if x.name == nm and x.type == 'RGBA')
    nt.links.new(f.outputs[0], mx.inputs['Factor'])
    csock(mx.inputs, 'A').default_value = (1.0, 1.0, 1.0, 1.0)
    csock(mx.inputs, 'B').default_value = (0.2, 0.14, 0.12, 1.0)
    tr = nt.nodes.new('ShaderNodeBsdfTransparent')
    nt.links.new(csock(mx.outputs, 'Result'), tr.inputs['Color'])
    nt.links.new(tr.outputs['BSDF'], out.inputs['Surface'])
    return m


def _s0_tear_material(name='__s0_tear'):
    """Wet tear line: a thin water film, i.e. a sharp Fresnel-weighted reflection (IOR 1.336, roughness 0.03) over
    full see-through; no refraction (the film is a fraction of a millimetre thick) and no shadow."""
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    gl = nt.nodes.new('ShaderNodeBsdfGlossy')
    gl.inputs['Roughness'].default_value = 0.03
    tr = nt.nodes.new('ShaderNodeBsdfTransparent')
    fr = nt.nodes.new('ShaderNodeFresnel')
    fr.inputs['IOR'].default_value = 1.336
    m1 = nt.nodes.new('ShaderNodeMixShader')
    nt.links.new(fr.outputs['Fac'], m1.inputs['Fac'])
    nt.links.new(tr.outputs['BSDF'], m1.inputs[1])
    nt.links.new(gl.outputs['BSDF'], m1.inputs[2])
    lp = nt.nodes.new('ShaderNodeLightPath')
    tr2 = nt.nodes.new('ShaderNodeBsdfTransparent')
    m2 = nt.nodes.new('ShaderNodeMixShader')
    nt.links.new(lp.outputs['Is Shadow Ray'], m2.inputs['Fac'])
    nt.links.new(m1.outputs['Shader'], m2.inputs[1])
    nt.links.new(tr2.outputs['BSDF'], m2.inputs[2])
    nt.links.new(m2.outputs['Shader'], out.inputs['Surface'])
    return m


# ----------------------------------------------------------------------------------------------- G3 session
# G3 plumbing (notes/generator_v2_plan.md, milestone G3; out/g3/README.md). CHARGEN_G3=<names>, comma-separated, or
# PROD for all of them (render_photo.py --g3 does the same). Unset or empty: none of this code runs and render() above
# is v5. Every switch implies SESSION.
#   SESSION  one environment scene per worker, kept between images; a part is rebuilt only when its inputs change
#            (skin nodes, garment, skin-region attributes, brows, lashes, world). Writes the camera model (K, R, t),
#            projected 68- and 478-point landmarks with visibility, and iris points for the records
#   PD       Cycles Persistent Data: the synced scene stays on the GPU between renders. Reset at every new person (the
#            person's first render runs with it off), so nothing of one person can reach the next one's images
#   EXPR     expression, gaze and blink (photoreal/expr_v0.py) on the ICT controls; eyeballs rotated for gaze, with the
#            matching lid shapes; brows and lashes re-grown on the posed skin
#   LASH     lash seed, count and length per person (v5: seed 3, 120 + 50 lashes, 9.5 / 5.8 mm for everyone)
#   PSEED    per-person seeds and fine detail: redness and oil (skin_regions), frizz and flyaways, skin roughness, pore
#            strength, brow strands (v5 draws them per image)
#   REST     skin and cloth patterns on rest-position coordinates (the person's neutral head; the cloth's own vertices)
#   DGPU     OIDN denoising on the GPU (cycles.denoising_use_gpu)
#   EXR      a scene-linear multilayer EXR next to the PNG: Combined (before the view transform and the exposure),
#            Depth (camera z, metres) and Object Index (IndexOB: the mask classes below), float32, ZIP
#   MASK     an object-index mask (MASK_CLASSES) in the image's npz; iris and lips are cut out of the eye and skin
#            classes with projected geometry (iris circle on the eyeball, MediaPipe lip contours)
G3_NAMES = ('SESSION', 'PD', 'EXPR', 'LASH', 'PSEED', 'REST', 'DGPU', 'EXR', 'MASK')
MASK_CLASSES = {'background': 0, 'skin': 1, 'hair': 2, 'beard': 3, 'brows': 4, 'lashes': 5, 'eyes': 6, 'iris': 7,
                'teeth': 8, 'gums_tongue': 9, 'lips': 10, 'garment': 11, 'other': 12}
LASH_V5 = {'seed': 3, 'n_upper': 120, 'n_lower': 50, 'len_upper': 0.0095, 'len_lower': 0.0058}
EYE_YAW_MAX, EYE_PITCH_MAX = 35.0, 25.0          # degrees; a gaze request beyond this is clipped (and recorded)
IRIS_DEG = 23.5                                  # headtools.iris_material: iris edge 23.5 deg from the gaze axis
MP_LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
MP_LIPS_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
EYES = ('ICT_Eye_L', 'ICT_Eye_R')


def g3_switches(raw=None):
    raw = os.environ.get('CHARGEN_G3', '') if raw is None else raw
    s = {x.strip().upper() for x in str(raw).split(',') if x.strip()}
    if 'PROD' in s:
        s = (s - {'PROD'}) | set(G3_NAMES)
    bad = s - set(G3_NAMES)
    if bad:
        raise ValueError(f'CHARGEN_G3: unknown {sorted(bad)}; known {G3_NAMES} or PROD')
    if s:
        s.add('SESSION')
    return s


def person_settings(person_seed, g3):
    """Settings drawn from the person seed. PSEED: Label detail (skin and brow seeds, roughness, pores, frizz);
    LASH: lash seed (Label detail) and lash count and length (Label, tool due G11b); EXPR: the expression style gains
    (Nuisance). Distributions are v5's per-image ones; the sub-seeds are default_rng([person_seed, tag])."""
    ps = int(person_seed)

    def sub(tag):
        return int(np.random.default_rng([ps, tag]).integers(1 << 30))
    out = {}
    if 'PSEED' in g3:
        r = np.random.default_rng([ps, 23])
        h = np.random.default_rng([sub(3), 3])
        out.update(skin_seed=sub(11), brow_seed=sub(14), skin_rough=round(float(r.uniform(0.40, 0.52)), 3),
                   pore_strength=round(float(r.uniform(0.15, 0.35)), 3), frizz=round(float(h.uniform(0.6, 1.4)), 3),
                   flyaway=round(float(h.uniform(0.005, 0.02)), 4))
    if 'LASH' in g3:
        r = np.random.default_rng([ps, 17])
        up = float(r.uniform(0.0075, 0.012))                      # plan 2.4: lashes 6-12 mm
        out['lash'] = {'seed': int(r.integers(1 << 30)), 'n_upper': int(r.integers(90, 161)),
                       'n_lower': int(r.integers(35, 66)), 'len_upper': round(up, 5),
                       'len_lower': round(up * float(r.uniform(0.5, 0.7)), 5)}
    if 'EXPR' in g3:
        import expr_v0
        out['expr_style'] = expr_v0.person_style(ps)
    return out


def set_expression(weights):
    """Set all 53 ICT expression controls (missing keys = 0) and re-evaluate the drivers, as head._apply_identity
    does for the identity. Returns the non-zero controls."""
    import expr_v0
    ctl = bpy.data.objects['ICT_Controls']
    unknown = sorted(set(weights) - set(expr_v0.KEYS))
    if unknown:
        raise ValueError(f'unknown expression controls {unknown}')
    applied = {}
    for k in expr_v0.KEYS:
        if k in ctl.keys():
            v = float(weights.get(k, 0.0))
            ctl[k] = v
            if v:
                applied[k] = v
    ctl.update_tag()
    sc = bpy.context.scene
    sc.frame_set(sc.frame_current)
    for o in bpy.data.objects:
        if o.name.startswith('ICT_') and o.data is not None and getattr(o.data, 'shape_keys', None):
            o.data.update_tag()
    bpy.context.view_layer.update()
    return applied


def set_rest_attr(obj):
    """'rest' point attribute = the object's evaluated vertex positions in object space now (G3 REST)."""
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get('co', co)
    ev.to_mesh_clear()
    if n != len(obj.data.vertices):
        return False
    at = obj.data.attributes.get('rest') or obj.data.attributes.new('rest', 'FLOAT_VECTOR', 'POINT')
    at.data.foreach_set('vector', co)
    obj.data.update_tag()
    return True


def _mp478():
    return json.load(open(os.path.join(ROOT, 'assets', 'ict', 'mp478_calibrated.json')))['mp478']


def eye_geometry():
    """World-space eyeball centre and radius per eye (sphere fit to the inner shell, polygons >= 800, as
    headtools.eye_materials does at rest) and the eye objects' matrices, at the person's neutral pose."""
    import headtools
    out = {}
    for name in EYES:
        o = bpy.data.objects.get(name)
        if o is None:
            continue
        V = _head_verts(o)
        inner = sorted({v for p in o.data.polygons if p.index >= 800 for v in p.vertices})
        c, r = headtools._sphere_fit(V[inner].astype(np.float64))
        out[name] = {'centre': np.asarray(c, np.float64), 'radius': float(r), 'matrix': o.matrix_world.copy()}
    return out


def _gaze_rot3(yaw, pitch):
    """Rotation taking the rest gaze axis (-Y) to (sin yaw cos pitch, -cos yaw cos pitch, sin pitch), no roll."""
    return Matrix.Rotation(yaw, 3, 'Z') @ Matrix.Rotation(-pitch, 3, 'X')


def _mask_class(o):
    n = o.name
    if n == 'ICT_Head':
        return 'skin'
    if n.startswith('Hair'):
        return 'hair'
    if n.startswith('__photo_brows'):
        return 'brows'
    if n.startswith('Lashes'):
        return 'lashes'
    if n in EYES:
        return 'eyes'
    if n == 'ICT_Teeth':
        return 'teeth'
    if n == 'ICT_GumsTongue':
        return 'gums_tongue'
    if n.startswith('__photo_garment'):
        return 'garment'
    if n.startswith('__env_backdrop'):
        return 'background'
    return 'other'


def _world_bvh(o):
    from mathutils.bvhtree import BVHTree
    dg = bpy.context.evaluated_depsgraph_get()
    ev = o.evaluated_get(dg)
    me = ev.to_mesh()
    me.calc_loop_triangles()
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get('co', co)
    tri = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get('vertices', tri)
    ev.to_mesh_clear()
    M = np.array(o.matrix_world)
    W = co.reshape(-1, 3).astype(np.float64) @ M[:3, :3].T + M[:3, 3]
    return BVHTree.FromPolygons(W.tolist(), tri.reshape(-1, 3).tolist(), all_triangles=True)


def _visible(cam_loc, X, bvhs, tol=0.001):
    """True where the segment from the camera centre to the point hits no occluder more than tol (m) before it."""
    o = Vector(cam_loc)
    vis = np.ones(len(X), bool)
    for i, p in enumerate(X):
        d = Vector([float(v) for v in p]) - o
        L = d.length
        d.normalize()
        for b in bvhs:
            if b.ray_cast(o, d, max(L - tol, 0.0))[0] is not None:
                vis[i] = False
                break
    return vis


def _poly_mask(uv, h, w):
    """Even-odd fill of a closed polygon at pixel centres (uv: continuous pixel coordinates, origin top-left)."""
    m = np.zeros((h, w), bool)
    if len(uv) < 3 or not np.all(np.isfinite(uv)):
        return m
    x0, x1 = max(0, int(np.floor(uv[:, 0].min()))), min(w, int(np.ceil(uv[:, 0].max())) + 1)
    y0, y1 = max(0, int(np.floor(uv[:, 1].min()))), min(h, int(np.ceil(uv[:, 1].max())) + 1)
    if x1 <= x0 or y1 <= y0:
        return m
    ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float64) + 0.5
    inside = np.zeros(ys.shape, bool)
    xj, yj = uv[-1]
    for xi, yi in uv:
        if yi != yj:
            cross = (yi > ys) != (yj > ys)
            inside ^= cross & (xs < (xj - xi) * (ys - yi) / (yj - yi) + xi)
        xj, yj = xi, yi
    m[y0:y1, x0:x1] = inside
    return m


def _gpu_names():
    try:
        prefs = bpy.context.preferences.addons['cycles'].preferences
        return [d.name for d in prefs.devices if d.use and d.type != 'CPU']
    except Exception:
        return []


def _save_exr(env, path):
    """The last render's passes as one multilayer EXR (scene-linear: no view transform, no view exposure)."""
    ims = env.render.image_settings
    try:
        ims.media_type = 'MULTI_LAYER_IMAGE'
        ims.file_format = 'OPEN_EXR_MULTILAYER'
        ims.color_depth = '32'
        ims.exr_codec = 'ZIP'
        if hasattr(ims, 'use_exr_interleave'):
            ims.use_exr_interleave = True
        bpy.data.images['Render Result'].save_render(path, scene=env)
    finally:
        ims.media_type = 'IMAGE'
        ims.file_format = 'PNG'
        ims.color_mode = 'RGB'
        ims.color_depth = '16'


class _V5NewCamera:
    """v5's render() calls _flash() right after _camera() made a new camera object, whose matrix_world is still the
    identity (nothing has evaluated it yet), so v5's flash sits at world (0, 0.04, 0) rather than on the camera. The
    session keeps one camera object, whose matrix_world is the previous image's, so it passes this stand-in to keep v5
    parity. Moving the flash onto the camera would change pixels; it is listed in out/g3/README.md as a v5 finding."""
    matrix_world = Matrix.Identity(4)


_V5_NEW_CAMERA = _V5NewCamera()


class Session:
    """G3 production renderer for one worker process (see the switch list above).

        s = Session(g3_switches('PROD'))
        head.set_recipe(recipe); head.sync(); s.begin_person(person_id, person_seed)
        out = s.image(path_png, spec, expr=expr_v0.sample(spec['seed'], s.pset.get('expr_style')), npz_path=...)
        s.close()

    image() returns render()'s dict plus out['g3'] (record parts: exposure, expression and gaze as applied, camera
    model, render settings, timings, what was rebuilt). With only SESSION on, the scene at render time is v5's.
    """

    def __init__(self, g3, res=1024, samples=96, device='GPU'):
        self.g3 = set(g3) | {'SESSION'}
        self.res, self.samples, self.device = int(res), int(samples), device
        self.env = None
        self.pid = None
        self.pset = {}
        self.keys = {}
        self.eyes = {}
        self.posed = False
        self.fresh = False
        self.hdri_recent = []
        self.garment_info = None
        self.n_images = 0
        self.attrs_ok = False
        self.skin_nodes = False
        self.rest_ok = None

    # --------------------------------------------------------------------------------------------- person
    def begin_person(self, person_id, person_seed):
        """Call after head.set_recipe() and head.sync(). Pins the neutral face geometry, measures the eyes, draws
        the per-person settings and (REST) stores the rest positions."""
        global _FACE_GEOM
        if self.posed or 'EXPR' in self.g3:
            set_expression({})                                      # head.sync zeroes them only when the identity changes
            self._reset_eyes()
            self.posed = False
        self.pid, self.person_seed = person_id, int(person_seed)
        _FACE_GEOM = None
        _FACE_GEOM = _face_geometry()
        self.eyes = eye_geometry()
        self.pset = person_settings(self.person_seed, self.g3)
        self.rest_ok = set_rest_attr(bpy.data.objects['ICT_Head']) if 'REST' in self.g3 else None
        self.keys = {}
        self.fresh = 'PD' in self.g3                                # the person's first render: Persistent Data off
        return dict(self.pset)

    def _reset_eyes(self):
        for name, g in self.eyes.items():
            o = bpy.data.objects.get(name)
            if o is not None:
                o.matrix_world = g['matrix']

    # --------------------------------------------------------------------------------------------- helpers
    def _neutral(self):
        set_expression({})
        self._reset_eyes()
        bpy.context.view_layer.update()
        self.posed = False
        self.keys.pop('pose', None)

    def _gaze(self, gaze, cam_loc):
        """Per-eye (yaw, pitch) in radians for a gaze request and the lid weights for them. 'camera' and 'near' aim
        each eye at the camera centre (so the eyes converge), plus the offsets; 'away' turns both eyes by the given
        angles from straight ahead (-Y)."""
        import expr_v0
        rot, info = {}, {}
        for name, g in self.eyes.items():
            if gaze['mode'] == 'away':
                yaw, pitch = math.radians(gaze['yaw_deg']), math.radians(gaze['pitch_deg'])
            else:
                d = np.asarray(cam_loc, np.float64) - g['centre']
                d /= np.linalg.norm(d)
                yaw = math.atan2(d[0], -d[1]) + math.radians(gaze.get('yaw_deg', 0.0))
                pitch = math.asin(float(np.clip(d[2], -1, 1))) + math.radians(gaze.get('pitch_deg', 0.0))
            yd, pd = math.degrees(yaw), math.degrees(pitch)
            yc = float(np.clip(yd, -EYE_YAW_MAX, EYE_YAW_MAX))
            pc = float(np.clip(pd, -EYE_PITCH_MAX, EYE_PITCH_MAX))
            rot[name] = (math.radians(yc), math.radians(pc))
            info[name] = {'yaw_deg': yc, 'pitch_deg': pc, 'requested_yaw_deg': yd, 'requested_pitch_deg': pd,
                          'clipped': bool(yc != yd or pc != pd)}
        L, R = info.get('ICT_Eye_L', {}), info.get('ICT_Eye_R', {})
        lid = expr_v0.gaze_lid_weights(L.get('yaw_deg', 0.0), L.get('pitch_deg', 0.0), R.get('yaw_deg', 0.0),
                                       R.get('pitch_deg', 0.0))
        return rot, lid, info

    def _pose(self, weights, rot):
        applied = set_expression(weights)
        for name, g in self.eyes.items():
            o = bpy.data.objects.get(name)
            yaw, pitch = rot.get(name, (0.0, 0.0))
            T = Matrix.Translation(Vector(g['centre'].tolist()))
            o.matrix_world = T @ _gaze_rot3(yaw, pitch).to_4x4() @ T.inverted() @ g['matrix']
        bpy.context.view_layer.update()
        self.posed = True
        return applied

    def _iris_points(self, rot):
        """Per eye: pupil centre and 8 points on the iris edge, on the inner eyeball sphere ((2 x 9) x 3, world)."""
        pts = []
        for name in EYES:
            g = self.eyes.get(name)
            if g is None:
                pts += [np.full(3, np.nan)] * 9
                continue
            Rm = np.array(_gaze_rot3(*rot.get(name, (0.0, 0.0))))
            f, u, v = Rm @ np.array([0.0, -1.0, 0.0]), Rm @ np.array([1.0, 0.0, 0.0]), Rm @ np.array([0.0, 0.0, 1.0])
            c, r, a = g['centre'], g['radius'], math.radians(IRIS_DEG)
            pts.append(c + r * f)
            for k in range(8):
                ph = 2 * math.pi * k / 8
                pts.append(c + r * (math.cos(a) * f + math.sin(a) * (math.cos(ph) * u + math.sin(ph) * v)))
        return np.array(pts)

    def _render(self, env):
        env.render.use_persistent_data = 'PD' in self.g3 and not self.fresh
        bpy.ops.render.render(write_still=True, scene=env.name)
        self.fresh = False

    def _link(self, env, extra):
        """Link the character objects in v5's order (character_objects, then garment and brows) when the set changed."""
        src = bpy.context.scene
        want = []
        for o in list(character_objects(src)) + [x for x in extra if x is not None]:
            if o not in want:
                want.append(o)
        have = [o for o in env.collection.objects if not o.name.startswith('__env_')]
        if [o.name for o in have] == [o.name for o in want]:
            return False
        for o in have:
            env.collection.objects.unlink(o)
        for o in want:
            env.collection.objects.link(o)
        return True

    # --------------------------------------------------------------------------------------------- image
    def image(self, out_path, spec, expr=None, exposure_ev=None, npz_path=None):
        g3, t_start = self.g3, time.perf_counter()
        tm, rebuilt = {}, []
        src = bpy.context.scene
        coord = 'rest' if 'REST' in g3 else 'object'
        off = {x for x in os.environ.get('CHARGEN_V3_OFF', '').split(',') if x}
        style3 = int(spec.get('style', 1)) >= 3
        if style3 and off:
            spec['v3_off'] = sorted(off)
        s0 = s0_switches()
        force = bool(s0)                                        # Stage 0 head changes: rebuild everything, as v5
        eff = dict(spec)                                        # the image spec with the person-level values (PSEED)
        for k in ('skin_rough', 'pore_strength', 'frizz', 'flyaway'):
            if k in self.pset:
                eff[k] = self.pset[k]
        k_garment = (self.pid, 'v1' if (not style3 or 'garment' in off) else 'v3', tuple(spec['garment_rgb']),
                     spec['collar_drop'], spec['build'], coord, spec['seed'] if style3 and 'garment' not in off else 0)
        want_regions = style3 and 'skin' not in off
        k_attrs = (self.pid, self.pset.get('skin_seed', spec['seed'])) if want_regions else None
        if self.posed and (force or self.keys.get('garment') != k_garment or (k_attrs and self.keys.get('attrs') != k_attrs)):
            self._neutral()                                     # garment and skin regions are built on the neutral head
        # head side: v5 order (eyes, skin nodes, garment, skin regions, v3 hair, brows), each only when it changed
        if force or self.keys.get('person') != self.pid:
            hide_lash_cards()
            photo_eyes()
            self.keys['person'] = self.pid
            rebuilt.append('eyes')
        k_skin = (self.pid, eff['pore_strength'], eff['skin_rough'], coord)
        if force or self.keys.get('skin') != k_skin:
            upgrade_skin(eff, coord=coord)
            self.keys['skin'], self.skin_nodes = k_skin, False
            rebuilt.append('skin_nodes')
        if force or self.keys.get('garment') != k_garment:
            old = bpy.data.objects.get('__photo_garment')
            old_me = old.data if old is not None else None
            if k_garment[1] == 'v1':
                garment = build_garment(spec, coord=coord)
            else:
                garment = build_garment_v3(spec)
            if old_me is not None and old_me.users == 0:
                bpy.data.meshes.remove(old_me)
            self.garment_info = spec.get('_garment')
            self.keys['garment'] = k_garment
            rebuilt.append('garment')
        else:
            garment = bpy.data.objects.get('__photo_garment')
            if self.garment_info is not None:
                spec['_garment'] = self.garment_info
        if want_regions:
            if force or self.keys.get('attrs') != k_attrs:
                self.attrs_ok = skin_region_attrs({'seed': k_attrs[1]}) is not None
                bpy.data.objects['ICT_Head'].data.update_tag()
                self.keys['attrs'] = k_attrs
                rebuilt.append('skin_regions')
            if self.attrs_ok and not self.skin_nodes:
                skin_region_nodes()
                self.skin_nodes = True
            if 'hair' not in off:
                hair_v3(eff)
                scalp_shade()
                if '_hair' in eff:
                    spec['_hair'] = eff.pop('_hair')
                rebuilt.append('hair_v3')
        if self.env is None:
            self.env = envrender._env_scene()
            vl = self.env.view_layers[0]
            if 'EXR' in g3 or 'MASK' in g3:
                vl.use_pass_z = True
                vl.use_pass_object_index = True
        env = self.env
        for o in list(env.collection.objects):                  # last image's lights, flash and backdrop
            if o.name.startswith('__env_') and o.name != '__env_cam':
                bpy.data.objects.remove(o)
        cam, dist = _camera(env, spec, self.res)
        # expression and gaze (EXPR) after the camera, so 'camera' gaze can aim at it
        ex_rec = None
        if 'EXPR' in g3:
            ex = expr or {'weights': {}, 'gaze': {'mode': 'camera', 'yaw_deg': 0.0, 'pitch_deg': 0.0}}
            rot, lid, ginfo = self._gaze(ex['gaze'], cam.location)
            weights = dict(ex.get('weights', {}))
            for k, v in lid.items():
                weights[k] = weights.get(k, 0.0) + v
            k_pose = json.dumps([sorted(weights.items()), sorted((n, list(r)) for n, r in rot.items())])
            if force or self.keys.get('pose') != k_pose:
                applied = self._pose(weights, rot)
                self.keys['pose'] = k_pose
                rebuilt.append('pose')
            else:
                applied = {k: float(v) for k, v in weights.items() if v}
            ex_rec = {'sampled': ex, 'lid_weights': lid, 'controls_applied': applied, 'gaze_applied': ginfo}
        else:
            rot = {}
        pose_key = self.keys.get('pose', 'neutral')
        brows = None
        if spec.get('brows', True):
            k_brows = (self.pid, self.pset.get('brow_seed', spec['seed']), pose_key)
            if force or self.keys.get('brows') != k_brows or bpy.data.objects.get('__photo_brows') is None:
                brows = make_brows({'seed': k_brows[1]})
                self.keys['brows'] = k_brows
                rebuilt.append('brows')
            else:
                brows = bpy.data.objects.get('__photo_brows')
        if 'EXPR' in g3 or 'LASH' in g3:
            lp = self.pset.get('lash', LASH_V5)
            k_lash = (self.pid, json.dumps(lp, sort_keys=True), pose_key)
            if force or self.keys.get('lash') != k_lash:
                import hairtools
                for o in [o for o in bpy.data.objects if o.name.startswith('Lashes')]:
                    d = o.data
                    bpy.data.objects.remove(o)
                    if d is not None and d.users == 0:
                        bpy.data.hair_curves.remove(d)
                hairtools.make_lashes(bpy.data.objects['ICT_Head'], n_upper=lp['n_upper'], n_lower=lp['n_lower'],
                                      len_upper=lp['len_upper'], len_lower=lp['len_lower'], seed=lp['seed'], melanin=0.95)
                self.keys['lash'] = k_lash
                rebuilt.append('lashes')
        if s0:
            s0_head(spec, s0)
        relinked = self._link(env, [garment, brows])
        if 'EXR' in g3 or 'MASK' in g3:
            for o in env.collection.objects:
                if not o.name.startswith('__env_'):
                    c = MASK_CLASSES[_mask_class(o)]
                    if o.pass_index != c:
                        o.pass_index = c
        r = env.render
        r.engine = 'CYCLES'
        r.resolution_percentage = 100
        r.film_transparent = False
        r.image_settings.file_format = 'PNG'
        r.image_settings.color_mode = 'RGB'
        r.image_settings.color_depth = '16'
        env.cycles.device = envrender.setup_cycles_device(self.device)
        env.cycles.use_adaptive_sampling = True
        if 'DGPU' in g3:
            env.cycles.denoising_use_gpu = True
        if s0:
            s0_scene(env, spec, s0)
        ctr, span, _ = _face_geometry()
        if spec.get('setting') == 'studio':
            env.world = None
            self.keys.pop('world', None)
            envrender._lights(env, spec.get('rig', 'studio'), Vector(ctr.tolist()), 0.25, float(spec.get('rig_az', 0.0)))
            _backdrop(env, spec, cam, ctr)
        else:
            k_world = (spec['hdri'], spec['hdri_rot'], HDRI_HI)
            if force or self.keys.get('world') != k_world or env.world is None:
                _world(env, spec, keep_images=True)
                self.keys['world'] = k_world
                rebuilt.append('world')
                self._free_old_hdris(spec['hdri_loaded'])
            else:
                spec['hdri_loaded'] = os.path.basename(hdri_file(spec['hdri']))
            if spec.get('flash'):
                _flash(env, _V5_NEW_CAMERA, dist)               # v5 parity, see _V5_NEW_CAMERA
        tm['setup_s'] = time.perf_counter() - t_start
        # metering preview (v5), skipped when the exposure is given
        t0 = time.perf_counter()
        full = (r.resolution_x, r.resolution_y)
        cd = cam.data
        face_lum = None
        if exposure_ev is None:
            env.view_settings.view_transform = 'Standard'
            env.view_settings.look = 'None'
            env.view_settings.exposure = 0.0
            r.resolution_x, r.resolution_y = max(16, full[0] // 10), max(16, full[1] // 10)
            env.cycles.samples, env.cycles.use_denoising = 8, False
            dof = cd.dof.use_dof
            cd.dof.use_dof = False
            prev = out_path + '.meter.png'
            r.image_settings.color_depth = '8'
            r.filepath = prev
            self._render(env)
            px, w, h = _meter(env, prev)
            os.remove(prev)
            lin = np.where(px <= 0.04045, px / 12.92, ((px + 0.055) / 1.055) ** 2.4)
            lum = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
            fx, fy = 0.5 + float(spec['offset_x']), 1 - float(spec['face_y'])
            bw, bh = 0.18 * min(w, h) / w, 0.18 * min(w, h) / h
            x0, x1 = int((fx - bw) * w), int((fx + bw) * w)
            y0, y1 = int((fy - bh) * h), int((fy + bh) * h)
            face_lum = float(np.median(lum[max(0, y0):max(y0 + 1, y1), max(0, x0):max(x0 + 1, x1)]))
            ev = float(np.clip(math.log2(float(spec['face_target']) / max(face_lum, 1e-5)), -6, 6))
            cd.dof.use_dof = dof
            r.resolution_x, r.resolution_y = full
            r.image_settings.color_depth = '16'
        else:
            ev = float(exposure_ev)
        tm['meter_s'] = time.perf_counter() - t0
        # final render (v5)
        env.view_settings.view_transform = 'AgX'
        try:
            env.view_settings.look = spec['look']
        except TypeError:
            env.view_settings.look = 'None'
        env.view_settings.exposure = ev
        env.cycles.samples, env.cycles.use_denoising = self.samples, True
        if 'N' in s0:
            env.cycles.samples, env.cycles.use_denoising = S0_SPP, False
        r.filepath = out_path
        t0 = time.perf_counter()
        self._render(env)
        tm['render_s'] = time.perf_counter() - t0
        settings = self._settings(env)
        # outputs beyond v5
        t0 = time.perf_counter()
        exr_path = None
        if 'EXR' in g3 or 'MASK' in g3:
            exr_path = os.path.splitext(out_path)[0] + ('.exr' if 'EXR' in g3 else '.tmp.exr')
            _save_exr(env, exr_path)
        tm['exr_s'] = time.perf_counter() - t0
        t0 = time.perf_counter()
        cam_rec, arrays = self._camera_model(env, cam, rot)
        cam_rec['lens_type'] = spec.get('kind')
        tm['camera_s'] = time.perf_counter() - t0
        t0 = time.perf_counter()
        mask_info = None
        if 'MASK' in g3:
            arrays['mask'], mask_info = self._mask(exr_path, arrays)
            if 'EXR' not in g3:
                os.remove(exr_path)
                exr_path = None
        tm['mask_s'] = time.perf_counter() - t0
        if npz_path:
            os.makedirs(os.path.dirname(npz_path) or '.', exist_ok=True)
            np.savez_compressed(npz_path, **arrays)
        tm['total_s'] = time.perf_counter() - t_start
        self.n_images += 1
        out = {'path': out_path, 'exposure_ev': round(ev, 3), 'face_lum_preview': None if face_lum is None else round(face_lum, 5),
               'resolution': list(full), 'camera_distance_m': round(dist, 3), 'studio': False,
               'garment': spec.pop('_garment', None), 'hair': spec.pop('_hair', None)}
        out['g3'] = {'switches': sorted(g3), 'exposure_ev_exact': ev, 'metered': exposure_ev is None,
                     'person_settings': dict(self.pset), 'expression': ex_rec, 'camera': cam_rec, 'render': settings,
                     'outputs': {'png': out_path, 'exr': exr_path, 'npz': npz_path,
                                 'mask_classes': MASK_CLASSES if 'MASK' in g3 else None, 'mask': mask_info},
                     'timing': {k: round(v, 4) for k, v in tm.items()}, 'rebuilt': rebuilt, 'relinked': relinked,
                     'coord': coord, 'rest_ok': self.rest_ok, 'image_index_in_worker': self.n_images - 1}
        return out

    def _free_old_hdris(self, current):
        """Free HDRIs not used by this image or the one before (see _world's keep_images)."""
        self.hdri_recent = [x for x in self.hdri_recent if x != current][-1:] + [current]
        keep = set(self.hdri_recent)
        for im in list(bpy.data.images):
            if im.users == 0 and im.filepath.lower().endswith('.hdr') and os.path.basename(im.filepath) not in keep:
                bpy.data.images.remove(im)

    def _settings(self, env):
        c = env.cycles
        rec = {'blender': bpy.app.version_string, 'engine': env.render.engine, 'device': str(c.device),
               'compute': envrender._GPU_STATE.get('kind'), 'samples': int(c.samples),
               'adaptive': bool(c.use_adaptive_sampling), 'adaptive_threshold': float(c.adaptive_threshold),
               'denoise': bool(c.use_denoising), 'denoiser': str(c.denoiser),
               'denoising_use_gpu': bool(getattr(c, 'denoising_use_gpu', False)),
               'denoising_input_passes': str(c.denoising_input_passes),
               'persistent_data': bool(env.render.use_persistent_data), 'seed': int(c.seed),
               'curve_shape': str(env.cycles_curves.shape),
               'bounces': [int(c.max_bounces), int(c.diffuse_bounces), int(c.glossy_bounces), int(c.transmission_bounces)],
               'view_transform': env.view_settings.view_transform, 'look': env.view_settings.look,
               'exposure': float(env.view_settings.exposure), 'passes_z_index': bool(env.view_layers[0].use_pass_object_index)}
        rec['settings_hash'] = hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()[:16]
        rec['gpus'] = _gpu_names()
        return rec

    def _camera_model(self, env, cam, rot):
        """K, R, t (OpenCV: x right, y down, z forward; pixels from the top-left corner) from the camera's own settings;
        landmarks (68, 478) and iris points in 3D, projected with K, R, t and with Blender's world_to_camera_view, and
        their visibility (head and garment as occluders; hair is not)."""
        import camgeom
        from bpy_extras.object_utils import world_to_camera_view
        env.view_layers[0].update()
        cd = cam.data
        rx, ry = env.render.resolution_x, env.render.resolution_y
        M = np.array(Matrix.Translation(cam.location) @ cam.rotation_euler.to_matrix().to_4x4())
        Mw = np.array(cam.matrix_world)
        K = camgeom.intrinsics(rx, ry, cd.lens, cd.sensor_width, cd.sensor_height, cd.sensor_fit, cd.shift_x, cd.shift_y)
        R, t = camgeom.extrinsics(M)
        hd = bpy.data.objects['ICT_Head']
        V = _head_verts(hd)
        sets = {'lmk68': V[_lmk68()], 'lmk478': V[_mp478()], 'iris': self._iris_points(rot)}
        occ = [_world_bvh(o) for o in (hd, bpy.data.objects.get('__photo_garment')) if o is not None]
        arrays = {'K': K, 'R': R, 't': t, 'cam_to_world': M, 'resolution': np.array([rx, ry]),
                  'eye_centres': np.array([self.eyes[n]['centre'] if n in self.eyes else np.full(3, np.nan) for n in EYES])}
        worst = 0.0
        for name, X in sets.items():
            X = np.asarray(X, np.float64)
            uv, z = camgeom.project(K, R, t, X)
            ub = np.array([world_to_camera_view(env, cam, Vector(p.tolist()))[:] for p in X])
            ub = np.c_[ub[:, 0] * rx, (1.0 - ub[:, 1]) * ry]
            inf = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < rx) & (uv[:, 1] >= 0) & (uv[:, 1] < ry)
            vis = _visible(cam.location, X, occ) & inf
            arrays.update({f'{name}_3d': X, f'{name}_uv': uv, f'{name}_uv_blender': ub, f'{name}_in_frame': inf,
                           f'{name}_vis': vis})
            ok = np.isfinite(uv).all(1)
            if ok.any():
                worst = max(worst, float(np.abs(uv[ok] - ub[ok]).max()))
        L = arrays['lmk68_uv']
        fx = float(K[0, 0])
        ar = rx / ry
        if cd.sensor_fit == 'VERTICAL' or (cd.sensor_fit == 'AUTO' and ry > rx):
            sh = cd.sensor_height if cd.sensor_fit == 'VERTICAL' else cd.sensor_width
            sw = sh * ar
        else:
            sw = cd.sensor_width
            sh = sw / ar
        f35 = cd.lens * math.hypot(36.0, 24.0) / math.hypot(sw, sh)   # same diagonal field of view on 36 x 24 mm
        ctr = np.asarray(_face_geometry()[0], np.float64)
        zc = float((R @ ctr + t)[2])
        rec = {'K': K.tolist(), 'R': R.tolist(), 't': t.tolist(), 'cam_to_world': M.tolist(),
               'matrix_world_max_dev': float(np.abs(M - Mw).max()), 'resolution': [rx, ry],
               'sensor_fit': cd.sensor_fit, 'sensor_mm': [cd.sensor_width, cd.sensor_height], 'lens_mm': cd.lens,
               'focal_35mm_equiv_mm': round(f35, 3), 'film_mm': [sw, sh],
               'shift': [cd.shift_x, cd.shift_y], 'clip': [cd.clip_start, cd.clip_end], 'dof': bool(cd.dof.use_dof),
               'focus_distance_m': cd.dof.focus_distance, 'fstop': cd.dof.aperture_fstop,
               'distance_to_face_m': zc, 'mm_per_px_at_face': 1000.0 * zc / fx,
               'face_box_px': [float(L[:, 0].min()), float(L[:, 1].min()), float(L[:, 0].max()), float(L[:, 1].max())],
               'lens_type': None, 'mirrored': False, 'distortion': None,
               'projection_max_dev_px': worst, 'convention': 'OpenCV pinhole: u = fx X/Z + cx, v = fy Y/Z + cy; pixel '
               'centres at +0.5; X_cam = R X_world + t'}
        return rec, arrays

    def _mask(self, exr_path, arrays):
        import exr_io
        P = exr_io.blender_passes(exr_path)
        idx = P['Object Index'] if 'Object Index' in P else P['IndexOB']     # Blender 5.2 names the pass 'Object Index'
        m = np.clip(np.rint(idx), 0, 255).astype(np.uint8)
        h, w = m.shape
        uv = arrays['lmk478_uv']
        lips = _poly_mask(uv[MP_LIPS_OUTER], h, w) & ~_poly_mask(uv[MP_LIPS_INNER], h, w)
        m[lips & (m == MASK_CLASSES['skin'])] = MASK_CLASSES['lips']
        iu = arrays['iris_uv'].reshape(2, 9, 2)
        for e in range(2):
            ir = _poly_mask(iu[e, 1:], h, w)
            m[ir & (m == MASK_CLASSES['eyes'])] = MASK_CLASSES['iris']
        counts = {k: int((m == v).sum()) for k, v in MASK_CLASSES.items()}
        return m, {'pixels': counts, 'depth_m_min': float(np.nanmin(np.where(P['Depth'] > 0, P['Depth'], np.nan)))
                   if np.any(P['Depth'] > 0) else None}

    def close(self):
        global _FACE_GEOM
        _FACE_GEOM = None
        if self.env is not None:
            envrender.purge_env()
            self.env = None
