"""The skin chain's worker side: one fresh chain per skin build, in looks.STEPS' order (P6; BUILD_PLAN M1, C4 row 8,
C5.1/.3/.7/.8/.9/.17; R2 rulings O18 and P6 Q1-Q44, 15 Nov 2026). chargen scene_server/prim.

Runs inside the scene worker (Blender). bpy and the generator's modules are imported inside the functions, so plain
Python can import this file (its tests check the numbers without Blender).

Every skin build starts from 'clear' and rebuilds the whole chain (C5.1: skin_dark is applied once per fresh chain;
C5.3/.8: what a step wraps is always the same thing). The steps call the generator's own functions with the
generator's arguments, so the nodes are the generator's by construction:
  clear          the tint attributes (looks.TINT_ATTRS) leave the head mesh: a removed part leaves none (C5.9), and a
                 freshly loaded template (R-P1-7) gets exactly what the records say
  base           mh_skin.build_skin_material(set maps, {'roughness_mult': skin.roughness} (+ the rows' gains), name)
                 on the skin material, rebuilt in place (it reuses the material by name and clears its nodes,
                 mh_skin.py:182-187), with uv_map 'DiffuseUV' as mh_head.finish passes it (mh_head.py:297-299)
  tone_offset    P6's node: Mix RGBA MULTIPLY (factor 1, clamp) of the Base Color feed by tone_gain; every reader of
                 the feed reads it (as mh_body_match re-routes); no node at (0, 0)
  redness        P6's nodes: R x prod(1 + share x mask), mask by UV boxes and a smoothstep feather (skin.redness_mask's
                 arithmetic); no node without a non-zero share
  bust_match     mh_body_match.apply(head, maps, None)                (mhc_look.bust_match)
  skin_dark      mh_skin_dark.apply(head, albedo x tone gain, DEFAULTS) (mhc_look.skin_dark). The albedo is
                 mh_render.face_albedo(head mesh, set maps, landmarks), as mh_run.Stage measures it; stage.alb follows
  tints          per stored record, in slot order: mh_scalp.apply(head, *apply_call) when looks.applies; the scalp's
                 mh_run.scalp_mottle(head, mottle) right after its tint when that tint applied (mhc_tools.py:427)
  wire_animated  off in tier 1 (ruling 4): the scene's mask_source becomes 'none'
  purge          orphan images and node groups the old chain left (C5.17)
A step that raises leaves skin UNKNOWN (cache.materialize); the next build starts from 'clear' again.

Q11 (option (a), an exact derived-input cache). Skin depends on the face, but the chain
reads the face's geometry in one place only: face_albedo's pick (the corner UVs of the face polygons under the
landmarks). bust_match reads the base colour map alone (UV space), redness reads UV boxes, the tints read the records.
  - albedo(): the pick is computed first, with face_albedo's own statements (a source test pins them); the albedo is
    memoised on (base colour sha256, colour space, the pick's bytes), and a miss calls the generator's face_albedo.
  - px_memo(): while the chain runs, mh_body_match.load_px is memoised on (real path, size, srgb, the file's stat and
    the spec's base colour sha256) and returns read-only arrays; it is restored after (the generator's own callers,
    and P-2's generator side, never see it).
  - chain_key(): sha256 of everything the chain reads: the skin fields, the records' contents (not their part keys),
    the albedo, the registered M3 steps (none in M1; any registered step turns the skip off) and VERSION. The worker
    keeps a built material when the key, the material's digest and the tint attributes all equal the last build's.
"""
import hashlib
import json
import os
import struct
import time
from contextlib import contextmanager

from prim import looks as LK
from prim import skin as SK

VERSION = 'skin_build_v1'                # new in this diff (Q1 bumps per committed diff)
TONE_TAG = 'p6_tone_'
RED_TAG = 'p6_red_'


class SkinBuildError(RuntimeError):
    """A skin build that cannot go on (the scene worker turns it into a refusal)."""


# ------------------------------------------------------------------------------------------------- nodes
# 22 Nov 2026: the neck and bust are pulled towards the face where the map's own face / neck gap is over this
# CIEDE2000 (mh_body_match.neck_gain). CHARGEN_NECK_PULL=0 turns it off (the pictures of the 21 Nov draw).
NECK_PULL = None if os.environ.get('CHARGEN_NECK_PULL') == '0' else {'neck_cap_de': 3.0}


def _bsdf(nt):
    b = nt.nodes.get('skin_bsdf')
    if b is None:
        raise SkinBuildError('the skin material has no skin_bsdf node')
    return b


def _feed(nt):
    """The socket that feeds the BSDF's Base Color, and every input it feeds (what a wrapping step re-routes)."""
    b = _bsdf(nt)
    if not b.inputs['Base Color'].links:
        raise SkinBuildError('the skin material\'s Base Color has no feed')
    src = b.inputs['Base Color'].links[0].from_socket
    return src, [lk.to_socket for lk in src.links]


def _node(nt, kind, name, **props):
    n = nt.nodes.new(kind)
    n.name = n.label = name
    for a, v in props.items():
        setattr(n, a, v)
    return n


def _uv_node(nt):
    n = nt.nodes.get('uv') or next((x for x in nt.nodes if x.bl_idname == 'ShaderNodeUVMap'), None)
    if n is None:
        raise SkinBuildError('the skin material has no UV Map node')
    return n


def add_tone_offset(mat, lighter_share, warmer_share):
    """The tone offset node, or nothing at the identity. Returns the gain applied, or None."""
    g = SK.tone_gain(lighter_share, warmer_share)
    if bool((g == 1.0).all()):
        return None
    nt = mat.node_tree
    src, users = _feed(nt)
    m = _node(nt, 'ShaderNodeMix', TONE_TAG + 'mul', data_type='RGBA', blend_type='MULTIPLY', clamp_result=True,
              clamp_factor=True)
    m.inputs[0].default_value = 1.0
    nt.links.new(src, m.inputs[6])
    m.inputs[7].default_value = (float(g[0]), float(g[1]), float(g[2]), 1.0)
    for s in users:
        nt.links.new(m.outputs[2], s)
    return [float(x) for x in g]


def _math(nt, name, op, a, b, c=None, clamp=False):
    n = _node(nt, 'ShaderNodeMath', name, operation=op, use_clamp=clamp)
    for k, v in enumerate((a, b, c)):
        if v is None:
            continue
        if isinstance(v, (int, float)):
            n.inputs[k].default_value = float(v)
        else:
            nt.links.new(v, n.inputs[k])
    return n.outputs[0]


def add_redness(mat, shares, boxes_of, feather=SK.FEATHER_UV):
    """The redness nodes for the regions with a non-zero share, in REDNESS_REGIONS' order. Returns the regions."""
    active = [(r, float(shares[r])) for r in SK.REDNESS_REGIONS if float(shares.get(r, 0.0)) != 0.0]
    if not active:
        return []
    for r, _ in active:
        if r not in boxes_of:
            raise SkinBuildError(f'redness region {r!r} has no UV boxes in the region table')
    nt = mat.node_tree
    src, users = _feed(nt)
    sep = _node(nt, 'ShaderNodeSeparateXYZ', RED_TAG + 'uv')
    nt.links.new(_uv_node(nt).outputs['UV'], sep.inputs[0])
    u, v = sep.outputs['X'], sep.outputs['Y']
    gain = None
    for r, share in active:
        mask = None
        for k, (u0, u1, v0, v1) in enumerate(boxes_of[r]):
            t = f'{RED_TAG}{r}{k}_'
            # R3b: skin.redness_mask's soft blob: smoothstep(1 - r2), r2 the squared elliptical radius
            a, b = (float(u1) - float(u0)) / 2.0 + float(feather), (float(v1) - float(v0)) / 2.0 + float(feather)
            du = _math(nt, t + 'du', 'DIVIDE', _math(nt, t + 'u0', 'SUBTRACT', u, (float(u0) + float(u1)) / 2.0), a)
            dv = _math(nt, t + 'dv', 'DIVIDE', _math(nt, t + 'v0', 'SUBTRACT', v, (float(v0) + float(v1)) / 2.0), b)
            d = _math(nt, t + 'd', 'ADD', _math(nt, t + 'du2', 'MULTIPLY', du, du),
                      _math(nt, t + 'dv2', 'MULTIPLY', dv, dv))
            mr = _node(nt, 'ShaderNodeMapRange', t + 'feather', interpolation_type='SMOOTHSTEP', clamp=True)
            nt.links.new(d, mr.inputs['Value'])
            mr.inputs['From Min'].default_value = 1.0                  # 1 at the centre, 0 on the ellipse
            mr.inputs['From Max'].default_value = 0.0
            mr.inputs['To Min'].default_value, mr.inputs['To Max'].default_value = 0.0, 1.0
            m = mr.outputs['Result']
            mask = m if mask is None else _math(nt, t + 'max', 'MAXIMUM', mask, m)
        g = _math(nt, f'{RED_TAG}{r}_gain', 'MULTIPLY_ADD', mask, share, 1.0)
        gain = g if gain is None else _math(nt, f'{RED_TAG}{r}_prod', 'MULTIPLY', gain, g)
    sc = _node(nt, 'ShaderNodeSeparateColor', RED_TAG + 'rgb')
    nt.links.new(src, sc.inputs['Color'])
    red = _math(nt, RED_TAG + 'r', 'MULTIPLY', sc.outputs['Red'], gain, clamp=True)
    red = _math(nt, RED_TAG + 'rmax', 'MINIMUM', red,               # R3b: skin.RED_MAX (no red albedo at 1.0)
                _math(nt, RED_TAG + 'rkeep', 'MAXIMUM', sc.outputs['Red'], float(SK.RED_MAX)))
    cc = _node(nt, 'ShaderNodeCombineColor', RED_TAG + 'out')
    nt.links.new(red, cc.inputs['Red'])
    nt.links.new(sc.outputs['Green'], cc.inputs['Green'])
    nt.links.new(sc.outputs['Blue'], cc.inputs['Blue'])
    for s in users:
        nt.links.new(cc.outputs['Color'], s)
    return [r for r, _ in active]


def clear_tint_attrs(head_obj):
    """Remove every tint attribute from the head mesh. Returns the names removed."""
    me = head_obj.data
    out = []
    for a in LK.TINT_ATTRS:
        at = me.attributes.get(a)
        if at is not None:
            me.attributes.remove(at)
            out.append(a)
    if out:
        me.update()
    return out


def purge_orphans():
    """Remove images, node groups and materials with no users (C5.17). Returns the counts removed."""
    import bpy
    n = {'images': 0, 'node_groups': 0, 'materials': 0}
    for _ in range(4):                                   # a group can hold the last user of an image
        hit = 0
        for kind in n:
            coll = getattr(bpy.data, kind)
            for d in [d for d in coll if d.users == 0 and not d.use_fake_user]:
                coll.remove(d)
                n[kind] += 1
                hit += 1
        if not hit:
            break
    return n


# ------------------------------------------------------------------------------------------------- the chain
def build(scene, spec, records, lib, boxes_of=None, cid='stub', alb=None):
    """One fresh skin chain on scene.head for `spec` (SPEC_FIELDS['skin'] checked by the worker) and the verified,
    current TintRecords `records` (slot order). lib: skinlib.Library; boxes_of: skinlib.redness_table()'s boxes when
    the spec has redness; alb: albedo()'s value for this head and set when the caller computed it already.
    Returns the build record (numbers and names only)."""
    import bpy
    import mh_body_match
    import mh_run
    import mh_scalp
    import mh_skin
    import mh_skin_dark
    head = scene.head
    ho = head.head
    uv_names = [u.name for u in ho.data.uv_layers]
    if not uv_names:
        raise SkinBuildError('the template head has no UV map: it cannot carry a skin (use the mh or stub template)')
    rec = {'version': VERSION, 'steps': [], 'seconds': {}}
    t0 = [time.perf_counter()]

    def done(*steps):                    # per-step wall time (Q11: measure before any derived-input cache)
        now = time.perf_counter()
        rec['seconds'][steps[0]] = round(now - t0[0], 4)
        rec['steps'].extend(steps)
        t0[0] = now
    # clear
    rec['cleared_attrs'] = clear_tint_attrs(ho)
    done('clear')
    # base
    s = lib.get(spec['index'], spec['tone'])
    if s.spec_fields() != {'set': spec['set'], 'roughness_base': spec['roughness_base']}:
        raise SkinBuildError('the skin library changed between the spec and the build (set sha256s or roughness)')
    maps = s.mh_skin_maps()
    params = SK.material_params(spec, s.roughness)
    if 'DiffuseUV' in uv_names:
        params.setdefault('uv_map', 'DiffuseUV')
    name = head.skin_material.name if head.skin_material is not None else f'MH_Skin_{cid}'
    mat, info = mh_skin.build_skin_material(maps, params, name=name)
    if head.skin_material is None:
        ho.data.materials.clear()
        ho.data.materials.append(mat)
    head.skin_material = mat
    if getattr(head, 'on_skin_material', None) is not None:
        head.on_skin_material(mat)
    head.info['skin'] = info
    done('base')
    # tone_offset, redness
    t = spec['tone_offset']
    rec['tone_gain'] = add_tone_offset(mat, t['lighter_share'], t['warmer_share'])
    done('tone_offset')
    rec['redness'] = add_redness(mat, spec['redness'], boxes_of or {})
    done('redness')
    # bust_match
    with px_memo(mh_body_match, spec['set']['basecolor']):
        rec['bust_match'] = {k: v for k, v in (mh_body_match.apply(head, maps, NECK_PULL) or {}).items()
                             if k in ('ok', 'why', 'gain_clamped', 'neck_pull')}
    done('bust_match')
    # skin_dark on the face albedo x the tone gain; the stage keeps the albedo, as mh_run.Stage does
    if alb is None:
        alb = albedo(scene, spec, maps)
    if alb is None:
        raise SkinBuildError('no face albedo sample (no face polygons under the landmarks, or no UVs)')
    if scene.stage is not None:
        scene.stage.alb = alb
    alb_dark = [float(x) for x in SK.skin_dark_albedo(alb, spec)]
    sd = mh_skin_dark.apply(head, alb_dark, dict(mh_skin_dark.DEFAULTS))
    rec['skin_dark'] = {'ok': bool(sd.get('ok'))}
    done('skin_dark')
    # tints (O18), tint then mottle (C5.7)
    rec['tints'] = []
    for r in records:
        if not LK.applies(r):
            rec['tints'].append([r.slot, "skipped (the generator's rule)"])
            continue
        args, kw = LK.apply_call(r)
        out = mh_scalp.apply(head, *args, **kw)
        ok = bool(out.get('ok'))
        rec['tints'].append([r.slot, 'applied' if ok else f'not applied: {str(out.get("why"))[:80]}'])
        if not ok:
            raise SkinBuildError(f'the {r.slot} tint could not be applied')
        if r.slot == 'scalp':
            mo = mh_run.scalp_mottle(head, r.mottle)
            if not (mo or {}).get('ok', True):
                raise SkinBuildError('the scalp mottle could not be applied')
    done('scalp_tint', 'scalp_mottle', 'brow_tint', 'beard_tint')
    # makeup, garment: M3's (registered steps run here when they exist)
    for slot in LK.M3_SLOTS:
        fn = LK.registered(slot)
        if fn is not None:
            fn(scene, spec)
    done(*LK.M3_SLOTS)
    # wire_animated: off in tier 1
    scene.mask_source = 'none'
    done('wire_animated')
    rec['purged'] = purge_orphans()
    bpy.context.view_layer.update()
    done('purge')
    return rec


# ------------------------------------------------------------------------------------------------- Q11
_PX = {}                 # px_memo: key -> read-only array (at most PX_KEEP entries)
_ALB = {}                # albedo memo: key -> albedo list (at most ALB_KEEP entries)
PX_KEEP, ALB_KEEP = 2, 64
STATS = {'px_hit': 0, 'px_miss': 0, 'alb_hit': 0, 'alb_miss': 0}


def _put(memo, key, value, keep):
    while len(memo) >= keep:
        memo.pop(next(iter(memo)))                  # first in, first out
    memo[key] = value


def px_key(path, size, srgb, sha):
    """The px memo's key: the real path, the size, srgb, the spec's content sha256 and the file's stat (a file
    changed in place after the spec was made misses)."""
    st = os.stat(path)
    return (os.path.realpath(path), int(size), bool(srgb), sha, st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)


@contextmanager
def px_memo(mod, sha):
    """While the block runs, mod.load_px (mh_body_match's) is memoised for files whose content is `sha`; restored
    after. The memo returns a read-only copy, so a caller that wrote into it would raise."""
    import numpy as np
    orig = mod.load_px

    def load_px(path, size=1024, srgb=True):
        k = px_key(path, size, srgb, sha)
        px = _PX.get(k)
        if px is None:
            STATS['px_miss'] += 1
            a = np.ascontiguousarray(orig(path, size, srgb))
            px = np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)
            _put(_PX, k, px, PX_KEEP)
        else:
            STATS['px_hit'] += 1
        return px
    mod.load_px = load_px
    try:
        yield
    finally:
        mod.load_px = orig


def albedo_pick(head, L):
    """face_albedo's pick (mh_render.face_albedo, the statements from `me = head.data` to `if not uvs: return None`,
    verbatim; m1_skin_worker_test pins them): the corner UVs of the face polygons under the landmarks, or None."""
    import numpy as np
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
    return uvs


def albedo_key(base_sha, colorspace, uvs):
    import numpy as np
    a = np.asarray(uvs, dtype='<f8')
    h = hashlib.sha256(b'p6_albedo_v1\0' + base_sha.encode() + b'\0' + str(colorspace).encode() + b'\0')
    h.update(struct.pack('<QQ', *a.shape) + a.tobytes())
    return h.hexdigest()


def albedo(scene, spec, maps):
    """The skin_dark step's face albedo for the scene's head and the spec's set: memoised on the pick; a miss
    calls the generator's mh_render.face_albedo(head mesh, maps, landmarks), as mh_run.Stage does."""
    import numpy as np
    import mh_render
    head = scene.head
    L = {k: (None if v is None else np.array(v)) for k, v in head.landmarks.items()}
    m = maps.get('basecolor') or {}
    uvs = albedo_pick(head.head, L)
    if uvs is None or not m.get('path') or not os.path.exists(m['path']):
        return mh_render.face_albedo(head.head, maps, L)            # the generator's own None (or its value)
    k = albedo_key(spec['set']['basecolor'], m.get('colorspace', 'sRGB'), uvs)
    if k in _ALB:
        STATS['alb_hit'] += 1
        return list(_ALB[k])
    STATS['alb_miss'] += 1
    alb = mh_render.face_albedo(head.head, maps, L)
    if alb is not None:
        _put(_ALB, k, tuple(alb), ALB_KEEP)
    return alb


def record_content(r):
    """sha256 of a TintRecord's contents without its part and part key: what the chain reads from it."""
    h = hashlib.sha256(b'p6_tint_content_v1\0')
    b = r.slot.encode('utf-8')
    h.update(struct.pack('<I', len(b)) + b)
    for a in (r.w, r.part_share, r.spec_w):
        h.update(b'none' if a is None else b'arr' + struct.pack('<Q', a.shape[0]) + a.astype('<f4').tobytes())
    meta = {'rgb': list(r.rgb), 'params': r.params, 'part_rgb': None if r.part_rgb is None else list(r.part_rgb),
            'mottle': r.mottle}
    h.update(json.dumps(meta, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8'))
    return h.hexdigest()


CHAIN_FIELDS = ('index', 'tone', 'tone_offset', 'oiliness', 'detail', 'redness', 'set', 'roughness_base', 'regions')


def chain_key(spec, records, alb, uv_map='DiffuseUV'):
    """Everything the chain reads besides the head's geometry (which reaches it only through `alb`): the skin
    fields, the records' contents in order, the albedo, the UV map, VERSION. None when an M3 step is registered
    (its inputs are not known here, so the worker's skip is off)."""
    if any(LK.registered(sl) is not None for sl in LK.M3_SLOTS):
        return None
    doc = {'v': VERSION, 'spec': {k: spec[k] for k in CHAIN_FIELDS}, 'tints': [record_content(r) for r in records],
           'alb': None if alb is None else [float(x) for x in alb], 'uv_map': uv_map}
    return hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode('utf-8')).hexdigest()


def tint_attr_digests(head_obj):
    """{attr: sha256 of its '<f4' values, or None when absent} on the head mesh (Q30: skin's digest carries it)."""
    import hashlib
    import numpy as np
    me = head_obj.data
    out = {}
    for a in LK.TINT_ATTRS:
        at = me.attributes.get(a)
        if at is None:
            out[a] = None
            continue
        v = np.empty(len(at.data), np.float32)
        at.data.foreach_get('value', v)
        out[a] = hashlib.sha256(f'{at.domain}:{at.data_type}:'.encode() + v.astype('<f4').tobytes()).hexdigest()
    return out


def module_dirs_ok():
    """The generator folders the chain imports from, present beside scene_server (a box bundle check)."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    need = ('mh_look', 'mh_hair', 'mh_hair2', os.path.join('mh_trial', 'blender'))
    return [d for d in need if not os.path.isdir(os.path.join(root, d))]
