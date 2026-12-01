"""Epic's animated skin maps for frames with an expression pose. chargen scene_server/prim; runs in Blender.

A posed MetaHuman face changes its skin as well as its shape: three wrinkle normal maps (WM1-3) and three colour maps
(CM1-3: the blood that leaves or fills compressed skin) change the main maps, each inside the regions its masks give,
by the weights the rig puts out for the pose. The skin library's animated maps are DIFFERENCE maps around code 128
(not second skins: the first try, blended them as skins and turned the masked skin grey):
    normal code (R, G) = MAIN + NORMAL_GAIN x sum_i (WMi - 128/255) x w_i
    colour code (sRGB) = MAIN + COLOUR_GAIN x sum_i (CMi - 128/255) x w_i
    w_i(uv) = min(1, sum over the masks of set i of (the rig's weight for the mask x the mask's picture))
The gains are the fit of 10 Nov on the one character exported both ways (<mh_lib>/skins/sk_i003_t1/
animated_map_fit.txt: Epic's own full animated maps minus its main maps against these difference maps): 2.0 for the
normal's R and G (r 0.92-0.94), 0.5 for the colour in sRGB codes (r 0.78-0.89; in linear light the slope differs per
channel, so the colour is added in code space: gamma 1/2.2, add, gamma 2.2).
The skin chain builds the neutral skin (tier 1 has no animated maps). For posed frames only, expr_pose.apply puts a
copy of the built skin material on the head with this blend between the two main maps and their readers, and the
skin's own material back afterwards, so a neutral frame is the bytes it was.

  weights  exprlib's basis holds the rig's mask weights of every table row (meta.json 'masks', from RigLogic at the
           basis build); Basis.masks(pose) mixes them as it mixes the movement, and the authority sends them with the
           pose ({'wm1.head_wm1_blink_L_msk': 0.5, ...})
  masks    the template export's ten packed mask files (<template>/dcc/<id>/Masks/head_wm*_msk_*.tga, 256 px, one
           mask per channel). MASKS names each channel: the names of a set in alphabetical order, four to a file,
           left before right. Checked on 22 Nov against every channel's place on the head mesh (37 of 37: lids, inner
           and outer forehead, chin, jaw and neck, lips, nose, cheeks; the '_L' channels on the side the rig's '_L'
           controls move)
  maps     the skin set's own: <index>/Face_Normal_Animated_WM1-3.png beside its Face_Normal.png and
           <tone>/Face_Basecolor_Animated_CM1-3.png beside its Face_Basecolor.png, each checked against the sha256 in
           the manifest beside it (index.json, manifest.json). A set whose weights are all zero loads no map
The weights picture (w_1, w_2, w_3 in R, G, B) is written per posed frame into one small float image.

A head whose skin material has no main maps (the topo and stub templates) keeps its material. A missing or changed
animated map, or a missing mask file, refuses the render (WrinkleError): a set never mixes frames with and without.
"""
import json
import os

VERSION = 'skin_anim_v1'
HEAD = 'head_lod0_mesh'
SETS = ('wm1', 'wm2', 'wm3')
_WM1 = ('blink_L', 'blink_R', 'browsRaiseInner_L', 'browsRaiseInner_R', 'browsRaiseOuter_L', 'browsRaiseOuter_R',
        'chinRaise_L', 'chinRaise_R', 'jawOpen', 'purse_DL', 'purse_DR', 'purse_UL', 'purse_UR', 'squintInner_L',
        'squintInner_R')
_WM2 = ('browsDown_L', 'browsDown_R', 'browsLateral_L', 'browsLateral_R', 'mouthStretch_L', 'mouthStretch_R',
        'neckStretch_L', 'neckStretch_R', 'noseWrinkler_L', 'noseWrinkler_R')
_WM3 = ('cheekRaiseInner_L', 'cheekRaiseInner_R', 'cheekRaiseOuter_L', 'cheekRaiseOuter_R', 'cheekRaiseUpper_L',
        'cheekRaiseUpper_R', 'smile_L', 'smile_R')
_WM13 = ('lips_DL', 'lips_DR', 'lips_UL', 'lips_UR')        # the lips' masks serve set 1 and set 3


def _packed(stem, names):
    return {f'head_{stem}_{n}_msk': (f'head_{stem}_msk_{i // 4 + 1:02d}.tga', i % 4) for i, n in enumerate(names)}


MASKS = dict(_packed('wm1', _WM1), **_packed('wm2', _WM2), **_packed('wm3', _WM3), **_packed('wm13', _WM13))
FILES = tuple(sorted({f for f, _c in MASKS.values()}))
# weight name -> (set index, mask name): 'wm1.head_wm1_blink_L_msk', and the lips under 'wm1.' and 'wm3.'
WEIGHTS = {f'{s}.{m}': (SETS.index(s), m) for m in MASKS for s in SETS
           if m.startswith(f'head_{s}_') or (m.startswith('head_wm13_') and s in ('wm1', 'wm3'))}
NORMAL = ('Face_Normal.png', 'Face_Normal_Animated_WM{i}.png', 'index.json', 'Normal_Animated_WM{i}', 'Non-Color')
COLOUR = ('Face_Basecolor.png', 'Face_Basecolor_Animated_CM{i}.png', 'manifest.json', 'Basecolor_Animated_CM{i}',
          'Non-Color')
ZERO = 128.0 / 255.0                       # a difference map's code for no change
NORMAL_GAIN, COLOUR_GAIN, GAMMA = 2.0, 0.5, 2.2
WEIGHT_IMAGE = '__expr_skin_weights'
MIN_WEIGHT = 0.004                         # a rig weight under this is no wrinkle


class WrinkleError(ValueError):
    """Posed skin that cannot be built as asked (the scene worker turns it into a refusal)."""


def check_weights(wm):
    """{weight name: 0..1} as the authority sends it -> the same, floats; refuses any other name or value."""
    if not isinstance(wm, dict):
        raise WrinkleError('the skin weights are not a table')
    out = {}
    for k, v in wm.items():
        if k not in WEIGHTS or isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 <= v <= 1.0:
            raise WrinkleError(f'skin weight {str(k)[:60]!r}: not a mask of the rig, or not 0..1')
        if v >= MIN_WEIGHT:
            out[k] = float(v)
    return out


def _mask_arrays(folder, memo):
    """{file: float32 [256, 256, 4]} of the packed masks, read once per worker (Blender's row order: v up)."""
    import bpy
    import numpy as np
    if memo.get('folder') != folder:
        got = {}
        for f in FILES:
            p = os.path.join(folder, f)
            if not os.path.isfile(p):
                raise WrinkleError(f'no mask file {f} in the template\'s Masks folder')
            im = bpy.data.images.load(p, check_existing=False)
            try:
                im.colorspace_settings.name = 'Non-Color'
                im.alpha_mode = 'CHANNEL_PACKED'
                w, h, c = im.size[0], im.size[1], im.channels
                px = np.empty(w * h * c, np.float32)
                im.pixels.foreach_get(px)
                a = px.reshape(h, w, c)
                full = np.zeros((h, w, 4), np.float32)             # a three-channel file has no fourth mask
                full[..., :min(c, 4)] = a[..., :4]
                if c < 4 or f in _RGB_FILES:
                    full[..., 3] = 0.0
                got[f] = full
            finally:
                bpy.data.images.remove(im)
        if len({a.shape for a in got.values()}) != 1:
            raise WrinkleError('the mask files are not one size')
        memo.clear()
        memo.update(folder=folder, arrays=got)
    return memo['arrays']


# files whose last channel names no mask (15 masks in set 1's four files, 10 in set 2's three): Blender reads a
# three-channel TGA with a fourth channel of 1
_RGB_FILES = frozenset(f for f in FILES if 3 not in {c for g, c in MASKS.values() if g == f})


def weight_picture(arrays, wm):
    """float32 [h, w, 4]: w_1, w_2, w_3 (and 1) per texel from the checked weights; and the sets that are not zero."""
    import numpy as np
    shape = next(iter(arrays.values())).shape
    out = np.zeros(shape, np.float32)
    out[..., 3] = 1.0
    for k in sorted(wm):
        i, m = WEIGHTS[k]
        f, c = MASKS[m]
        out[..., i] += np.float32(wm[k]) * arrays[f][..., c]
    np.clip(out[..., :3], 0.0, 1.0, out=out[..., :3])
    return out, [SETS[i] for i in range(3) if float(out[..., i].max()) >= MIN_WEIGHT]


def _animated(main_path, rule, i, sha_of):
    """The path of animated map i beside a main map, checked against the manifest beside it; None when the main map
    is not a skin-library file (its name is not the library's)."""
    main, pat, mfst, key, _cs = rule
    d = os.path.dirname(main_path)
    if os.path.basename(main_path) != main:
        return None
    p = os.path.join(d, pat.format(i=i))
    mp = os.path.join(d if rule is COLOUR else os.path.dirname(d), mfst)
    try:
        with open(mp) as f:
            want = json.load(f)['maps'][key.format(i=i)]['sha256']
    except (OSError, KeyError, TypeError, ValueError):
        raise WrinkleError(f'the skin set\'s manifest does not list {pat.format(i=i)}') from None
    if not os.path.isfile(p) or sha_of(p) != want:
        raise WrinkleError(f'{pat.format(i=i)} of this skin set is missing or is not the manifest\'s file')
    return p


def swap(scene, wm, masks_folder, sha_of):
    """Put the posed skin on the head: a copy of the built skin material with the animated maps blended in.
    wm: check_weights' table; masks_folder: the template's Masks folder; sha_of: the worker's file hash.
    Returns the record {'version', 'sets', 'weights', 'colour', 'normal'} or {'version', 'none': why}."""
    import bpy
    restore(scene)
    head = scene.head
    own = getattr(head, 'skin_material', None)
    ob = head.meshes.get(HEAD)
    if not wm:
        return {'version': VERSION, 'none': 'no weight'}
    if own is None or ob is None or own.node_tree is None:
        return {'version': VERSION, 'none': 'no skin material'}
    nodes = own.node_tree.nodes
    tb, tn, uvn = nodes.get('tex_basecolor'), nodes.get('tex_normal'), nodes.get('uv')
    if tb is None or uvn is None or tb.image is None:
        return {'version': VERSION, 'none': 'the skin has no main maps'}
    slot = next((k for k, m in enumerate(ob.data.materials) if m is own), None)
    if slot is None:
        return {'version': VERSION, 'none': 'the head does not carry the skin material'}
    memo = getattr(scene, 'skin_anim_memo', None)
    if memo is None:
        memo = scene.skin_anim_memo = {}
    pic, sets = weight_picture(_mask_arrays(masks_folder, memo), wm)
    if not sets:
        return {'version': VERSION, 'none': 'no weight'}
    paths = {}
    for kind, tex, rule in (('colour', tb, COLOUR), ('normal', tn, NORMAL)):
        if tex is None or tex.image is None:
            continue
        main = bpy.path.abspath(tex.image.filepath)
        got = {s: _animated(main, rule, SETS.index(s) + 1, sha_of) for s in sets}
        if any(v is None for v in got.values()):
            return {'version': VERSION, 'none': 'the skin\'s main maps are not a library set\'s'}
        paths[kind] = got
    h, w = pic.shape[:2]
    img = bpy.data.images.get(WEIGHT_IMAGE)
    if img is None or tuple(img.size) != (w, h):
        if img is not None:
            bpy.data.images.remove(img)
        img = bpy.data.images.new(WEIGHT_IMAGE, w, h, alpha=True, float_buffer=True, is_data=True)
        img.use_fake_user = True
    img.pixels.foreach_set(pic.ravel())
    img.update()
    mat = own.copy()
    mat.name = '__expr_skin'
    nt = mat.node_tree
    N, L = nt.nodes.new, nt.links.new
    uv = nt.nodes['uv'].outputs['UV']
    wt = N('ShaderNodeTexImage')
    wt.name = wt.label = 'expr_skin_weights'
    wt.image, wt.interpolation, wt.extension = img, 'Linear', 'EXTEND'
    L(uv, wt.inputs['Vector'])
    sep = N('ShaderNodeSeparateColor')
    L(wt.outputs['Color'], sep.inputs['Color'])
    rec = {'version': VERSION, 'sets': sets, 'weights': len(wm)}
    for kind, name, rule in (('colour', 'tex_basecolor', COLOUR), ('normal', 'tex_normal', NORMAL)):
        if kind not in paths:
            continue
        t0 = nt.nodes[name]
        users = [lk.to_socket for lk in t0.outputs['Color'].links]
        acc = None
        for s in sets:
            t = N('ShaderNodeTexImage')
            t.name = t.label = f'expr_{kind}_{s}'
            t.image = bpy.data.images.load(paths[kind][s], check_existing=True)
            t.image.colorspace_settings.name = rule[4]
            t.image.alpha_mode = 'CHANNEL_PACKED'
            t.interpolation, t.extension = t0.interpolation, t0.extension
            L(uv, t.inputs['Vector'])
            diff, scale = N('ShaderNodeVectorMath'), N('ShaderNodeVectorMath')
            diff.operation, scale.operation = 'SUBTRACT', 'SCALE'
            L(t.outputs['Color'], diff.inputs[0])
            diff.inputs[1].default_value = (ZERO, ZERO, ZERO)
            L(diff.outputs['Vector'], scale.inputs[0])
            L(sep.outputs[SETS.index(s)], scale.inputs['Scale'])
            if acc is None:
                acc = scale.outputs['Vector']
            else:
                add = N('ShaderNodeVectorMath')
                add.operation = 'ADD'
                L(acc, add.inputs[0])
                L(scale.outputs['Vector'], add.inputs[1])
                acc = add.outputs['Vector']
        gain, add = N('ShaderNodeVectorMath'), N('ShaderNodeVectorMath')
        gain.operation, add.operation = 'MULTIPLY', 'ADD'
        L(acc, gain.inputs[0])
        if kind == 'colour':                                   # in sRGB code space; a colour never under zero
            gain.inputs[1].default_value = (COLOUR_GAIN,) * 3
            enc, lo, dec = N('ShaderNodeGamma'), N('ShaderNodeVectorMath'), N('ShaderNodeGamma')
            enc.inputs['Gamma'].default_value, dec.inputs['Gamma'].default_value = 1.0 / GAMMA, GAMMA
            lo.operation = 'MAXIMUM'
            lo.inputs[1].default_value = (0.0, 0.0, 0.0)
            L(t0.outputs['Color'], enc.inputs['Color'])
            L(enc.outputs['Color'], add.inputs[0])
            L(gain.outputs['Vector'], add.inputs[1])
            L(add.outputs['Vector'], lo.inputs[0])
            L(lo.outputs['Vector'], dec.inputs['Color'])
            acc = dec.outputs['Color']
        else:                                                  # the normal's R and G; its B stays the main map's
            gain.inputs[1].default_value = (NORMAL_GAIN, NORMAL_GAIN, 0.0)
            L(t0.outputs['Color'], add.inputs[0])
            L(gain.outputs['Vector'], add.inputs[1])
            acc = add.outputs['Vector']
        for u in users:
            L(acc, u)
        rec[kind] = len(users)
    ob.data.materials[slot] = mat
    scene.skin_anim_held = (slot, own, mat)
    return rec


def restore(scene):
    """The skin's own material back on the head; the posed copy leaves the file."""
    import bpy
    held = getattr(scene, 'skin_anim_held', None)
    scene.skin_anim_held = None
    if not held:
        return
    slot, own, mat = held
    ob = scene.head.meshes.get(HEAD)
    try:
        if ob is not None and len(ob.data.materials) > slot:
            ob.data.materials[slot] = own
    finally:
        try:
            bpy.data.materials.remove(mat)
        except (ReferenceError, RuntimeError):
            pass
