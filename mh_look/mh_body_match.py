"""The bust of a MetaHuman head follows the head: colour match across the neck / bust seam. chargen mh_look.

WHAT THE CHEST IN OUR RENDERS IS (probed on mh01, mh_look_probe.py): not a body mesh. ph_addon imports the
head DNA only (include_body=False), and head_lod0_mesh itself reaches below the chin to the shoulders: neck,
shoulders and a bust stump, textured by the lowest rows of Head_Basecolor / Head_SRMF / Head_Normal. Epic's export
bakes the BODY skin (and the grey top) into those rows: below a seam row near the bottom of the layout (found as the
step of the roughness channel and of the normal map's fine detail, the same rows on every head because SRMF and the
normal depend on the face texture index only) the base colour has the hue of Body_Basecolor (redder than the neck),
the roughness drops and the normal map loses its wrinkles. In Unreal that part of the head mesh sits under the body
mesh, so the step is never seen there; no tint parameter was found in the DCC export (ExportManifest.json lists files
only, the material export holds body textures and flat placeholders).

RULE (no Epic rule found, so the body follows the head): inside the bust mask (texels below the seam row, feathered,
skin-coloured texels only so the grey top stays grey) the base colour is multiplied per channel by

    gain = (median of the neck band just above the seam / median of the bust band just below it)        face_pull = 0
    gain = (neck band ^ (1 - face_pull) x face reference ^ face_pull) / bust band                       face_pull > 0

computed robustly (medians of linear RGB over the front columns), and the roughness by the same kind of ratio. The
face reference is the median of cheeks and forehead. measure() gives the step before and after as CIEDE2000.

ALONG THE SEAM (columns_n >= 2, added after the Unreal side confirmed that a gain and bias on Epic's body source does
not re-make the baked bust, so "the body follows the head at the seam" is the production rule): the one gain is right
at the centre columns only. With columns_n = N the seam between columns_span is cut into N columns, each column's own
neck / bust ratio is taken relative to the centre ratio, columns without skin are filled from their neighbour, the
values are smoothed (1-2-1), limited to column_limit and written into a colour ramp over u; the column part fades back
to the one gain column_fade_v below the seam, so no stripes run down the chest. measure_width() gives the step in 24
fine columns before, with the one gain and with the column gains.
"""
import math
import os

# The places on the layout (the seam row, the column ranges, the jaw rows, the face boxes) are measured or drawn on
# Epic's maps, so they are not in this repository: a value 'anchor:<name>' is the anchor file's BUST_UV.<name>
# (mh_hair/build_mh_anchors.py --drawn), filled in by defaults(); DEFAULTS and FACE_BOXES are read on first use and
# refuse without the file. The UV widths and distances here (feather, band, band_gap, column_fade_v) are free choices.
BASE_DEFAULTS = {
    'seam_v': 'anchor:seam_v',    # UV row of the neck / bust seam across the front
    'feather': 0.030,             # half-width of the blend across the seam, in UV
    'band': 0.040,                # height of the two bands the match is computed from
    'band_gap': 0.022,            # distance of each band from the seam row
    'columns': 'anchor:columns',  # front columns (u range) used for the bands
    'strength': 1.0,              # 0 = off, 1 = full match
    'face_pull': 0.0,             # 0 = match the neck base, 1 = match the face reference (cheeks + forehead)
    'match_roughness': True,      # also bring the bust's roughness up to the neck's
    'skin_chroma': (0.10, 0.25),  # (R - B) / R below / above which a texel counts as cloth / skin
    'gain_limits': (0.4, 2.5),    # per-channel clamp of the gain
    'columns_n': 8,               # 1 = one gain for the whole bust (the 20-head before/after sheets); 2-16 = also a gain per column along the seam
    'columns_span': 'anchor:columns_span',   # u range of the seam the column gains cover (the front of the neck)
    'column_limit': (0.80, 1.25), # a column's gain relative to the one gain stays inside this range (per channel)
    'column_smooth': 1,           # passes of a 1-2-1 smoothing across the columns
    'column_fade_v': 0.06,        # the column part fades back to the one gain this far (UV) below the seam; 0 = never
    # Epic's per-tone maps can colour the face more than the neck, and the bust follows the neck. With a cap, the neck
    # and the bust (everything under the jaw) take the gain (face / neck) ^ (1 - cap / dE): the gap is brought down to
    # about the cap, sets under it are untouched. None = off (every caller but the scene server).
    'neck_cap_de': None,
    'jaw_v': 'anchor:jaw_v',      # the pull is full below the first row and nothing above the second (the chin's edge)
}


def _topology():
    try:
        import mh_topology
    except ImportError:                                  # mh_hair is not on sys.path: it sits beside this folder
        import sys
        sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'mh_hair'))
        import mh_topology
    return mh_topology


def _bust_uv():
    """The anchor file's BUST_UV set: rows as floats, ranges as tuples, the face boxes as a tuple of 4-tuples."""
    def one(v):
        return tuple(one(x) for x in v) if isinstance(v, list) else float(v)
    return {k: one(v) for k, v in _topology().anchor_set('BUST_UV').items()}


def defaults():
    """BASE_DEFAULTS with every 'anchor:<name>' replaced by the anchor file's BUST_UV value (refuses without it)."""
    b = _bust_uv()
    return {k: b[v[7:]] if isinstance(v, str) and v.startswith('anchor:') else v for k, v in BASE_DEFAULTS.items()}


def face_boxes():
    """FACE_BOXES: the face reference boxes (u0, u1, v0, v1): the two cheeks and the forehead (BUST_UV.face_boxes)."""
    return _bust_uv()['face_boxes']


def __getattr__(name):
    if name == 'DEFAULTS':
        return defaults()
    if name == 'FACE_BOXES':
        return face_boxes()
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


# ------------------------------------------------------------------------------------------------ colour maths
def lin_to_lab(rgb):
    """Linear sRGB (D65) -> CIE L*a*b*. rgb: (..., 3) array."""
    import numpy as np
    rgb = np.asarray(rgb, np.float64)
    M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
    xyz = rgb @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 216 / 24389, np.cbrt(np.maximum(xyz, 1e-12)), (24389 / 27 * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def ciede2000(lab1, lab2):
    """CIEDE2000 colour difference (Sharma, Wu and Dalal 2005), scalars or arrays."""
    import numpy as np
    L1, a1, b1 = [np.asarray(x, np.float64) for x in np.moveaxis(np.asarray(lab1, np.float64), -1, 0)]
    L2, a2, b2 = [np.asarray(x, np.float64) for x in np.moveaxis(np.asarray(lab2, np.float64), -1, 0)]
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    Cm = 0.5 * (C1 + C2)
    G = 0.5 * (1 - np.sqrt(Cm ** 7 / (Cm ** 7 + 25.0 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1 = np.degrees(np.arctan2(b1, a1p)) % 360
    h2 = np.degrees(np.arctan2(b2, a2p)) % 360
    dL, dC = L2 - L1, C2p - C1p
    dh = h2 - h1
    dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh))
    dh = np.where(C1p * C2p == 0, 0.0, dh)
    dH = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh) / 2)
    Lm, Cpm = 0.5 * (L1 + L2), 0.5 * (C1p + C2p)
    hs = h1 + h2
    hm = np.where(np.abs(h1 - h2) > 180, np.where(hs < 360, (hs + 360) / 2, (hs - 360) / 2), hs / 2)
    hm = np.where(C1p * C2p == 0, hs, hm)
    T = (1 - 0.17 * np.cos(np.radians(hm - 30)) + 0.24 * np.cos(np.radians(2 * hm)) + 0.32 * np.cos(np.radians(3 * hm + 6))
         - 0.20 * np.cos(np.radians(4 * hm - 63)))
    dth = 30 * np.exp(-((hm - 275) / 25) ** 2)
    Rc = 2 * np.sqrt(Cpm ** 7 / (Cpm ** 7 + 25.0 ** 7))
    Sl = 1 + 0.015 * (Lm - 50) ** 2 / np.sqrt(20 + (Lm - 50) ** 2)
    Sc, Sh = 1 + 0.045 * Cpm, 1 + 0.015 * Cpm * T
    Rt = -np.sin(np.radians(2 * dth)) * Rc
    return np.sqrt((dL / Sl) ** 2 + (dC / Sc) ** 2 + (dH / Sh) ** 2 + Rt * (dC / Sc) * (dH / Sh))


def lab_summary(rgb_lin):
    """L*, C*, hue (degrees) and C*/L* of one linear RGB colour."""
    import numpy as np
    L, a, b = lin_to_lab(np.asarray(rgb_lin, np.float64))
    C = float(math.hypot(a, b))
    return {'L': round(float(L), 2), 'C': round(C, 2), 'hue_deg': round(float(math.degrees(math.atan2(b, a)) % 360), 1),
            'C_over_L': round(C / max(float(L), 1e-6), 3)}


# ------------------------------------------------------------------------------------------------ measuring maps
def _skin_weight(px, lims):
    import numpy as np
    ch = (px[..., 0] - px[..., 2]) / np.maximum(px[..., 0], 1e-4)
    return np.clip((ch - lims[0]) / max(lims[1] - lims[0], 1e-6), 0, 1)


def _box(px, u0, u1, v0, v1):
    h, w = px.shape[:2]
    return px[int(v0 * h):max(int(v1 * h), int(v0 * h) + 1), int(u0 * w):max(int(u1 * w), int(u0 * w) + 1)]


def _median_skin(block, lims):
    import numpy as np
    b = block.reshape(-1, 3)
    w = _skin_weight(b, lims) > 0.5
    return np.median(b[w] if w.sum() > 20 else b, 0)


def bands(px, P):
    """Median linear RGB of the neck band, the bust band and the face reference. px: H x W x 3 linear, row 0 = v 0."""
    import numpy as np
    u0, u1 = P['columns']
    s, g, bd = float(P['seam_v']), float(P['band_gap']), float(P['band'])
    neck = _median_skin(_box(px, u0, u1, s + g, s + g + bd), P['skin_chroma'])
    bust = _median_skin(_box(px, u0, u1, max(s - g - bd, 0.0), s - g), P['skin_chroma'])
    face = np.median(np.stack([_median_skin(_box(px, *bx), P['skin_chroma']) for bx in face_boxes()]), 0)
    return neck, bust, face


def gain_for(px, params=None):
    """Per-channel gain of the rule and the numbers it came from."""
    import numpy as np
    P = dict(defaults(), **(params or {}))
    neck, bust, face = bands(px, P)
    fp = float(P['face_pull'])
    target = np.exp((1 - fp) * np.log(np.maximum(neck, 1e-5)) + fp * np.log(np.maximum(face, 1e-5)))
    raw = target / np.maximum(bust, 1e-5)
    g = np.clip(raw, *P['gain_limits'])
    clamped = bool(np.any(np.abs(raw - g) > 1e-9))
    g = 1.0 + float(P['strength']) * (g - 1.0)
    return g, {'neck_lin': neck, 'bust_lin': bust, 'face_lin': face, 'target_lin': target, 'clamped': clamped}


def neck_gain(px, params=None):
    """(per-channel gain of everything under the jaw towards the face, the face / neck CIEDE2000), or (None, dE)
    when the cap is off or the gap is under it."""
    import numpy as np
    P = dict(defaults(), **(params or {}))
    neck, _bust, face = bands(px, P)
    de = float(ciede2000(lin_to_lab(face), lin_to_lab(neck)))
    cap = P.get('neck_cap_de')
    if cap is None or de <= float(cap):
        return None, de
    g = (np.maximum(face, 1e-5) / np.maximum(neck, 1e-5)) ** (1.0 - float(cap) / de)
    return np.clip(g, *P['gain_limits']), de


def _col_medians(px, P, edges):
    """Per column between the u edges: median skin colour of the neck band and of the bust band, or (None, None) when
    less than half of either block is skin-coloured (cloth, hair, the edge of the map)."""
    import numpy as np
    s, g, bd = float(P['seam_v']), float(P['band_gap']), float(P['band'])
    out = []
    for u0, u1 in zip(edges[:-1], edges[1:]):
        nb = _box(px, u0, u1, s + g, s + g + bd).reshape(-1, 3)
        bb = _box(px, u0, u1, max(s - g - bd, 0.0), s - g).reshape(-1, 3)
        wn, wb = _skin_weight(nb, P['skin_chroma']) > 0.5, _skin_weight(bb, P['skin_chroma']) > 0.5
        ok = wn.mean() > 0.5 and wb.mean() > 0.5
        out.append((np.median(nb[wn], 0), np.median(bb[wb], 0)) if ok else (None, None))
    return out


def gain_columns(px, params=None):
    """Column gains along the seam, RELATIVE to the one gain of gain_for(): (u centres, n x 3 relative gains, valid).
    Each column's own neck / bust ratio over the centre ratio, columns without skin filled from the nearest valid
    one, smoothed across columns, limited to column_limit, scaled by strength."""
    import numpy as np
    P = dict(defaults(), **(params or {}))
    n = int(min(max(int(P['columns_n']), 2), 16))
    _g, info = gain_for(px, P)
    u0, u1 = [float(x) for x in P['columns_span']]
    edges = np.linspace(u0, u1, n + 1)
    base = np.maximum(info['neck_lin'], 1e-5) / np.maximum(info['bust_lin'], 1e-5)
    rel, valid = np.ones((n, 3)), np.zeros(n, bool)
    for i, (nk, bs) in enumerate(_col_medians(px, P, edges)):
        if nk is not None:
            rel[i], valid[i] = (np.maximum(nk, 1e-5) / np.maximum(bs, 1e-5)) / base, True
    if valid.any():
        idx = np.where(valid)[0]
        for i in np.where(~valid)[0]:
            rel[i] = rel[idx[int(np.argmin(np.abs(idx - i)))]]
    for _ in range(int(P['column_smooth'])):
        pad = np.vstack([rel[:1], rel, rel[-1:]])
        rel = 0.25 * pad[:-2] + 0.5 * pad[1:-1] + 0.25 * pad[2:]
    rel = np.clip(rel, float(P['column_limit'][0]), float(P['column_limit'][1]))
    rel = 1.0 + float(P['strength']) * (rel - 1.0)
    return 0.5 * (edges[:-1] + edges[1:]), rel, valid


def measure_width(px, params=None, n_fine=24, columns_n=None):
    """The step ALONG the seam: CIEDE2000 neck / bust in n_fine columns of columns_span, before, with the one gain and
    with the column gains (in-sample: the column gains are fitted on the same bands, smoothed and limited)."""
    import numpy as np
    P = dict(defaults(), **(params or {}))
    if columns_n is not None:
        P['columns_n'] = columns_n
    g, _info = gain_for(px, P)
    cen, rel, valid = gain_columns(px, P)
    u0, u1 = [float(x) for x in P['columns_span']]
    edges = np.linspace(u0, u1, int(n_fine) + 1)
    rows = {'before': [], 'one_gain': [], 'columns': []}
    for (nk, bs), u in zip(_col_medians(px, P, edges), 0.5 * (edges[:-1] + edges[1:])):
        if nk is None:
            continue
        r_u = np.array([np.interp(u, cen, rel[:, c]) for c in range(3)])
        ln = lin_to_lab(nk)
        rows['before'].append(float(ciede2000(ln, lin_to_lab(bs))))
        rows['one_gain'].append(float(ciede2000(ln, lin_to_lab(bs * g))))
        rows['columns'].append(float(ciede2000(ln, lin_to_lab(bs * g * r_u))))
    out = {'fine_columns': len(rows['before']), 'columns_n': int(len(cen)), 'columns_valid': int(valid.sum())}
    for k, v in rows.items():
        out[f'dE00_{k}_mean'] = round(float(np.mean(v)), 2) if v else None
        out[f'dE00_{k}_max'] = round(float(np.max(v)), 2) if v else None
    out['relative_gain_min_max'] = [round(float(rel.min()), 3), round(float(rel.max()), 3)]
    return out


def measure(px, params=None, gain=None):
    """The colour step across the seam on one base colour map: linear RGB each side, CIEDE2000 neck-bust, face-bust
    and face-neck, before and (with `gain`, or the rule's own gain) after."""
    import numpy as np
    P = dict(defaults(), **(params or {}))
    g, info = gain_for(px, P) if gain is None else (np.asarray(gain, np.float64), dict(zip(('neck_lin', 'bust_lin', 'face_lin'), bands(px, P))))
    neck, bust, face = info['neck_lin'], info['bust_lin'], info['face_lin']
    after = bust * g
    lab = {k: lin_to_lab(v) for k, v in (('neck', neck), ('bust', bust), ('face', face), ('after', after))}

    def r(v):
        return [round(float(x), 4) for x in v]
    return {'neck_lin': r(neck), 'bust_lin': r(bust), 'face_lin': r(face), 'bust_after_lin': r(after), 'gain': r(g),
            'dE00_neck_bust_before': round(float(ciede2000(lab['neck'], lab['bust'])), 2),
            'dE00_neck_bust_after': round(float(ciede2000(lab['neck'], lab['after'])), 2),
            'dE00_face_bust_before': round(float(ciede2000(lab['face'], lab['bust'])), 2),
            'dE00_face_bust_after': round(float(ciede2000(lab['face'], lab['after'])), 2),
            'dE00_face_neck': round(float(ciede2000(lab['face'], lab['neck'])), 2),
            'lab_neck': lab_summary(neck), 'lab_bust': lab_summary(bust), 'lab_face': lab_summary(face)}


def load_px(path, size=1024, srgb=True):
    """H x W x 3 linear RGB (row 0 = bottom) of an image file, through Blender."""
    import bpy
    import numpy as np
    im = bpy.data.images.load(path, check_existing=False)
    sm = im.copy()
    if size and sm.size[0] != size:
        sm.scale(size, size)
    w, h = sm.size
    px = np.empty(w * h * 4, np.float32)
    sm.pixels.foreach_get(px)
    bpy.data.images.remove(sm)
    bpy.data.images.remove(im)
    px = px.reshape(h, w, 4)[..., :3].astype(np.float64)
    return np.where(px <= 0.04045, px / 12.92, ((px + 0.055) / 1.055) ** 2.4) if srgb else px


# ------------------------------------------------------------------------------------------------ the material step
def _bsdf(nt):
    return nt.nodes.get('skin_bsdf') or next((n for n in nt.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled'), None)


def remove(head, tag='mh_bust_'):
    """Take the bust match out again (links restored)."""
    nt = head.skin_material.node_tree
    for key, i_in, i_out in (('colour_out', 6, 2), ('rough_out', 0, 0)):
        n = nt.nodes.get(f'{tag}{key}')
        if n is None:
            continue
        src = n.inputs[i_in].links[0].from_socket if n.inputs[i_in].links else None
        for lk in list(n.outputs[i_out].links):
            if src is not None:
                nt.links.new(src, lk.to_socket)
    for n in [n for n in nt.nodes if n.name.startswith(tag)]:
        nt.nodes.remove(n)


def apply(head, maps, params=None, tag='mh_bust_'):
    """Insert the bust match into the head's skin material: every consumer of the base colour (the BSDF, the SSS
    radius curves, tints added by other tools) reads the matched colour. Returns measure()'s record plus the gain."""
    import numpy as np
    P = dict(defaults(), **(params or {}))
    mat = head.skin_material
    m = (maps or {}).get('basecolor')
    if mat is None or not m or not os.path.exists(m['path']):
        return {'ok': False, 'why': 'no skin material or base colour map'}
    nt = mat.node_tree
    remove(head, tag)
    px = load_px(m['path'])
    u0c, u1c = [float(x) for x in P['columns']]
    if _col_medians(px, P, [u0c, u1c])[0][0] is None:           # cloth, hair or background where the bands should be skin
        return {'ok': False, 'why': 'less than half of the neck band or of the bust band is skin-coloured: no match made'}
    g, _info = gain_for(px, P)
    rec = measure(px, P, gain=g)
    rec['gain_clamped'] = _info['clamped']                      # True: the ratio was outside gain_limits (a head and a body that do not belong together)
    b = _bsdf(nt)
    src = b.inputs['Base Color'].links[0].from_socket
    users = [lk.to_socket for lk in src.links]

    def node(kind, label, **props):
        n = nt.nodes.new(kind)
        n.name = n.label = f'{tag}{label}'
        n.location = (-700 + 180 * (len([x for x in nt.nodes if x.name.startswith(tag)]) % 6), 1300)
        for a, v in props.items():
            setattr(n, a, v)
        return n
    uvn = nt.nodes.get('uv') or next(n for n in nt.nodes if n.bl_idname == 'ShaderNodeUVMap')
    sep = node('ShaderNodeSeparateXYZ', 'uv_sep')
    nt.links.new(uvn.outputs['UV'], sep.inputs[0])
    mr = node('ShaderNodeMapRange', 'below_seam')
    mr.interpolation_type, mr.clamp = 'SMOOTHSTEP', True
    nt.links.new(sep.outputs['Y'], mr.inputs['Value'])
    mr.inputs['From Min'].default_value = float(P['seam_v']) - float(P['feather'])
    mr.inputs['From Max'].default_value = float(P['seam_v']) + float(P['feather'])
    mr.inputs['To Min'].default_value, mr.inputs['To Max'].default_value = 1.0, 0.0
    # skin texels only: (R - B) / R
    sc = node('ShaderNodeSeparateColor', 'rgb')
    nt.links.new(src, sc.inputs['Color'])
    d = node('ShaderNodeMath', 'r_minus_b', operation='SUBTRACT')
    nt.links.new(sc.outputs['Red'], d.inputs[0])
    nt.links.new(sc.outputs['Blue'], d.inputs[1])
    q = node('ShaderNodeMath', 'chroma', operation='DIVIDE')
    nt.links.new(d.outputs[0], q.inputs[0])
    mx = node('ShaderNodeMath', 'r_floor', operation='MAXIMUM')
    nt.links.new(sc.outputs['Red'], mx.inputs[0])
    mx.inputs[1].default_value = 1e-4
    nt.links.new(mx.outputs[0], q.inputs[1])
    sk = node('ShaderNodeMapRange', 'is_skin')
    sk.clamp = True
    nt.links.new(q.outputs[0], sk.inputs['Value'])
    sk.inputs['From Min'].default_value, sk.inputs['From Max'].default_value = [float(x) for x in P['skin_chroma']]
    w = node('ShaderNodeMath', 'mask', operation='MULTIPLY')
    nt.links.new(mr.outputs['Result'], w.inputs[0])
    nt.links.new(sk.outputs['Result'], w.inputs[1])
    gm = node('ShaderNodeMix', 'gain_mix', data_type='RGBA')
    nt.links.new(w.outputs[0], gm.inputs[0])
    gm.inputs[6].default_value = (1.0, 1.0, 1.0, 1.0)
    gm.inputs[7].default_value = (*[float(x) for x in g], 1.0)
    out = node('ShaderNodeMix', 'colour_out', data_type='RGBA', blend_type='MULTIPLY')
    out.inputs[0].default_value = 1.0
    nt.links.new(src, out.inputs[6])
    nt.links.new(gm.outputs[2], out.inputs[7])
    for s in users:
        nt.links.new(out.outputs[2], s)
    ng, nde = neck_gain(px, P)
    rec['neck_pull'] = {'dE00_face_neck': round(nde, 2), 'gain': None if ng is None else [round(float(x), 4) for x in ng]}
    if ng is not None:
        # under the jaw: the bust gain times the neck's gain towards the face (colour_out stays the last node)
        nj = node('ShaderNodeMapRange', 'below_jaw')
        nj.interpolation_type, nj.clamp = 'SMOOTHSTEP', True
        nt.links.new(sep.outputs['Y'], nj.inputs['Value'])
        nj.inputs['From Min'].default_value, nj.inputs['From Max'].default_value = [float(x) for x in P['jaw_v']]
        nj.inputs['To Min'].default_value, nj.inputs['To Max'].default_value = 1.0, 0.0
        nw = node('ShaderNodeMath', 'neck_mask', operation='MULTIPLY')
        nt.links.new(nj.outputs['Result'], nw.inputs[0])
        nt.links.new(sk.outputs['Result'], nw.inputs[1])
        nm = node('ShaderNodeMix', 'neck_mix', data_type='RGBA')
        nt.links.new(nw.outputs[0], nm.inputs[0])
        nm.inputs[6].default_value = (1.0, 1.0, 1.0, 1.0)
        nm.inputs[7].default_value = (*[float(x) for x in ng], 1.0)
        nb = node('ShaderNodeMix', 'neck_bust', data_type='RGBA', blend_type='MULTIPLY')
        nb.inputs[0].default_value = 1.0
        nt.links.new(gm.outputs[2], nb.inputs[6])
        nt.links.new(nm.outputs[2], nb.inputs[7])
        nt.links.new(nb.outputs[2], out.inputs[7])
    if int(P['columns_n']) >= 2:
        # a gain per column along the seam: ramp over u (relative gain / 2), faded to the one gain below the seam
        cen, rel, valid = gain_columns(px, P)
        u0, u1 = [float(x) for x in P['columns_span']]
        cx = node('ShaderNodeMapRange', 'column_x')
        cx.clamp = True
        nt.links.new(sep.outputs['X'], cx.inputs['Value'])
        cx.inputs['From Min'].default_value, cx.inputs['From Max'].default_value = u0, u1
        cr = node('ShaderNodeValToRGB', 'column_ramp')
        ramp = cr.color_ramp
        ramp.interpolation = 'LINEAR'
        while len(ramp.elements) < len(cen):
            ramp.elements.new(0.5)
        for e, u, r3 in zip(ramp.elements, cen, rel):
            e.position = float((u - u0) / max(u1 - u0, 1e-6))
            e.color = (*[float(x) * 0.5 for x in r3], 1.0)
        nt.links.new(cx.outputs['Result'], cr.inputs['Fac'])
        x2 = node('ShaderNodeVectorMath', 'column_x2', operation='SCALE')
        nt.links.new(cr.outputs['Color'], x2.inputs[0])
        x2.inputs['Scale'].default_value = 2.0
        rl = node('ShaderNodeMix', 'column_rel', data_type='RGBA')
        rl.inputs[6].default_value = (1.0, 1.0, 1.0, 1.0)
        nt.links.new(x2.outputs['Vector'], rl.inputs[7])
        fade = float(P['column_fade_v'])
        if fade > 1e-6:
            fd = node('ShaderNodeMapRange', 'column_fade')
            fd.interpolation_type, fd.clamp = 'SMOOTHSTEP', True
            nt.links.new(sep.outputs['Y'], fd.inputs['Value'])
            fd.inputs['From Min'].default_value, fd.inputs['From Max'].default_value = float(P['seam_v']) - fade, float(P['seam_v'])
            nt.links.new(fd.outputs['Result'], rl.inputs[0])
        else:
            rl.inputs[0].default_value = 1.0
        cg = node('ShaderNodeMix', 'column_gain', data_type='RGBA', blend_type='MULTIPLY')
        cg.inputs[0].default_value = 1.0
        cg.inputs[6].default_value = (*[float(x) for x in g], 1.0)
        nt.links.new(rl.outputs[2], cg.inputs[7])
        nt.links.new(cg.outputs[2], gm.inputs[7])
        rec['columns'] = {'u': [round(float(u), 4) for u in cen], 'relative_gain': [[round(float(x), 4) for x in r3] for r3 in rel],
                          'valid': [bool(v) for v in valid]}
    rec['width'] = measure_width(px, P, columns_n=max(int(P['columns_n']), 8))
    # Mix's first output slot differs by data type: keep a uniform handle for remove()
    out.name = f'{tag}colour_out'
    rec.update(ok=True, params={k: (list(v) if isinstance(v, tuple) else v) for k, v in P.items()}, consumers=len(users))
    # roughness: the bust's SRMF roughness up to the neck's
    if P['match_roughness'] and (maps or {}).get('srmf') and os.path.exists(maps['srmf']['path']):
        sr = load_px(maps['srmf']['path'], srgb=False)[..., 1]
        u0, u1 = P['columns']
        s_, g_, bd = float(P['seam_v']), float(P['band_gap']), float(P['band'])
        h, wd = sr.shape
        rn = float(np.median(sr[int((s_ + g_) * h):int((s_ + g_ + bd) * h), int(u0 * wd):int(u1 * wd)]))
        rb = float(np.median(sr[int(max(s_ - g_ - bd, 0) * h):int((s_ - g_) * h), int(u0 * wd):int(u1 * wd)]))
        rg = float(np.clip(rn / max(rb, 1e-4), 0.8, 1.3))
        rm = nt.nodes.get('r x mult')
        if rm is not None:
            rs = rm.outputs[0]
            rusers = [lk.to_socket for lk in rs.links]
            k = node('ShaderNodeMapRange', 'rough_gain')
            nt.links.new(w.outputs[0], k.inputs['Value'])
            k.inputs['To Min'].default_value, k.inputs['To Max'].default_value = 1.0, rg
            ro = node('ShaderNodeMath', 'rough_out', operation='MULTIPLY')
            nt.links.new(rs, ro.inputs[0])
            nt.links.new(k.outputs['Result'], ro.inputs[1])
            for s in rusers:
                nt.links.new(ro.outputs[0], s)
            rec['roughness'] = {'neck': round(rn, 4), 'bust': round(rb, 4), 'gain': round(rg, 4)}
    return rec
