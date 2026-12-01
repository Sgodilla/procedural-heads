"""The skin part's authority side (P6; BUILD_PLAN M1; R2 rulings P6 Q1-Q44 (17:28) and the Q16 stop
ruling (17:33)). chargen scene_server/prim. Pure: numpy, hashlib, struct, ast and json; no bpy, PIL or mh_*.

What lives here: the six api.json rows' meanings as numbers (the worker's chain turns them into nodes), the skin spec
built from the document (spec_of: fail closed), the tone list (G19-ready), the redness model, and the start draw that
the episode builder writes into every start document (skin_start).

THE ROWS (api.json skin.*; slots are scene_doc.Document's: one per (name, selector), a partial call keeps the
arguments it leaves out; a slot that is missing is the row's default)
  set_texture(index 0-152)          the library index. No default: the start document sets it (Q16 stop ruling)
  set_tone(T1_light..T4_deep)        the tone; tone -> the library's set folder s0-s3 (assemble_character.py:73)
  set_tone_offset(lighter_share, warmer_share)   one global per-channel multiply of the base colour, face and bust
                                     alike: gain = ((1 + l)(1 + w), 1 + l, (1 + l)(1 - w)), then clamped to
                                     [0, 1]. Identity (no node) at (0, 0). It feeds skin_dark: the face albedo sample
                                     times the gain; makeup's key carries it
  set_oiliness(share 0-1, 0.5)       piecewise-linear through x1.0 at 0.5: roughness x1.2 at 0, x0.85 at 1;
                                     specular x0.8 at 0, x1.25 at 1. roughness_mult = the set's own skin.roughness x
                                     the roughness gain (the generator passes skin.roughness as roughness_mult,
                                     mh_hair2/mh_run.py:140); spec_mult = the specular gain (mh_skin.py:280, :286)
  set_redness(region, share 0-0.6)   one slot per region: R x (1 + share x mask(u, v)), clamped to [0, 1]; mask is
                                     1 inside the region's UV boxes and falls to 0 with a smoothstep over FEATHER_UV
                                     outside them (Chebyshev distance). Regions in a fixed order; identity at share 0
  set_detail(strength 0.5-1.5, 1.0)  the meso normal map's Strength (mh_skin normal_strength, mh_skin.py:305)
Replies are None.

THE SOURCE OF (index, tone) (Q16 and its stop ruling): the document's slots first; else the head record's
(index, tone) (a library head loaded through doc.load_face); else materialize is refused. There is NO hidden default
(S37). set_tone without set_texture applies to the head record's index.

THE START DRAW (Q16 stop ruling, 17:33): skin_start(seed, episode_id) -> the calls the episode builder writes into
every start document: the two drawn calls, then the START_DEFAULTS rows (P6b, the coordinator's 12:59 must of 16 Nov
2026: skin.set_tone_offset at its api default, not drawn, so an oracle's doc.get finds it; at (0, 0) the spec is the
one with the row absent, so the draw and every build are unchanged). Counter-mode SHA-256 (P6 PREREG draft 2):
  block(c) = sha256(START_DOMAIN || u64le(seed) || u32le(len(id)) || id (UTF-8) || u32le(c))
  u(c)     = the first 8 bytes of block(c) as a little-endian unsigned 64-bit integer
  index    = (u(0) x 153) >> 64            (Lemire's multiply-shift range reduction, without his rejection step:
                                             every index has floor or ceil of 2^64 / 153 values of u, a relative
                                             bias below 1e-17)
  tone     = tones_active()[(u(1) x n) >> 64]   n = 4 now (exactly uniform), 5 once G19's gated tone is registered
The agent may change both slots as usual.
"""
import ast
import hashlib
import math
import struct

import numpy as np

VERSION = 'skin_v3'                             # v3: the start's default tone-offset row (P6b); v2: check_call
N_INDEX = 153                                   # api.json skin.set_texture index 0-152; skinlib checks the library
TONES = (('T1_light', 's0'), ('T2_medium', 's1'), ('T3_tan', 's2'), ('T4_deep', 's3'))   # assemble_character.py:73
DEEP_TONE = None        # G19's owner sets (name, folder) in one commit with api.json, Sim2 and find; S61: the
#                         name is not "T5_dark", and T4_deep keeps its name
ROWS = ('skin.set_texture', 'skin.set_tone', 'skin.set_tone_offset', 'skin.set_oiliness', 'skin.set_redness',
        'skin.set_detail')
ARGS = {'skin.set_texture': ('index',), 'skin.set_tone': ('tone',),                # api.json's args per row (test S-2)
        'skin.set_tone_offset': ('lighter_share', 'warmer_share'), 'skin.set_oiliness': ('share',),
        'skin.set_redness': ('region', 'share'), 'skin.set_detail': ('strength',)}
REDNESS_REGIONS = ('cheeks', 'nose', 'chin', 'forehead', 'ears')   # api.json's enum, in the chain's fixed order
# api.json's ranges (test S-2 checks them against api.json); the proto clamps out-of-range numbers at call time with
# a note (dsl.check_value), so spec_of only re-checks them (fail closed on a document that bypassed the proto)
RANGES = {'index': (0, N_INDEX - 1), 'lighter_share': (-0.15, 0.15), 'warmer_share': (-0.1, 0.1),
          'oiliness': (0.0, 1.0), 'redness': (0.0, 0.6), 'detail': (0.5, 1.5)}
DEFAULTS = {'oiliness': 0.5, 'detail': 1.0, 'lighter_share': 0.0, 'warmer_share': 0.0, 'redness': 0.0}
OILINESS_KNOTS = {'roughness': (1.2, 1.0, 0.85), 'specular': (0.8, 1.0, 1.25)}   # gains at share 0, 0.5, 1
RED_MAX = 0.90          # R3b: redness never lifts the red albedo past this (a red albedo at 1.0 under subsurface
                        # scattering rendered as teal patches on light skins; a base already above it is kept)
FEATHER_UV = 0.015      # P6 PREREG draft 2 §5: the widest feather that stays off the lips from the chin box
START_DOMAIN = b'chargen skin_start v1\x00'
START_VERSION = 'skin_start_v1'                 # the draw (unchanged by P6b: the default row is not drawn)
# P6b (12:59 must): rows every start document sets at their api.json default (never drawn), after the
# drawn ones. An oracle reads them with doc.get, which the real server refuses on an unset row.
START_DEFAULTS = (('skin.set_tone_offset', {'lighter_share': DEFAULTS['lighter_share'],
                                            'warmer_share': DEFAULTS['warmer_share']}),)
MAX_EPISODE_ID = 512    # UTF-8 bytes


class SkinRefused(ValueError):
    """A skin spec that cannot be built (materialize is refused with this text)."""


# ------------------------------------------------------------------------------------------------- tones
def tones_active():
    """The tone names the server accepts, in order: T1-T4, plus G19's gated tone once it is registered."""
    return tuple(t for t, _ in TONES) + ((DEEP_TONE[0],) if DEEP_TONE else ())


def tone_folder(tone):
    """The library's set folder of a tone (s0-s3; the gated tone's own folder)."""
    for t, f in TONES + ((DEEP_TONE,) if DEEP_TONE else ()):
        if t == tone:
            return f
    raise SkinRefused(f'skin: tone {str(tone)[:40]!r} is not one of {", ".join(tones_active())}')


# ------------------------------------------------------------------------------------------------- numbers
def _num(v):
    """A finite float, with -0.0 written as 0.0 (the canonical JSON of the spec must not see the sign of a zero)."""
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise SkinRefused(f'skin: {str(v)[:40]!r} is not a number')
    f = float(v)
    if not math.isfinite(f):
        raise SkinRefused('skin: a value is not finite')
    return f + 0.0


def _in_range(name, v, what):
    lo, hi = RANGES[name]
    if not lo <= v <= hi:
        raise SkinRefused(f'skin: {what} {v!r} is outside {lo}..{hi}')
    return v


def _index(v, what):
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
        raise SkinRefused(f'skin: {what} must be an integer index, got {str(v)[:40]!r}')
    return int(_in_range('index', int(v), what))


def oiliness_gains(share):
    """(roughness gain, specular gain) at an oiliness share: piecewise-linear through exactly (1.0, 1.0) at 0.5."""
    s = _in_range('oiliness', _num(share), 'oiliness share')
    out = []
    for lo, mid, hi in (OILINESS_KNOTS['roughness'], OILINESS_KNOTS['specular']):
        if s == 0.5:
            out.append(mid)
        elif s < 0.5:
            out.append(mid + (lo - mid) * ((0.5 - s) / 0.5))
        else:
            out.append(mid + (hi - mid) * ((s - 0.5) / 0.5))
    return tuple(out)


def tone_gain(lighter_share=0.0, warmer_share=0.0):
    """The per-channel linear gain of set_tone_offset: ((1 + l)(1 + w), 1 + l, (1 + l)(1 - w)); exactly 1 at (0, 0)."""
    l = _in_range('lighter_share', _num(lighter_share), 'lighter_share')
    w = _in_range('warmer_share', _num(warmer_share), 'warmer_share')
    return np.array([(1.0 + l) * (1.0 + w), 1.0 + l, (1.0 + l) * (1.0 - w)], dtype=np.float64)


def apply_tone_offset(rgb, lighter_share=0.0, warmer_share=0.0):
    """Linear RGB (..., 3) -> the toned colour (the same arithmetic as the nodes). The identity returns an unchanged
    copy (no clamp), so the default is byte-equal; otherwise rgb x gain, clamped to [0, 1]."""
    rgb = np.asarray(rgb, dtype=np.float64)
    g = tone_gain(lighter_share, warmer_share)
    if bool((g == 1.0).all()):
        return rgb.copy()
    return np.clip(rgb * g, 0.0, 1.0)


def skin_dark_albedo(albedo, spec):
    """Q21: the albedo skin_dark reads is the face sample times tone_offset's gain (redness does not feed it). albedo:
    3 finite numbers (mh_render.face_albedo's list; it returns None when it has no sample, and that is refused here
    too). Returns a float64 (3,) array (mh_skin_dark reads it with float() and max(); a JSON record needs .tolist())."""
    ok = isinstance(albedo, (list, tuple, np.ndarray)) and not (isinstance(albedo, np.ndarray) and albedo.ndim != 1)
    ok = ok and len(albedo) == 3                      # after the ndim check: len() of a 0-d array raises TypeError
    ok = ok and all(not isinstance(x, (bool, np.bool_)) and isinstance(x, (int, float, np.integer, np.floating)) and
                    math.isfinite(float(x)) for x in albedo)
    if not ok:
        raise SkinRefused(f'skin_dark: the face albedo must be 3 finite numbers, got {str(albedo)[:60]}')
    t = spec['tone_offset']
    return apply_tone_offset(albedo, t['lighter_share'], t['warmer_share'])


def material_params(spec, roughness_base):
    """mh_skin.build_skin_material's params for the spec: the generator's {'roughness_mult': skin.roughness}, plus
    spec_mult and normal_strength only when they differ from mh_skin's defaults (1.0), so a defaults-only document
    passes exactly the generator's dict."""
    rb = _num(roughness_base)
    gr, gs = oiliness_gains(spec['oiliness'])
    out = {'roughness_mult': rb if gr == 1.0 else rb * gr}
    if gs != 1.0:
        out['spec_mult'] = gs
    if spec['detail'] != 1.0:
        out['normal_strength'] = spec['detail']
    return out


# ------------------------------------------------------------------------------------------------- redness
def label_regions(path):
    """skin_labels.REGIONS read with ast (skin_labels imports PIL at import, so it is never imported here):
    {name: [(x0, x1, y0, y1), ...]} in the UV square, y from the TOP of the PNG."""
    with open(path, encoding='utf-8') as f:
        tree = ast.parse(f.read(), filename=path)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'REGIONS' for t in node.targets):
            return {k: [tuple(b) for b in v] for k, v in ast.literal_eval(node.value).items()}
    raise ValueError(f'{path}: no REGIONS assignment')


def uv_box(box):
    """(x0, x1, y0, y1) with y from the top of the PNG -> (u0, u1, v0, v1) in Blender's UV (v = 1 - y)."""
    x0, x1, y0, y1 = (float(b) for b in box)
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError(f'box {box!r} is not inside the UV square with x0 < x1 and y0 < y1')
    return (x0, x1, 1.0 - y1, 1.0 - y0)


def _smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def redness_mask(u, v, boxes, feather=FEATHER_UV):
    """R3b: a soft blob per UV box [(u0, u1, v0, v1)]: smoothstep(1 - r2), r2 the squared elliptical
    radius about the box's centre with semi-axes of half the box plus the feather, so the mask is 1 at the centre and
    exactly 0 on and outside the ellipse inscribed in the box grown by the feather (it never leaves that grown box:
    the lips and eyes stay clear as before). R3a's mask was 1 over the whole box with a 0.015 feather, which rendered
    as hard-edged red rectangles. The maximum over the boxes (mirrored pairs never overlap)."""
    u, v = np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64)
    m = np.zeros(np.broadcast(u, v).shape, dtype=np.float64)
    for u0, u1, v0, v1 in boxes:
        a, b = (u1 - u0) / 2.0 + float(feather), (v1 - v0) / 2.0 + float(feather)
        r2 = ((u - (u0 + u1) / 2.0) / a) ** 2 + ((v - (v0 + v1) / 2.0) / b) ** 2
        m = np.maximum(m, _smoothstep(1.0 - r2))
    return m


def apply_redness(rgb, u, v, shares, boxes_of, feather=FEATHER_UV):
    """Linear RGB (..., 3) at UVs (u, v) -> R x prod over regions (1 + share x mask), clamped to [0, 1], in
    REDNESS_REGIONS' order (the chain's node order; the product does not depend on it). G and B are unchanged; a region
    with share 0 (or no slot) adds nothing, and with no share at all the result is an unchanged copy."""
    rgb = np.array(rgb, dtype=np.float64)
    active = [(r, float(shares[r])) for r in REDNESS_REGIONS if float(shares.get(r, 0.0)) != 0.0]
    if not active:
        return rgb
    g = np.ones(np.broadcast(np.asarray(u), np.asarray(v)).shape, dtype=np.float64)
    for r, s in active:
        if r not in boxes_of:
            raise SkinRefused(f'skin: redness region {r!r} has no UV boxes in the region table')
        g = g * (1.0 + s * redness_mask(u, v, boxes_of[r], feather))
    r0 = rgb[..., 0]
    rgb[..., 0] = np.clip(np.minimum(r0 * g, np.maximum(r0, RED_MAX)), 0.0, 1.0)
    return rgb


# ------------------------------------------------------------------------------------------------- the spec
def head_skin_of(record):
    """(index, tone) of a head record's skin ({'index', 'tone'}), or (None, None) when it has none."""
    if record is None:
        return None, None
    if not isinstance(record, dict):
        raise SkinRefused('skin: the head record\'s skin must be a mapping {index, tone}')
    i, t = record.get('index'), record.get('tone')
    return (None if i is None else _index(i, 'the head record\'s index')), t


def spec_of(slots, head_skin=None):
    """The document part of skin's spec, from Document.slots and the head record's skin. Raises SkinRefused
    when there is no index or no tone (materialize is refused: the server has no hidden default, S37), on an unknown
    skin row, and on a value outside its range. Every value is a canonical float, and a defaults-only call gives the
    same spec as no call. The library fields (the set's manifest sha256 and skin.roughness) are added by skinlib."""
    hi, ht = head_skin_of(head_skin)
    rows = {}
    for (name, sel), kw in slots.items():
        if not name.startswith('skin.'):
            continue
        if name not in ROWS:
            raise SkinRefused(f'skin: the document has a skin row this server does not build: {name[:60]}')
        if not isinstance(kw, dict):
            raise SkinRefused(f'skin: {name}\'s slot is not a set of keyword arguments')
        extra = sorted(str(k) for k in kw if k not in ARGS[name])
        if extra:
            raise SkinRefused(f'skin: {name} has an argument api.json does not define: {extra[0][:40]!r} '
                              f'(it takes {", ".join(ARGS[name])})')
        if name == 'skin.set_redness' and 'region' in kw and (len(sel) != 1 or kw['region'] != sel[0][1]):
            raise SkinRefused('skin: a skin.set_redness slot\'s region is not its selector\'s')
        rows.setdefault(name, []).append((sel, kw))
    for name in ROWS:
        if name != 'skin.set_redness' and len(rows.get(name, ())) > 1:
            raise SkinRefused(f'skin: {name} has more than one slot')

    def one(name):
        got = rows.get(name)
        if not got:
            return {}
        sel, kw = got[0]
        if sel != ():
            raise SkinRefused(f'skin: {name} has a selector it does not take')
        return kw

    i = one('skin.set_texture').get('index', hi)
    t = one('skin.set_tone').get('tone', ht)
    if i is None and t is None:
        raise SkinRefused('skin: no skin is set (no skin.set_texture and skin.set_tone in the document, and the head '
                          'record has none); the start document sets both')
    if i is None:
        raise SkinRefused('skin: no skin index (no skin.set_texture in the document, and the head record has none)')
    if t is None:
        raise SkinRefused('skin: no skin tone (no skin.set_tone in the document, and the head record has none)')
    i = _index(i, 'skin.set_texture index')
    if t not in tones_active():
        raise SkinRefused(f'skin: tone {str(t)[:40]!r} is not one of {", ".join(tones_active())}')
    to = one('skin.set_tone_offset')
    lo = _in_range('lighter_share', _num(to.get('lighter_share', DEFAULTS['lighter_share'])), 'lighter_share')
    wa = _in_range('warmer_share', _num(to.get('warmer_share', DEFAULTS['warmer_share'])), 'warmer_share')
    oil = _in_range('oiliness', _num(one('skin.set_oiliness').get('share', DEFAULTS['oiliness'])), 'oiliness share')
    det = _in_range('detail', _num(one('skin.set_detail').get('strength', DEFAULTS['detail'])), 'detail strength')
    red = {}
    for sel, kw in rows.get('skin.set_redness', ()):
        if len(sel) != 1 or sel[0][0] != 'region' or sel[0][1] not in REDNESS_REGIONS:
            raise SkinRefused(f'skin: a skin.set_redness slot names no known region: {str(sel)[:80]}')
        s = _in_range('redness', _num(kw.get('share', DEFAULTS['redness'])), f'redness share ({sel[0][1]})')
        if s != 0.0:
            red[sel[0][1]] = s
    return {'index': i, 'tone': t, 'tone_offset': {'lighter_share': lo, 'warmer_share': wa}, 'oiliness': oil,
            'detail': det, 'redness': {r: red[r] for r in REDNESS_REGIONS if r in red}}


def check_call(slots, head_skin=None):
    """R-P1-2: at call time, every refusal spec_of would make at materialize that the document's rows decide: an
    unknown skin row, an argument api.json does not define, a selector, a value out of range, a tone that is not
    active, a redness region outside REDNESS_REGIONS, a head record that is not {index, tone}. A missing index or
    tone is NOT refused here: the start document writes set_texture before set_tone, and materialize refuses a
    document that still lacks one.

    Returns the head record to check the whole spec with now (skinspec.build_spec: the library set, the redness
    regions): head_skin with a missing index or tone filled in (0; the first active tone). A filled value is used only
    where neither the document nor the head record has one, so when the document is complete the whole spec equals
    materialize's, and when it is not, the library set and the redness regions are still checked at the call."""
    hi, ht = head_skin_of(head_skin)
    fill = {'index': 0 if hi is None else hi, 'tone': tones_active()[0] if ht is None else ht}
    spec_of(slots, fill)
    return fill


def makeup_basis(spec):
    """Q20: what makeup's re-measure is keyed on: (index, tone) plus tone_offset's parameters (redness and tints are
    local and left out). The measure itself is the map sample times tone_gain, by arithmetic."""
    return {'index': spec['index'], 'tone': spec['tone'], 'tone_offset': dict(spec['tone_offset'])}


# ------------------------------------------------------------------------------------------------- the start draw
def _start_u64(seed, eid, counter):
    h = hashlib.sha256(START_DOMAIN + struct.pack('<Q', seed) + struct.pack('<I', len(eid)) + eid
                       + struct.pack('<I', counter)).digest()
    return int.from_bytes(h[:8], 'little')


def _start_inputs(seed, episode_id):
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or not 0 <= int(seed) < 2 ** 64:
        raise ValueError('skin_start: seed must be an integer in 0 .. 2^64 - 1')
    if not isinstance(episode_id, str) or not episode_id:
        raise ValueError('skin_start: episode_id must be a non-empty string')
    try:
        eid = episode_id.encode('utf-8')
    except UnicodeEncodeError:
        raise ValueError('skin_start: episode_id is not valid UTF-8 text') from None
    if len(eid) > MAX_EPISODE_ID:
        raise ValueError(f'skin_start: episode_id is longer than {MAX_EPISODE_ID} bytes')
    return int(seed), eid


def skin_draw(seed, episode_id, tones=None):
    """(index, tone) of the registered start draw for (seed, episode_id). tones: the tone list (tones_active())."""
    seed, eid = _start_inputs(seed, episode_id)
    tones = tuple(tones_active() if tones is None else tones)
    if not tones:
        raise ValueError('skin_start: no tones')
    index = (_start_u64(seed, eid, 0) * N_INDEX) >> 64
    tone = tones[(_start_u64(seed, eid, 1) * len(tones)) >> 64]
    return index, tone


# R3b (the start head's adult read): the START of a build shows the start head in a drawn skin. That
# draw took any texture of the library, while the adult judge read the start head in a sample of 8 textures x 4
# tones, and one sampled look (texture 0, light tone) failed. A build's start now draws ONLY from START_TEXTURES x
# START_TONES: the looks the judge read and passed, so every first picture a build can show was read. Texture 0 is
# out for all four tones. r3a_target.POOL_TEXTURES (the screening shots) is this list; the runner's start op refuses
# any other start skin on the start head (start_look_problem). skin_draw itself is unchanged: a PERSON's own skin is
# drawn from the whole library as before (each person is read with their own look).
START_TEXTURES = (22, 43, 65, 87, 109, 130, 152)
START_TONES = ('T1_light', 'T2_medium', 'T3_tan', 'T4_deep')
START_LOOK_VERSION = 'skin_start_v2'


def episode_draw(seed, episode_id):
    """(index, tone) of a build's start: skin_draw's two numbers, the index taken from START_TEXTURES."""
    seed, eid = _start_inputs(seed, episode_id)
    tones = tuple(tones_active())
    if tones != START_TONES:
        raise ValueError('skin_start: the active tones are not the screened start tones')
    index = START_TEXTURES[(_start_u64(seed, eid, 0) * len(START_TEXTURES)) >> 64]
    tone = tones[(_start_u64(seed, eid, 1) * len(tones)) >> 64]
    return index, tone


def start_look_problem(calls):
    """Why these start calls ((name, kwargs) pairs) are not a screened start look of the start head, or None."""
    kw = dict((n, k) for n, k in calls)
    tex, tone = kw.get('skin.set_texture'), kw.get('skin.set_tone')
    if tex is None or tone is None:
        return 'the start sets no skin texture or no tone'
    if tex.get('index') not in START_TEXTURES or tone.get('tone') not in START_TONES:
        return 'the start skin is not one of the start looks the adult check read (prim/skin.START_TEXTURES)'
    return None


def skin_start(seed, episode_id):
    """The start calls, as (name, kwargs) pairs in the document's order: the registered draw's two, then the
    START_DEFAULTS rows at their api defaults (P6b)."""
    index, tone = episode_draw(seed, episode_id)
    return [('skin.set_texture', {'index': index}), ('skin.set_tone', {'tone': tone})] + \
        [(n, dict(kw)) for n, kw in START_DEFAULTS]


def start_record(seed, episode_id):
    """What the episode's provenance records about its start skin (the draw can be re-run from it)."""
    index, tone = skin_draw(seed, episode_id)
    return {'version': START_VERSION, 'seed': int(seed), 'episode_id': episode_id, 'n_index': N_INDEX,
            'tones': list(tones_active()), 'index': index, 'tone': tone}


def episode_start_record(seed, episode_id):
    """start_record's form for a build's start (the draw over START_TEXTURES)."""
    index, tone = episode_draw(seed, episode_id)
    return {'version': START_LOOK_VERSION, 'seed': int(seed), 'episode_id': episode_id,
            'textures': list(START_TEXTURES), 'tones': list(START_TONES), 'index': index, 'tone': tone}


def canonical(spec):
    """The spec as canonical JSON: cache.canon_json itself (the form cache.spec_key hashes)."""
    import cache                       # scene_server/cache.py (hashlib, json only); scene_server is on sys.path
    return cache.canon_json(spec)
