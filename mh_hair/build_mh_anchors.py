"""Build mh_anchor_uv_v1.json: every UV value this code reads off or draws on a MetaHuman head, from your own export.

The repository holds no position or size read off or drawn on a MetaHuman asset's UV layout. The beard anchors,
polygons, bare points and boxes (mh_beard), the brow joint rows, the hairline and the landmarks (mh_hair/mh_topology.py,
scene_server/hairlib/topology.py), the makeup landmarks, tables, windows and drawn places (mh_makeup/mh_regions.py),
the e2 face landmarks (design/primitives/e2_face/e2lib.py), the eye-map radii (mh_look/mh_eyes.py, studio/server.py),
the bust seam rows and boxes (mh_look/mh_body_match.py) and the skin-label bands (scene_server/redness_regions.py) all
read this one file through mh_topology.anchor_set(), found by $CHARGEN_MH_ANCHORS (the file or its folder). Without it
they refuse with a "not built" message. The file is MetaHuman data: keep it out of git (.gitignore lists it).

What the script computes from the head (it reproduces the numbers the code was written with when run on mh01):
  joints     a rig joint's nearest point on the head's outer skin, then that point's UV, folded onto the subject's
             left half (u -> 0.5 + |u - 0.5|; a FACIAL_C_ joint sits on the midline, u = 0.5), rounded to 4 places;
  slits      MOUTH_V, EYE_V: the middle of the v range of the mouth / left-eye hole of the outer skin; EYE_U: the u of
             the left eye hole's inner and outer end; eye_inner / eye_outer = (EYE_U, EYE_V); 4 places;
  nose tip   the most forward outer-skin vertex on the midline (|u - 0.5| < 1e-4, 0.45 < v < 0.6), its UV; 4 places.
Rounding: a value that falls near a rounding boundary can land one step (1e-4 UV) away from an earlier build, as
Blender's and a saved mesh's floats differ slightly; 1e-4 UV is under one texel of a 4K map (2.4e-4 UV).
What it cannot compute: points and tables that were measured by hand on one head (MEASURED below: the hairline from the
sideburn round the ear to the nape, three face landmarks, five makeup points placed between joints and the stomion,
the makeup mm scales and ring-to-mm tables, the hairline's fallback scale). Give them in a JSON file with --measured,
in the same layout as MEASURED ({set: {name: value}}): re-measure them on your own export, or copy them from an
earlier build of yours. Without them the file is written with those sets left out and lists them under "missing";
the code that needs them refuses.
Nor what was drawn by hand on the layout or measured by hand on Epic's maps (DRAWN below): the seven beard polygons,
the lip cut-out, the bare points and the beard's UV boxes; the makeup windows, the face outline, the jaw line, the
places of the face regions and three small offsets from the eye corners; the radii, ratio and search windows of
Epic's eye map and the studio's dark iris disk; the bust seam row, its column ranges, the jaw rows and the face boxes;
the eye band and lip rectangle of the skin-label maps. Give them in a second JSON file with --drawn, in the same
layout ({set: {name: value}}; DRAWN says what each value is and its form, check_drawn() checks it). Draw them over
your own export's maps (the head's base colour map, u > 0.5 is the subject's left; EYE_UV on its Eyes_Color map;
SKIN_BANDS in the skin-label maps' y = 1 - v) or copy them from an earlier build of yours. A
point may name a point the file already holds instead of copying its numbers: 'hairline:<name>' (HAIRLINE_UV),
'lmk:<name>' (LMK_UV for the beard, MAKEUP_LMK for makeup), or ['u:lmk:<name>', v] (that landmark's u at your v).
The beard's neck polygon must have 19 points or more and its cheek polygon 6 or more: points 9-18 of the neck are its
lower border and points 0-5 of the cheeks its upper border (mh_beard_regions.BORDER_PARTS). Without --drawn those
sets are left out and listed under "missing"; the code that needs them refuses.

  Blender (imports the character's head DNA with mh_trial/blender/ph_addon.py):
    blender -b --factory-startup --offline-mode -t 6 -P mh_hair/build_mh_anchors.py -- \\
        --char <character folder> --out <dir or file> [--measured <json>] [--drawn <json>]
  numpy only, from a head dump and its rig joints:
    python3 mh_hair/build_mh_anchors.py --dump <head_dump.npz> --bones <bones.json> --out <dir or file> [--measured ..]
        [--drawn ..]
    (head_dump.npz: head_lod0_mesh__V, head_lod0_mesh__vi, head_lod0_mesh__uv_DiffuseUV in the Blender world frame;
     bones.json: {"bones": {name: {"head": [x, y, z]}}}, the rig's joint heads in the same frame)
"""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, os.path.join(ROOT, 'mh_beard')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import mh_beard_regions as br  # noqa: E402
import mh_topology as mt  # noqa: E402

FORMAT = 'mh_anchor_uv_v1'
BROW_JOINTS = ('InA', 'InB', 'Mid', 'OutA', 'OutB')
HAIRLINE = ('front_mid', 'front_in', 'front_out', 'temple_corner', 'temple_low', 'sideburn_front', 'sideburn_bottom_f',
            'sideburn_bottom_b', 'ear_front', 'ear_top_f', 'ear_top', 'ear_top_b', 'ear_back', 'mastoid', 'nape_30',
            'nape_15', 'nape_mid')
HAIRLINE_JOINTS = {'front_mid': 'FACIAL_C_Hair1', 'front_in': 'FACIAL_L_12IPV_Hair1', 'front_out': 'FACIAL_L_HairA1',
                   'temple_corner': 'FACIAL_L_HairB1', 'temple_low': 'FACIAL_L_HairC1'}
# where each point comes from: 'joint:<name>', 'topology:<rule>', 'measured:<set>.<name>' (a hand-measured value)
LMK_UV = (('nose_tip', 'topology:nose_tip'), ('subnasale', 'measured'), ('pogonion', 'measured'),
          ('menton', 'joint:FACIAL_C_12IPV_Chin4'), ('trichion', 'joint:FACIAL_C_Hair1'), ('pre_ear_L', 'measured'),
          ('forehead_mid', 'joint:FACIAL_C_ForeheadSkin'))
MAKEUP_LMK = (
    ('eye_inner', 'topology:eye_inner'), ('eye_outer', 'topology:eye_outer'), ('cheek_apple', 'measured'),
    ('cheek_inner3', 'joint:FACIAL_L_CheekInner3'), ('cheek_outer1', 'joint:FACIAL_L_CheekOuter1'),
    ('cheek_outer3', 'joint:FACIAL_L_CheekOuter3'), ('cheekbone_a', 'measured'),
    ('cheekbone_b', 'joint:FACIAL_L_12IPV_CheekOuter2'), ('cheekbone_c', 'measured'),
    ('masseter', 'joint:FACIAL_L_Masseter'), ('jaw_recess', 'joint:FACIAL_L_JawRecess'),
    ('cheek_outer2', 'joint:FACIAL_L_CheekOuter2'), ('jaw_angle', 'joint:FACIAL_L_JawBulge'),
    ('jawline_1', 'joint:FACIAL_L_12IPV_Jawline1'), ('jawline_4', 'joint:FACIAL_L_12IPV_Jawline4'),
    ('jawline_6', 'joint:FACIAL_L_12IPV_Jawline6'), ('menton', 'joint:FACIAL_C_12IPV_Chin4'),
    ('chin', 'joint:FACIAL_C_Chin1'), ('temple', 'joint:FACIAL_L_Temple'), ('temple_3', 'joint:FACIAL_L_12IPV_Temple3'),
    ('forehead_mid', 'joint:FACIAL_C_ForeheadSkin'), ('nose_bridge', 'joint:FACIAL_C_NoseBridge'),
    ('nose_upper', 'joint:FACIAL_C_NoseUpper'), ('nose_tip', 'topology:nose_tip'),
    ('nose_tip1', 'joint:FACIAL_C_12IPV_NoseTip1'), ('nose_side_a', 'joint:FACIAL_L_NoseBridge'),
    ('nose_side_b', 'joint:FACIAL_L_NoseUpper'), ('nostril', 'measured'), ('ala', 'measured'),
    ('eyesack_lower', 'joint:FACIAL_L_EyesackLower'), ('nasolabial', 'joint:FACIAL_L_12IPV_NasolabialF5'),
    ('cupid', 'joint:FACIAL_C_LipUpper1'), ('lip_upper_skin', 'joint:FACIAL_C_LipUpperSkin'),
    ('pre_ear', 'measured:LMK_UV.pre_ear_L'), ('stomion', 'measured'))
# the hand-measured values --measured must give, per set: what each is
MEASURED = {
    'HAIRLINE_UV': {n: 'UV of the hairline point (left half), on the anatomical rule in mh_topology.Topology.scalp()'
                    for n in HAIRLINE if n not in HAIRLINE_JOINTS},
    'LMK_UV': {'subnasale': 'UV, midline: where the columella meets the upper lip',
               'pogonion': 'UV, midline: the most forward point of the chin',
               'pre_ear_L': 'UV of the point just in front of the left ear (tragus)'},
    'MAKEUP_LMK': {'cheek_apple': 'UV between the CheekInner3 and CheekOuter1 joints (the cheek apple)',
                   'cheekbone_a': 'UV on the cheekbone, medial end', 'cheekbone_c': 'UV toward the top of the ear, past '
                   'the 12IPV_CheekOuter4 joint', 'nostril': 'UV of the nostril opening',
                   'ala': 'UV of the outer edge of the nose wing',
                   'stomion': 'UV, midline: where the closed lips meet (mouth ring 5, upper lip)'},
    'MAKEUP_SCALARS': {'MM_U': 'mm per UV unit across the face', 'MM_V': 'mm per UV unit up the face'},
    'MAKEUP_RING_MM': {k: 'cumulative surface distance (mm) from the hole to each topology ring, mid-lid or mid-lip, '
                       'one value per ring' for k in ('EYE_UP_MM', 'EYE_LO_MM', 'LIP_UP_MM', 'LIP_LO_MM')},
    'HAIRLINE_SCALE_M_PER_UV': 'metres per UV unit used to move the hairline when no head is given',
}
# the hand-drawn and map-measured values --drawn must give, per set: (form, what it is). Forms:
#   uv       a point [u, v] on the subject's left half (u 0.5-1, v 0-1), or a named point of the file (see REFS)
#   line     2 or more such points; polygon: 3 or more (closed; a polygon that starts and ends on u = 0.5 is closed
#            along the midline)
#   box      [u0, u1, v0, v1], u0 < u1, v0 < v1, all 0-1; boxes: a list of boxes
#   range    [low, high], low < high, both 0-1
#   size     one number above 0 and at most 1 (a radius, a row, a width; UV units)
#   ratio    one number above 0 and at most 10
#   offset   [du, dv] from a point the file already holds; du: one such number (each -0.5 to 0.5)
#   ubox     [u_max, v_min, v_max] (folded u below u_max, v between); corner: [u_max, v_min] (u below, v above)
DRAWN = {
    'BEARD_REGIONS_UV': {r: ('polygon', f'the {r} region of the beard, left half (mh_beard_regions docstring)')
                         for r in br.REGION_NAMES},
    'BEARD_EXCLUDE_UV': {'lips': ('polygon', 'the lip vermilion, left half: no beard root lands inside')},
    'BEARD_BARE_UV': {n: ('uv', f'a place that must stay bare of beard: {n.replace("_", " ")}')
                      for n in br.BARE_NAMES},
    'BEARD_BOXES_UV': {'vertex': ('ubox', 'the vertices the beard skin tint is computed on'),
                       'lower_face': ('ubox', 'the triangles that can carry facial hair (grown by a pad)'),
                       'skin': ('ubox', 'the triangles facial hair can touch near its roots'),
                       'skin_cut': ('corner', 'taken out of the skin box: the eyes and the nose bridge')},
    'MAKEUP_WIN_UV': {'mouth': ('box', 'the window the mouth rings are drawn in'),
                      'eye_L': ('box', 'the window the left eye rings are drawn in'),
                      'eye_R': ('box', 'the window the right eye rings are drawn in'),
                      'brow': ('box', 'the window of the brow band'),
                      'face': ('box', 'the window of the face-scale regions')},
    'MAKEUP_DRAWN_UV': {
        'face_poly': ('line', 'outline of the made-up face, left half: hairline, in front of the ear, jaw edge, chin; '
                              'from the front midline to the chin midline'),
        'jaw_line': ('line', 'the edge of the jaw (contour), from the chin outward'),
        'face_fade_v': ('range', 'v range over which the outline fade goes from the neck width (below) to the face '
                                 'width (above)'),
        't_zone_top': ('uv', 'top of the t-zone nose line, midline'),
        'forehead': ('uv', 'centre of the forehead region'),
        'nose_bridge': ('line', 'the ridge of the nose, top to bottom, midline'),
        'nose_tip': ('uv', 'centre of the nose-tip region'),
        'nose_sides': ('line', 'the side wall of the nose, top to bottom'),
        'cheek_hollow': ('line', 'under the cheekbone: from in front of the ear toward the mouth corner'),
        'temple': ('uv', 'centre of the temple region'),
        'bronzer_temple': ('uv', 'centre of the bronzer at the temple'),
        'bronzer_cheek': ('line', 'the bronzer along the top of the cheekbone, inner to outer'),
        'around_nose': ('uv', 'the crease beside the nostril wing'),
        'wing_offset': ('offset', 'start of an eyeliner wing, from the outer eye corner (EYE_U[1], EYE_V)'),
        'outer_v_du': ('du', 'centre of the outer-corner V, across from the outer eye corner'),
        'inner_corner_du': ('du', 'centre of the inner-corner region, across from the inner eye corner')},
    'EYE_UV': {  # on Epic's eye map (the eyeball's own UV layout; the pupil sits at its centre, 0.5, 0.5)
        'iris_radius': ('size', 'iris radius of the default eye map; used when a map\'s own edge is not found'),
        'pupil_radius': ('size', 'pupil radius of the reference eye maps'),
        'limbal_min_to_edge': ('ratio', 'iris edge = radius of the limbal ring\'s luminance minimum times this'),
        'pupil_fallback': ('size', 'pupil radius taken when a map has no dark centre'),
        'inner_zone_max': ('size', 'outer radius of the zone the iris\'s warm colour is measured in'),
        'limbal_search': ('range', 'radii searched for the limbal ring\'s luminance minimum'),
        'iris_window': ('range', 'an iris edge found outside these radii is replaced by iris_radius'),
        'cornea_iris_radius': ('size', 'iris radius the cornea step takes when it has no eye map'),
        'dark_disk_radius': ('size', 'outer radius of the iris disk the studio darkens for its dark brown eyes'),
        'dark_disk_soft': ('size', 'width of that disk\'s soft edge')},
    'BUST_UV': {  # on the head's base colour map
        'seam_v': ('size', 'v of the neck / bust seam row across the front of the neck'),
        'columns': ('range', 'u range of the front columns the neck and bust bands are measured in'),
        'columns_span': ('range', 'u range of the seam the column gains cover (the front of the neck)'),
        'jaw_v': ('range', 'v rows: the neck pull is full below the first and nothing above the second (the chin '
                           'edge)'),
        'face_boxes': ('boxes', 'the face reference boxes: the two cheeks and the forehead')},
    'SKIN_BANDS': {  # skin_labels' convention: x = u, y = 1 - v (from the top of the map)
        'eyes_y': ('range', 'y band of the eyes'),
        'lips': ('box', 'the lip rectangle [x0, x1, y0, y1]')},
}
# the named points a drawn set may use instead of numbers: {set: {kind: names}}; 'u:lmk' is the ['u:lmk:<name>', v]
# form
REFS = {'BEARD_REGIONS_UV': {'hairline': HAIRLINE}, 'BEARD_EXCLUDE_UV': {'hairline': HAIRLINE},
        'BEARD_BARE_UV': {'lmk': tuple(n for n, _ in LMK_UV)},
        'MAKEUP_DRAWN_UV': {'hairline': HAIRLINE, 'lmk': tuple(n for n, _ in MAKEUP_LMK),
                            'u:lmk': tuple(n for n, _ in MAKEUP_LMK)}}


def brow_joint(row, j):
    return f'FACIAL_L_ForeheadMid{row}' if j == 'Mid' else f'FACIAL_L_Forehead{j}{row}'


def joint_uv(topo, V, joints, names):
    """{name: [u, v]}: nearest outer-skin point of each joint, its UV folded onto the left half, 4 places."""
    missing = [n for n in names if n not in joints]
    if missing:
        raise SystemExit(f'the rig has no joint {", ".join(missing)}: not a MetaHuman face rig')
    X = np.array([joints[n] for n in names], np.float64)
    uv = topo.world_to_uv(X, V)[0]
    out = {}
    for n, (u, v) in zip(names, uv):
        u = 0.5 if n.startswith('FACIAL_C_') else 0.5 + abs(float(u) - 0.5)
        out[n] = [round(float(u), 4), round(float(v), 4)]
    return out


def hole_loops(topo):
    """Vertex loops round the holes of the outer-skin island, named by place only: 'neck' (centre v < 0.1), 'mouth'
    (on the midline), 'eye_L' / 'eye_R' (off it, left / right)."""
    Fm = topo.F[topo.main]
    E = np.concatenate([Fm[:, [0, 1]], Fm[:, [1, 2]], Fm[:, [2, 3]], Fm[:, [3, 0]]])
    key = np.minimum(E[:, 0], E[:, 1]) * (topo.nv + 1) + np.maximum(E[:, 0], E[:, 1])
    uq, cnt = np.unique(key, return_counts=True)
    b = uq[cnt == 1]
    adj = {}
    for x, y in zip((b // (topo.nv + 1)).tolist(), (b % (topo.nv + 1)).tolist()):
        adj.setdefault(x, []).append(y)
        adj.setdefault(y, []).append(x)
    seen, out = set(), {}
    for s in adj:
        if s in seen:
            continue
        loop, cur, prev = [s], s, None
        seen.add(s)
        while True:
            nx = [n for n in adj[cur] if n != prev and n not in seen]
            if not nx:
                break
            prev, cur = cur, nx[0]
            loop.append(cur)
            seen.add(cur)
        c = topo.vuv[loop].mean(0)
        name = ('neck' if c[1] < 0.1 else 'mouth' if abs(c[0] - 0.5) < 0.05 else 'eye_L' if c[0] > 0.5 else 'eye_R')
        if name in out:
            raise SystemExit(f'two {name} holes in the outer skin: not the MetaHuman head layout')
        out[name] = np.array(loop)
    for k in ('mouth', 'eye_L'):
        if k not in out:
            raise SystemExit(f'the outer skin has no {k} hole: not the MetaHuman head layout')
    return out


def topology_points(topo, V):
    loops = hole_loops(topo)
    eye = topo.vuv[loops['eye_L']]
    mouth = topo.vuv[loops['mouth']]
    eye_u = [round(float(eye[:, 0].min()), 4), round(float(eye[:, 0].max()), 4)]
    eye_v = round(float(0.5 * (eye[:, 1].min() + eye[:, 1].max())), 4)
    mouth_v = round(float(0.5 * (mouth[:, 1].min() + mouth[:, 1].max())), 4)
    uv = topo.vuv
    mid = np.nonzero(topo.outer & (np.abs(uv[:, 0] - 0.5) < 1e-4) & (uv[:, 1] > 0.45) & (uv[:, 1] < 0.6))[0]
    tip = mid[np.argmin(np.asarray(V, np.float64)[mid, 1])]          # the face looks down -y: most forward = min y
    return {'EYE_U': eye_u, 'EYE_V': eye_v, 'MOUTH_V': mouth_v, 'eye_inner': [eye_u[0], eye_v],
            'eye_outer': [eye_u[1], eye_v], 'nose_tip': [0.5, round(float(uv[tip, 1]), 4)]}


# ---------------------------------------------------------------------------------------------- the drawn values
def _is_num(x, lo, hi):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and lo <= x <= hi


def _nums(v, n, lo, hi):
    """[float, ...] when v is a list of n numbers in lo..hi, else None."""
    if isinstance(v, (list, tuple)) and len(v) == n and all(_is_num(x, lo, hi) for x in v):
        return [float(x) for x in v]
    return None


def _ref(s, refs):
    """True when s is '<kind>:<name>' (kind 'hairline', 'lmk' or 'u:lmk') with a name the set may refer to."""
    if not isinstance(s, str):
        return False
    kind, _, name = s.rpartition(':')
    return name in refs.get(kind, ())


def _point(p, refs):
    """The point in its stored form ([u, v], a name, or [name, v]), or None when it is not a valid one."""
    if isinstance(p, str):
        return p if _ref(p, refs) and not p.startswith('u:') else None
    if isinstance(p, (list, tuple)) and len(p) == 2 and isinstance(p[0], str):
        ok = p[0].startswith('u:') and _ref(p[0], refs) and _is_num(p[1], 0.0, 1.0)
        return [p[0], float(p[1])] if ok else None
    uv = _nums(p, 2, 0.0, 1.0)
    return uv if uv is not None and uv[0] >= 0.5 else None


def _value(form, v, refs):
    """(the value in its stored form, None) or (None, what is wrong) for one drawn value of DRAWN's form."""
    if form == 'uv':
        p = _point(v, refs)
        return (p, None) if p is not None else (None, 'not a left-half point [u, v] (u 0.5-1, v 0-1) or a known name')
    if form in ('line', 'polygon'):
        least = 2 if form == 'line' else 3
        if not isinstance(v, (list, tuple)) or len(v) < least:
            return None, f'not a list of {least} or more points'
        pts = [_point(p, refs) for p in v]
        bad = [i for i, p in enumerate(pts) if p is None]
        return (pts, None) if not bad else (None, f'point {bad[0]} is not a left-half point [u, v] or a known name')
    if form == 'boxes':
        if not isinstance(v, (list, tuple)) or not v:
            return None, 'not a list of boxes'
        out = [_value('box', b, refs) for b in v]
        bad = [i for i, (_, why) in enumerate(out) if why]
        return ([b for b, _ in out], None) if not bad else (None, f'box {bad[0]}: {out[bad[0]][1]}')
    if form == 'box':
        b = _nums(v, 4, 0.0, 1.0)
        ok = b is not None and b[0] < b[1] and b[2] < b[3]
        return (b, None) if ok else (None, 'not a box [u0, u1, v0, v1] with u0 < u1 and v0 < v1, all 0-1')
    if form == 'range':
        r = _nums(v, 2, 0.0, 1.0)
        return (r, None) if r is not None and r[0] < r[1] else (None, 'not a range [low, high], low < high, both 0-1')
    if form in ('size', 'ratio', 'du'):
        lo, hi, what = {'size': (0.0, 1.0, 'above 0 and at most 1'), 'ratio': (0.0, 10.0, 'above 0 and at most 10'),
                        'du': (-0.5, 0.5, 'from -0.5 to 0.5')}[form]
        ok = _is_num(v, lo, hi) and (form == 'du' or v > 0)
        return (float(v), None) if ok else (None, f'not a number {what}')
    if form == 'offset':
        o = _nums(v, 2, -0.5, 0.5)
        return (o, None) if o is not None else (None, 'not an offset [du, dv], each -0.5 to 0.5')
    if form == 'ubox':
        b = _nums(v, 3, 0.0, 1.0)
        return (b, None) if b is not None and b[1] < b[2] else (None, 'not [u_max, v_min, v_max], v_min < v_max, 0-1')
    if form == 'corner':
        c = _nums(v, 2, 0.0, 1.0)
        return (c, None) if c is not None else (None, 'not [u_max, v_min], both 0-1')
    raise KeyError(form)


def check_drawn(drawn):
    """The --drawn document checked against DRAWN: ({set: {name: value}} of the complete sets, the missing values as
    'SET' (the whole set) or 'SET.name'). A value of the wrong type, length or range, an unknown set, name or named
    point, or a beard polygon too short for BORDER_PARTS refuses (SystemExit naming every problem)."""
    drawn = {} if drawn is None else drawn
    if not isinstance(drawn, dict):
        raise SystemExit('--drawn: not a JSON object {set: {name: value}}')
    bad = [f'{s}: not a drawn set (one of {", ".join(DRAWN)})' for s in drawn if s not in DRAWN]
    sets, missing = {}, []
    for s, spec in DRAWN.items():
        got = drawn.get(s)
        if got is None:
            missing.append(s)
            continue
        if not isinstance(got, dict):
            bad.append(f'{s}: not an object {{name: value}}')
            continue
        bad += [f'{s}.{n}: not a name of this set' for n in got if n not in spec]
        vals = {}
        for n, (form, _) in spec.items():
            if n not in got:
                missing.append(f'{s}.{n}')
                continue
            v, why = _value(form, got[n], REFS.get(s, {}))
            if why:
                bad.append(f'{s}.{n}: {why}')
            else:
                vals[n] = v
        if len(vals) == len(spec):
            sets[s] = vals
    for part, (reg, _i0, i1) in br.BORDER_PARTS.items():
        poly = sets.get('BEARD_REGIONS_UV', {}).get(reg)
        if poly is not None and len(poly) <= i1:
            bad.append(f'BEARD_REGIONS_UV.{reg}: {len(poly)} points; its {part} is points {_i0}-{i1}, so it needs '
                       f'{i1 + 1} or more')
    if bad:
        raise SystemExit('--drawn: ' + '; '.join(bad))
    return sets, missing


def build(topo, V, joints, measured=None, drawn=None):
    """The anchor document: {'format', 'sets', 'source', 'missing'}."""
    if not topo.is_metahuman_head():
        raise SystemExit(f'{topo.nv} vertices, {topo.nf} faces: not head_lod0_mesh topology')
    measured = measured or {}
    dsets, dmissing = check_drawn(drawn)
    names = sorted({n for n, _ in br.ANCHOR_JOINTS} | set(HAIRLINE_JOINTS.values())
                   | {brow_joint(r, j) for r in '12' for j in BROW_JOINTS}
                   | {w[6:] for _, w in LMK_UV + MAKEUP_LMK if w.startswith('joint:')})
    J = joint_uv(topo, V, joints, names)
    T = topology_points(topo, V)
    sets, source, missing = {}, {}, []

    def meas(set_name, name):
        v = measured.get(set_name, {}).get(name) if isinstance(measured.get(set_name), dict) else None
        if v is None:
            missing.append(f'{set_name}.{name}')
        return v

    def point(set_name, name, where):
        if where.startswith('joint:'):
            return J[where[6:]], where
        if where.startswith('topology:'):
            return T[where[9:]], where
        s, n = (where[9:].split('.') if where.startswith('measured:') else (set_name, name))
        return meas(s, n), f'measured:{s}.{n}'

    def put(set_name, items):
        vals, src = {}, {}
        for name, where in items:
            vals[name], src[name] = point(set_name, name, where)
        source[set_name] = src
        if all(v is not None for v in vals.values()):
            return vals
        return None

    sets['BEARD_ANCHOR_UV'] = {n: J[n] for n, _ in br.ANCHOR_JOINTS}
    source['BEARD_ANCHOR_UV'] = {n: f'joint:{n}' for n, _ in br.ANCHOR_JOINTS}
    for r in '12':
        sets[f'BROW_ROW{r}_UV'] = [J[brow_joint(r, j)] for j in BROW_JOINTS]
        source[f'BROW_ROW{r}_UV'] = [f'joint:{brow_joint(r, j)}' for j in BROW_JOINTS]
    hl = put('HAIRLINE_UV', [(n, f'joint:{HAIRLINE_JOINTS[n]}' if n in HAIRLINE_JOINTS else 'measured')
                             for n in HAIRLINE])
    if hl is not None:
        sets['HAIRLINE_UV'] = [[n, hl[n][0], hl[n][1]] for n in HAIRLINE]
    for set_name, items in (('LMK_UV', LMK_UV), ('MAKEUP_LMK', MAKEUP_LMK)):
        v = put(set_name, items)
        if v is not None:
            sets[set_name] = v
    sc = {'MM_U': meas('MAKEUP_SCALARS', 'MM_U'), 'MM_V': meas('MAKEUP_SCALARS', 'MM_V'), 'MOUTH_V': T['MOUTH_V'],
          'EYE_V': T['EYE_V'], 'EYE_U': T['EYE_U']}
    source['MAKEUP_SCALARS'] = {'MM_U': 'measured:MAKEUP_SCALARS.MM_U', 'MM_V': 'measured:MAKEUP_SCALARS.MM_V',
                                'MOUTH_V': 'topology:MOUTH_V', 'EYE_V': 'topology:EYE_V', 'EYE_U': 'topology:EYE_U'}
    if None not in sc.values():
        sets['MAKEUP_SCALARS'] = sc
    rm = {k: meas('MAKEUP_RING_MM', k) for k in MEASURED['MAKEUP_RING_MM']}
    source['MAKEUP_RING_MM'] = {k: f'measured:MAKEUP_RING_MM.{k}' for k in rm}
    if None not in rm.values():
        sets['MAKEUP_RING_MM'] = rm
    s = measured.get('HAIRLINE_SCALE_M_PER_UV')
    source['HAIRLINE_SCALE_M_PER_UV'] = 'measured:HAIRLINE_SCALE_M_PER_UV'
    if s is None:
        missing.append('HAIRLINE_SCALE_M_PER_UV')
    else:
        sets['HAIRLINE_SCALE_M_PER_UV'] = float(s)
    for set_name in DRAWN:
        source[set_name] = f'drawn:{set_name}'
        if set_name in dsets:
            sets[set_name] = dsets[set_name]
    missing += dmissing
    return {'format': FORMAT, 'made_by': 'mh_hair/build_mh_anchors.py', 'sets': sets, 'source': source,
            'missing': sorted(set(missing))}


def from_dump(dump, bones):
    z = np.load(dump)
    V = z['head_lod0_mesh__V'].astype(np.float64)
    topo = mt.Topology(z['head_lod0_mesh__vi'].reshape(-1, 4), z['head_lod0_mesh__uv_DiffuseUV'].reshape(-1, 4, 2),
                       len(V))
    with open(bones, encoding='utf-8') as f:
        B = {k: tuple(v['head']) for k, v in json.load(f)['bones'].items()}
    return topo, V, B, {'dump': os.path.basename(dump), 'bones': os.path.basename(bones)}


def from_blender(char):
    """The character's head DNA imported with ph_addon: head_lod0_mesh and the head rig's joints, world frame."""
    trial = os.path.join(ROOT, 'mh_trial')
    for p in (os.path.join(trial, 'blender'), trial, os.path.join(trial, 'ue'), os.path.join(ROOT, 'harness')):
        if p not in sys.path:
            sys.path.insert(0, p)
    import mh_head
    import mh_manifest
    import ph_addon
    mfst = mh_manifest.load(char)
    ph_addon.enable()
    ph_addon.check_dna(mfst['head_dna'])
    inst = ph_addon.import_head(mfst['head_dna'], mh_head.maps_folder_of(mfst))
    ph_addon.suspend(inst)
    rig = inst.head_rig
    M = rig.matrix_world
    B = {b.name: tuple(M @ b.head_local) for b in rig.data.bones}
    meshes = {ph_addon.dna_mesh_name(inst, o): o for o in ph_addon.meshes_of(inst)}
    head = meshes['head_lod0_mesh']
    return mt.Topology.from_object(head), mh_head.eval_world_verts(head), B, {'char': mfst.get('id'), 'rig': rig.name}


def _read_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--char', help='a character folder (inside Blender)')
    ap.add_argument('--dump', help='head_dump.npz (numpy only, with --bones)')
    ap.add_argument('--bones', help='bones.json beside the dump')
    ap.add_argument('--measured', help='JSON of the hand-measured values ({set: {name: value}}, see MEASURED)')
    ap.add_argument('--drawn', help='JSON of the hand-drawn and map-measured values ({set: {name: value}}, see DRAWN)')
    ap.add_argument('--out', required=True, help='output file, or a folder for mh_anchor_uv_v1.json')
    a = ap.parse_args(argv)
    drawn = _read_json(a.drawn) if a.drawn else None
    check_drawn(drawn)                               # a wrong --drawn file refuses before the head is loaded
    if a.char:
        topo, V, B, info = from_blender(a.char)
    elif a.dump and a.bones:
        topo, V, B, info = from_dump(a.dump, a.bones)
    else:
        raise SystemExit('give --char (in Blender) or --dump and --bones')
    measured = _read_json(a.measured) if a.measured else None
    doc = build(topo, V, B, measured, drawn)
    doc['input'] = info
    out = a.out if a.out.endswith('.json') else os.path.join(a.out, mt.ANCHORS_FILE)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(doc, f, indent=1)
    print('@@MH_ANCHORS@@', out, 'sets', len(doc['sets']), 'missing', len(doc['missing']), flush=True)
    if doc['missing']:
        print('hand-measured or hand-drawn values not given (the sets that need them are left out):',
              ', '.join(doc['missing']))
    return doc


if __name__ == '__main__':
    main(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:])
