"""The ENVIRONMENT primitives, inside Blender 5.2.3: small tools with physical parameters that an agent (or the
env_draw skill) composes. Each returns {'tool', 'args', 'set'}: 'args' replays the call exactly (it carries what the
call resolved: the HDRI file's md5, a fill's colour, the metered EV), 'set' is what it set (Blender values, measured
numbers) for the trace. chargen mh_env; fix1 2026-11-11; fix2 2026-11-11 (review 2: the frozen HDRI
stats and the race-free cache, B1; one light colour model, C5; the meter refuses lights it does not know, C7); fix3
2026-11-11 (review 3: temperatures outside the colour model refused; the light check reads what the render holds:
instances, emissive materials, excluded collections; render_emitters); fix4 2026-11-11 (env.light colour_model,
required on every call: 'bradford' or the legacy 'rec709_div', no silent default; the light check: OSL only while
Cycles' OSL is on, node groups too deep to walk refused, collection instances deeper than Blender renders ignored, view
layers never evaluated); fix5 2026-11-11 (review 4: env.light's argument guard, the own lights' render state); fix6
2026-11-12 (review 5: the light check reads what the RENDER evaluates, through a render-mode pass, wherever the viewport
may differ: RENDER_PASS, run_render_pass, render_emitters; with no scene camera, a stand-in camera for the pass); fix7
2026-11-12 (review 6: 'auto' runs the pass for keys, drivers and NLA strips that write what the walk reads
(animation_writes) and for render-time handlers it does not know (unknown_render_handlers); drivers that read what the
pass sets, 'cannot check' (driver_reads); use_sequencer off only with strips; Volume Coefficients and custom group nodes
walked; the world env.hdri / env.world_grey set recorded and a change refused (world_state); the render counters put in
order at each check); fix8 2026-11-15 (review 7's must-fix items, for the scene server's pin: the gate also counts an
animated is_active_output / target on ANY node (a Group Output's) and Cycles' shading_system, and the pass reads OSL as
the render evaluates it [1]; when the pass runs only for keys, drivers, NLA strips or render-time handlers, the viewport
walk runs too and either refusing refuses [2]; a rendered view layer's world_override refused [3]; a driver that reads
the scene camera is 'cannot check' with or without a camera, and a geometry nodes camera reader's verdict holds for the
camera at the check [4]; P3 ruling Q4: env_stats' strict frozen mode, which hdri_stats / hdri_map honour (no memo));
fix8 round 2 2026-11-15 (review 8: Python that runs at render time, a render-time handler this module does not know or
a driver that is not a simple expression (python_drivers), makes the check 'cannot check' [M1]; a driver variable that
targets a camera object or camera data counts as reading the camera [M2]); fix8 SHOULD 1 2026-11-16 (the final check of
round 2: driver_reads also follows a variable's data path one prefix at a time to the checked scene, a camera object or
camera data, and the parents and constraints of every object on the way to a camera, _indirect_reads).

API name (env_draw.TOOLS)   method
  env.lights_clear          env_lights_clear()                    removes this module's practical lights
  env.hdri                  env_hdri(hdri_id, rotation_deg, strength, md5=None)
                                                                  world light AND the background seen through the lens
  env.world_grey            env_world_grey(level, rgb)            a plain grey world (the studio rigs')
  env.light                 env_light(kind, azimuth_deg, elevation_deg, distance_m, size_m, power_w,
                                      colour_model (required, fix4) + colour_k + reference_k | rgb |
                                      colour_from='hdri_mean')
                                                                  one practical light
  camera.white_balance      camera_white_balance(kelvin, reference_k)    Blender view white balance
  camera.exposure           camera_exposure(mode='incident', eps_ev, ...)   see below

camera.exposure modes. A call with `ev` (a recorded call) sets that EV and never meters, whatever the mode.
  incident  (default everywhere) env_meter's analytic incident meter: irradiance on a camera-facing card at the face
            from the rotated, strength-scaled HDRI's 256 x 128 map plus each light's irradiance_at x cos;
            EV = log2(G / (0.18 E / pi)) + eps_ev. No render: the same EV on any device; skin, hair and makeup play no
            part. The card faces (card_az_deg, card_el_deg) (env_draw writes the shot camera's yaw and pitch; None =
            the scene camera's direction from the target). Every light the render holds must be one env.light set,
            with no other emitter (instances, emissive materials, a foreign world; scene_lights_check, fix3), or the
            call raises.
  greycard  CHECK mode: a preview (96 px x 64 spp by default, PREVIEW) with every material overridden by an 18 %
            grey diffuse, the face box's median luminance -> EV = log2(G / median) + eps_ev (the reviewer's grey card:
            within 0.001 EV of the true albedo ratio). The incident meter lands within 0.2 EV of it on the test
            sphere (19 cases, fix1); the flat card and the sphere's box median differ by geometry, not by error.
  ev        a given EV.
  auto_face LEGACY ONLY (mh_render.meter's face-priority idea): meters the face itself, so every face lands at the
            same luminance and SKIN TONE IS ERASED (review 1: dark/light EV difference 0.000 instead of -1.5 / -3.0);
            it also meters hair and beard in its box. Kept to reproduce old records; never a default. Do not stack
            look.exposure_rule on any mode: it assumed this meter and would darken dark faces a second time.

EnvPrims(scene, target, ...) binds them to one scene and one light target (the face centre): EnvPrims.table() is the
{API name: callable} map that env_draw.run / env_draw.replay take.

Conventions (as mhc_spec.light / mhc_tools.custom_lights): azimuth 0 = in front of the face (the head looks down -Y),
+ = toward +X (the subject's left), elevation + = up. env_hdri(rotation_deg=+t) turns the world t degrees
counter-clockwise seen from above, so every direction in the HDRI moves to azimuth + t. Strength multiplies the HDRI
normalised to a cosine-weighted mean luminance of 1 (photostyle.hdri_mean's normalisation).
"""
import json
import math
import os
import re
import sys
import time

import bpy
import numpy as np
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import env_draw as D  # noqa: E402
import env_meter as M  # noqa: E402
import env_stats as S  # noqa: E402

PREFIX = '__mh_env_'
HDRI_DIRS = [p for p in os.environ.get('MH_ENV_HDRI_DIRS', os.pathsep.join((
    '/data/chargen_data/scratch_archive_2026-11-10/hdri_local', '/data/chargen_data/env_2026-11-11/hdri_4k'))
    ).split(os.pathsep) if p]
# HDRI stats and maps (fix2, review 2 B1): the frozen read-only set (env_stats.FROZEN_DIR) first, then a per-file cache
# for any other file (one JSON and one map per md5, written atomically: no shared file). Tests may point CACHE_DIR
# elsewhere.
CACHE_DIR = S.CACHE_DIR
LUM = M.LUM
STATS_VERSION = M.STATS_VERSION
METER_SPP, METER_STAT = D.METER['preview_spp'], D.METER['stat']     # the legacy auto_face meter
# the greycard CHECK's own preview: 96 px x 64 spp. The auto_face preview (48 px x 16 spp) read a grey card up to
# 0.33 EV dark under a sun HDRI (a noisy median reads low; tests/test_env_blender.py 'incident_matches_greycard', fix1)
PREVIEW = {'greycard': {'preview_min': 96, 'preview_spp': 64}, 'auto_face': {'preview_min': 48, 'preview_spp': METER_SPP}}
MODES = ('incident', 'greycard', 'ev', 'auto_face')
equirect_dirs, az_el_of = M.equirect_dirs, M.az_el_of                 # (kept for older scripts)
_MAPS, _MANIFEST = {}, {}


# ------------------------------------------------------------------------------------------------ HDRI files and stats
def find_hdri(hdri_id, res='4k', md5=None):
    """The first file of this id in HDRI_DIRS; with md5 (a record's pin), the first whose content has that md5, so an
    older local copy of a file Poly Haven has since updated is skipped for the current one in the store (fix2).
    Raises ValueError when files exist but none has the md5, FileNotFoundError when there is none."""
    other = []
    for d in HDRI_DIRS:
        for ext in ('hdr', 'exr'):
            p = os.path.join(d, f'{hdri_id}_{res}.{ext}')
            if os.path.exists(p):
                if md5 is None or M.file_md5(p) == md5:
                    return p
                other.append(p)
    if other:
        raise ValueError(f'HDRI {hdri_id!r}: no file with the pinned md5 {md5}; other content in {other}')
    raise FileNotFoundError(f'HDRI {hdri_id!r} ({res}) is not in {HDRI_DIRS}')


def manifest_md5(path):
    """The md5 Poly Haven's API gave for this file, from a manifest.json beside it ([{'file', 'md5'}]), or None."""
    d = os.path.dirname(os.path.abspath(path))
    if d not in _MANIFEST:
        mf = os.path.join(d, 'manifest.json')
        try:
            _MANIFEST[d] = {m['file']: m.get('md5') for m in json.load(open(mf))} if os.path.exists(mf) else {}
        except (OSError, ValueError, KeyError, TypeError):
            _MANIFEST[d] = {}
    return _MANIFEST[d].get(os.path.basename(path))


def _pixels(img):
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    return px.reshape(h, w, 4)[..., :3]


def hdri_stats(path, img=None):
    """Numbers of one HDRI at rotation 0 (env_meter.stats_from_rgb) and its 256 x 128 luminance map, by the file's
    CONTENT hash (md5). Looked up in the frozen set first (env_stats.load_frozen: read-only, pinned by its sha256;
    every classed HDRI of the catalogue), then in the per-file cache CACHE_DIR/<md5>.json + <md5>_256x128.npy;
    computed from the pixels Blender decodes when neither has it, and cached with env_stats.cache_write (a unique
    temporary file and os.replace per file: no shared file, no read-modify-write; review 2 B1). A cached entry whose
    map is missing or corrupt is computed again. Returns the stats plus 'cached' and 'source' (frozen, cache,
    computed). fix8: in env_stats' strict frozen mode (env_stats.set_strict: the scene server's) only the strict set
    is read: a file whose md5 it does not hold, or whose map is not its entry's bytes, raises
    env_stats.StrictFrozenError, and nothing is computed or written to the cache. fix8 round 2 (review 8 SHOULD 1):
    outside strict mode, a file the frozen set holds whose frozen map is missing or not its entry's bytes raises
    env_stats.FrozenStatsError (it was computed again in silence)."""
    md5 = M.file_md5(path)
    s, src = S.stats_for_md5(md5, cache_dir=CACHE_DIR)
    if s is not None:
        m = None if S.strict_active() else _MAPS.get(md5)    # fix8: strict mode reads the strict set's map, no memo
        if m is None:
            m = S.map_for_md5(md5, cache_dir=CACHE_DIR)
        if m is not None:
            _MAPS[md5] = m
            return dict(s, cached=True, source=src)
    t = time.time()
    own = img is None
    if own:
        img = bpy.data.images.load(path, check_existing=False)
    try:
        rgb = _pixels(img)
    finally:
        if own:
            bpy.data.images.remove(img)
    s = M.stats_from_rgb(rgb)
    m = M.hdri_map_from_rgb(rgb)
    del rgb
    s.update(file=os.path.basename(path), hdri_id=M.hdri_id_of_file(path), md5=md5, version=STATS_VERSION,
             stats_s=round(time.time() - t, 2))
    try:
        s = S.cache_write(md5, s, m, CACHE_DIR)
    except OSError as ex:                       # a read-only disk: the numbers stand, only the cache is lost
        s = dict(s, cache_error=repr(ex)[:200])
    _MAPS[md5] = m
    return dict(s, cached=False, source='computed')


def hdri_map(md5, path=None, img=None):
    """The 256 x 128 luminance map of the file with this md5: the frozen one (checked against its sha256), else the
    cached one (checked likewise), else computed from `path`. fix8: in env_stats' strict frozen mode, the strict set's
    map on every call, checked against its entry's sha256 (env_stats.map_for_md5; StrictFrozenError for an md5 it does
    not hold): the memo is not read, so a map memoised before strict mode was set is never served."""
    if S.strict_active():                        # fix8
        m = S.map_for_md5(md5)
        _MAPS[md5] = m
        return m
    if md5 not in _MAPS:
        m = S.map_for_md5(md5, cache_dir=CACHE_DIR)
        if m is None:
            if path is None:
                raise FileNotFoundError(f'no map for md5 {md5} (frozen set or cache {CACHE_DIR}) and no file to '
                                        f'make it from')
            hdri_stats(path, img)
            m = _MAPS.get(md5)
        _MAPS[md5] = m
    return _MAPS[md5]


_BB = {}


BB_RANGE_K = (800.0, 11999.0)


def blackbody_rgb(kelvin):
    """Blender's own blackbody colour (luminance ~1) of a light at kelvin, read from a scratch light datablock, with
    kelvin held to BB_RANGE_K. Blender 5.2's light temperature has a hard minimum of 800 K, and its piecewise blackbody
    fit ends at 12000 K, where it steps by 0.1 % onto a constant (measured, fix2); holding the temperature at 11999 K
    keeps the colour continuous there and constant above (one pooled HDRI is balanced at 17000 K)."""
    k = round(min(max(float(kelvin), BB_RANGE_K[0]), BB_RANGE_K[1]), 1)
    if k not in _BB:
        ld = bpy.data.lights.get(PREFIX + 'bb_probe') or bpy.data.lights.new(PREFIX + 'bb_probe', 'POINT')
        ld.use_temperature = True
        ld.temperature = k
        _BB[k] = [float(x) for x in ld.temperature_color]
    return list(_BB[k])


def _unit_lum(rgb):
    l = float(np.dot(rgb, LUM))
    return [float(x) / l for x in rgb] if l > 0 else [1.0, 1.0, 1.0]


def light_colour_k(colour_k, reference_k=None, colour_model=None):
    """The colour env.light gives a real light of colour_k (K) in an HDRI whose data are balanced at reference_k (Poly
    Haven's whitebalance; None = 6500 K): (rgb at luminance 1, colour mode).

    fix4: colour_model (env_draw.COLOUR_MODELS), required: None (no model named) is refused like an unknown model
    (env_draw.check_colour_model: no silent default). 'rec709_div' gives the model below, fix2-fix3's, to the bit:
    mode 'blackbody_ratio'. 'bradford' (what env_draw v5 draws write) adapts
    blackbody(colour_k) from the white blackbody(reference_k) to the white blackbody(6500) in Bradford's cone space
    (env_draw.bradford_adapt), the way Blender's own view white balance adapts a picture, at luminance 1: mode
    'bradford'. Where that leaves the Rec.709 gamut (a negative channel: a 7500 K screen at a 2200 K reference;
    Blender would clamp it to 0 and change the luminance), the colour moves toward blackbody(6500) at the same
    luminance until its lowest channel is 0 (env_draw.gamut_map): mode 'bradford_gamut_mapped'. Either way the
    luminance is 1, so the light's power and the incident EV are the same in every model.

    ONE model for every temperature (fix2, review 2 C5): the von Kries ratio of Blender's own blackbody colours,
    blackbody(colour_k) / blackbody(reference_k) x blackbody(6500), at luminance 1. fix1 set a Blender temperature
    (the mired shift, env_draw.blender_light_k) inside 800-12000 K and used this ratio outside, and R/B jumped 5.6-8.5 %
    where the two met (review 2 t7). It gives blackbody(6500) for a light of the HDRI's own colour and
    blackbody(colour_k) when reference_k is None; blackbody_rgb holds both temperatures to 800-11999 K (Blender's colour
    is constant above 12000 K). Blender's fit has small seams of its own inside the range (0.23 % at 6365 K, 0.1 % at
    3315 K, measured); fix1's temperature branch had them too.

    fix3 (review 3 t7c; fix2 said "continuous in both temperatures", which was wrong): the ratio is NOT continuous in
    reference_k at low temperatures. Blender's blackbody has no blue below 1902 K and no green below 965 K, so the
    division hit its 1e-6 floor (a 2700 K lamp at a 1500 K reference: rgb [0, 0.0001, 13.85]; 960-970 K jumped
    89-99.6 %), and just above 1902 K the blue is a few times the fit's own noise. So reference_k below
    env_draw.REFERENCE_K_MIN (2000 K) is refused (ValueError), and so is a colour_k outside env_draw.COLOUR_K_RANGE
    (800-20000 K, Blender's light temperature range): env_draw.check_reference_k, check_colour_k."""
    D.check_colour_k(colour_k)
    D.check_reference_k(reference_k)
    model = D.check_colour_model(colour_model)
    ref = float(reference_k or D.NEUTRAL_K)
    a, b, c = blackbody_rgb(colour_k), blackbody_rgb(ref), blackbody_rgb(D.NEUTRAL_K)
    if model == 'rec709_div':
        return _unit_lum([x / max(y, 1e-6) * z for x, y, z in zip(a, b, c)]), 'blackbody_ratio'
    col, t = D.gamut_map(_unit_lum(D.bradford_adapt(a, b, c)), _unit_lum(c))
    return col, ('bradford' if t == 1.0 else 'bradford_gamut_mapped')


# ------------------------------------------------------------------------------------------------ what a render emits
# fix3 (review 3 t11): the incident meter's light check reads what the RENDER holds, not scene.objects. Measured
# against renders (fix3/probes/p2_visibility_truth.py, tests/test_env_blender.py 'light_check'): an excluded layer
# collection or a hide_render collection (or any parent of it) hides its objects from the render; viewport hiding (the
# object's, the collection's or the eye), holdout and indirect-only do not (those lights still light the face); a
# collection instance renders when its instancer does, minus hide_render collections and objects inside it; the
# viewport depsgraph lists instances (collection, vertex, face, particle, geometry nodes) but ignores hide_render and
# leaves out viewport-hidden objects, so it serves only for what the walk cannot see.
EMITTING_NODES = {        # node type: the inputs it emits through; it emits when every one of them can be non-zero
    'EMISSION': ('Strength', 'Color'),
    'BSDF_PRINCIPLED': ('Emission Strength', 'Emission Color'),
    'PRINCIPLED_VOLUME': ('Emission Strength', 'Emission Color'),
    'BACKGROUND': ('Strength', 'Color'),
    # fix7 (3b: lit, accepted by both paths): Blender 5's Volume Coefficients node emits its Emission
    # Coefficients (a vector; fix7 probe r1: inputs Absorption / Scatter Coefficients, Anisotropy, Emission Coefficients)
    'VOLUME_COEFFICIENTS': ('Emission Coefficients',),
}
# fix7 (3b: lit, accepted): an add-on's group node (bpy.types.ShaderNodeCustomGroup, node.type 'CUSTOM GROUP')
# holds its shader in node_tree, as a group node does: the walk enters both
GROUP_NODE_TYPES = ('GROUP', 'CUSTOM GROUP')
# fix4 (the open gaps of fix3, probe fix4/probes/p4_unknowns.json): fix3 walked node groups and collection instances to
# depth 16 and then answered 'no emission' (fail-open for groups; Blender has no group depth limit). Node groups deeper
# than NODE_GROUP_DEPTH_MAX now make the material unreadable: refused as 'cannot check'. Collection instances: Blender
# renders an instance at most INSTANCE_LEVELS_RENDERED instancers deep (a light 7 levels down lights the face, 8 and
# deeper neither render nor appear in the depsgraph; fix3 refused them): the walk stops there. Child collections inside
# an instanced collection add no level (Blender's instancing takes a collection with its children).
NODE_GROUP_DEPTH_MAX = 16
INSTANCE_LEVELS_RENDERED = 7
CANNOT_CHECK = 'cannot check: '        # material_emits' answer for a shader the walk cannot read


class _Unreadable(Exception):
    """A shader the walk cannot read: an OSL script node while Cycles' OSL is on, node groups nested deeper than
    NODE_GROUP_DEPTH_MAX."""


def _may_be_nonzero(sock):
    """False only for an unlinked socket whose value is 0 (every channel of a colour); a linked one may be anything."""
    if sock is None:
        return False
    if sock.is_linked:
        return True
    v = sock.default_value
    try:
        return any(float(x) != 0.0 for x in v[:3])
    except TypeError:
        return float(v) != 0.0


def _shader_into(nt, sock, groups, seen, osl=False):
    """Why the shader flowing into input `sock` (node tree nt) can emit (str), or None. Raises _Unreadable."""
    for lk in sock.links:
        if lk.is_muted or not lk.is_valid:
            continue
        why = _shader_from(nt, lk.from_node, lk.from_socket, groups, seen, osl)
        if why:
            return why
    return None


def _shader_from(nt, node, out, groups, seen, osl=False):
    """Why the shader leaving output `out` of `node` can emit (str), or None. groups: the group nodes entered so far,
    as (node tree, group node), innermost last. osl: Cycles' OSL is on (scene.cycles.shading_system). Raises
    _Unreadable for what the walk cannot read (fix4: fix3 answered None past its depth limit)."""
    key = (nt.as_pointer(), node.name, out.identifier, tuple(g.as_pointer() for _t, g in groups))
    if key in seen:
        return None
    if len(groups) > NODE_GROUP_DEPTH_MAX:
        raise _Unreadable(f'node groups nest deeper than {NODE_GROUP_DEPTH_MAX} (at {node.name!r} in '
                          f'{nt.name!r})')
    seen.add(key)
    t = node.type
    if node.mute:                                      # a muted node passes its internal links, or nothing
        for il in node.internal_links:
            if il.to_socket.identifier == out.identifier:
                return _shader_into(nt, il.from_socket, groups, seen, osl)
        return None
    if t in EMITTING_NODES:
        if all(_may_be_nonzero(node.inputs.get(s)) for s in EMITTING_NODES[t]):
            return f'{node.bl_idname} {node.name!r}'
        if t == 'PRINCIPLED_VOLUME' and _may_be_nonzero(node.inputs.get('Blackbody Intensity')):
            return f'{node.bl_idname} {node.name!r} (blackbody)'
        return None
    if t == 'SCRIPT':
        # fix4: Cycles runs a script node only with OSL on (probe p4d: off, an emitting one renders nothing); on, the
        # walk cannot read its closures, emitting or not
        if osl:
            raise _Unreadable(f"OSL script node {node.name!r} with Cycles' OSL on (its closures cannot be read)")
        return None
    if t in GROUP_NODE_TYPES:
        inner = node.node_tree
        outs = [n for n in (inner.nodes if inner else ()) if n.type == 'GROUP_OUTPUT']
        for go in ([n for n in outs if n.is_active_output] or outs)[:1]:
            for s in go.inputs:
                if s.identifier == out.identifier:
                    return _shader_into(inner, s, groups + [(nt, node)], seen, osl)
        return None
    if t == 'GROUP_INPUT':                             # back out to the group node's own input
        if not groups:
            return None
        pnt, gnode = groups[-1]
        for s in gnode.inputs:
            if s.identifier == out.identifier:
                return _shader_into(pnt, s, groups[:-1], seen, osl)
        return None
    if t == 'MIX_SHADER':                              # an unlinked factor of 0 or 1 passes one side only
        fac, ins = node.inputs[0], [node.inputs[1], node.inputs[2]]
        if not fac.is_linked:
            f = float(fac.default_value)
            ins = ins[:1] if f <= 0.0 else ins[1:] if f >= 1.0 else ins
        for s in ins:
            why = _shader_into(nt, s, groups, seen, osl)
            if why:
                return why
        return None
    for s in node.inputs:                              # an Add Shader, a reroute, any node a shader flows through
        if s.type == 'SHADER' or t == 'REROUTE':
            why = _shader_into(nt, s, groups, seen, osl)
            if why:
                return why
    return None


def material_emits(mat, osl=False):
    """Why `mat` can emit light in Cycles (str), or None: an Emission, a Principled BSDF's emission, a Principled
    Volume's emission or blackbody, or a Background that reaches the active Cycles output's Surface or Volume through
    groups, reroutes and mix / add shaders (a mix's unlinked factor of 0 or 1 passes one side), with a strength and a
    colour that are linked or not zero. A node that reaches no output emits nothing. fix4: a shader the walk cannot
    read gives a reason that starts with CANNOT_CHECK: an OSL script node when osl (Cycles' OSL on; off, Cycles skips
    script nodes), node groups nested deeper than NODE_GROUP_DEPTH_MAX."""
    nt = getattr(mat, 'node_tree', None)
    if nt is None:
        return None
    outp = nt.get_output_node('CYCLES')
    if outp is None:
        return None
    seen = set()
    for name in ('Surface', 'Volume'):
        s = outp.inputs.get(name)
        try:
            why = _shader_into(nt, s, [], seen, osl) if s is not None else None
        except _Unreadable as ex:
            return f'{CANNOT_CHECK}material {mat.name!r}: {ex} into {name}'
        if why:
            return f'material {mat.name!r}: {why} into {name}'
    return None


def _materials(ob):
    """The materials an object (original or evaluated) renders with: its slots and its data's list."""
    mats = [s.material for s in ob.material_slots if s.material is not None]
    mats += [m for m in (getattr(getattr(ob, 'data', None), 'materials', None) or ()) if m is not None]
    return mats


# fix5: modifiers that only move vertices: the render's material list and instances are the original's
DEFORM_ONLY_MODIFIERS = frozenset((
    'ARMATURE', 'CAST', 'CORRECTIVE_SMOOTH', 'CURVE', 'DISPLACE', 'HOOK', 'LAPLACIANDEFORM', 'LAPLACIANSMOOTH',
    'LATTICE', 'MESH_DEFORM', 'SHRINKWRAP', 'SIMPLE_DEFORM', 'SMOOTH', 'SURFACE_DEFORM', 'WARP', 'WAVE'))

# fix6 (review 5 finding 1): what the render evaluates otherwise than the viewport. fix5 read the VIEWPORT depsgraph
# and refused as 'cannot check' the differences it could name (a modifier's switches, an Is Viewport node, particle
# displays); a setting it did not name passed (review 5: Subdivision Surface levels 1 / 2, Simplify's subdivision limit
# 0 / 6, Multiresolution levels 0 / 2, each feeding a geometry nodes light instancer: 58 lights in the render, none in
# the viewport, accepted), and ordinary setups that render nothing were refused (finding 3: a Subdivision Surface off
# in the viewport, strand hair with Blender's default children or shown at 50 %, an unlinked Viewport Transform node).
# fix6 reads the RENDER depsgraph itself: the render-mode pass (run_render_pass) renders the scene with a RenderEngine
# that renders nothing (_RenderModeEngine; fix5 probe p4's method: bpy.ops.render.render(scene=...)) and records what
# each view layer's render depsgraph holds (_read_render_depsgraph: its lights, the lights among its instances, and the
# emissive materials of every other object and instance as the render evaluated them). Every setting with a viewport
# and a render value is then the render's, named or not.
# When (RENDER_PASS): 'auto' (the default) runs it when an object the render holds (render-visible, or rendered through
# a collection instance) is not plain (render_pass_reasons): a modifier that is not deform-only, a particle system,
# vertex or face instancing. A plain object renders the materials it has and makes no instance, so the viewport walk
# (fix4's: objects as set, collection instances walked as set) reads the values a plain scene holds as set, and nothing
# is rendered (the assembled head is plain: Armature and Displace modifiers, hair curves without modifiers). The values
# as set are not always the render's (3a: fix6 wrongly said the walk reads a plain scene "exactly"): a key, a
# driver or an NLA strip can write another value at render time, or one the viewport never evaluates (a viewport-hidden
# object, a render-mode Python driver), and a render-time Python handler can change the scene for the render alone.
# fix7: 'auto' also runs the pass when anything in the file animates what the walk reads (animation_writes) or a
# render-time handler mh_env does not know is installed (unknown_render_handlers). 'always': every check (the tests
# judge every case both ways; its cost on the head: fix6 FIX6_REPORT). fix8 (review 7 item 2): when the pass runs only
# for such reasons (no object the render holds is not plain), the viewport walk runs as well and the check refuses if
# either refuses ('auto' and 'always' alike; _walk_also): a render-mode function in the driver namespace can read what
# the pass sets for its run (its engine) without a driver variable that driver_reads sees (review 7, 2b: an emission
# on only while the engine is Cycles, dark in the pass, lit in the render; fix6's walk refused it).
# For its run only, the pass sets scene.render.engine to its engine and turns off use_compositing, use_sequencer,
# use_single_layer, use_border and use_multiview (every enabled view layer renders; no compositor, sequencer, border or
# stereo camera to fail on); each is set back after, whatever happens. Side effects (fix6 probes q1, q2): the Render
# Result holds the pass's empty render until the next render; the handlers any render runs run (q2, the same list as
# a Cycles render: depsgraph_update_pre / post, render_init, render_pre, frame_change_pre / post once per view layer
# on its render depsgraph, render_post, render_complete, then frame_change_pre / post on the viewport depsgraph, which
# re-evaluates the frame's animation); setting the engine frees Cycles' persistent data (use_persistent_data: the next
# Cycles render syncs the scene again, 1.53 s instead of 0.019 s on a 393K-face mesh: q1). None of this happens when
# the pass does not run.
# No scene camera (the pilot calls camera.exposure before camera.set, so a head's first shot meters with none; fix6's
# head-loaded run): a render needs one (a failed render operator ends background Blender with exit code 1: q1), so the
# pass renders with a stand-in camera made for it (RENDER_PASS_CAMERA: a camera object linked to no collection, set as
# scene.camera for the pass, then the scene camera set back to None and the object and its camera data removed,
# whatever happens; the render depsgraph does not hold it as an object, and nothing is left: probe q4; the handlers
# that run during the pass see it as the scene camera). What the render holds does not depend on the camera, except
# through geometry nodes that read the active camera (CAMERA_READER_NODES: probe q4, a light instancer selected by the
# camera's height: 98 lights with the camera above, none below or with the stand-in; q4b: Viewport Transform and an
# empty Camera Info read no scene camera in the render): with no scene camera, such a tree anywhere in the file
# (camera_readers) is 'cannot check'. With a camera, the pass reads the scene with the camera it has (as a render now
# would; a camera set later, as the pilot's camera.set, is a later change like any other). fix7 (3b): a
# driver that reads the scene camera (driver_reads) is 'cannot check' too while the scene has none, and a driver that
# reads what the pass sets for its run (render.engine, a RENDER_PASS_OFF switch) is 'cannot check' with or without a
# camera: the pass would read another scene than the render's. fix8 (review 7 item 4): a driver that reads the scene
# camera is 'cannot check' WITH a camera too (review 7, 2b: a camera at the check and moved before the render; the
# pilot calls camera.exposure before camera.set, so shots 2-5 were checked with the previous shot's camera). Geometry
# nodes that read the active camera stay 'cannot check' only with no camera: with one, the verdict holds for the camera
# at the check, so a caller sets the shot's camera BEFORE camera.exposure (the scene server does; the pilot's order did
# not, and its heads hold no camera reader: review 7 section 4). use_sequencer is turned off only when the scene has
# strips (with none, a render renders the scene; review 6, 3c: turning it off while a render_pre handler changed what
# renders crashed Blender), and with strips and a render-time handler this module does not own, the pass does not run.
# 'cannot check' (refused) where the pass cannot see: no scene camera while geometry nodes read the active camera,
# drivers that read the scene camera (fix8: with or without one; fix8 round 2: or a variable on a camera object or
# camera data), drivers that read the pass's own settings, Python that runs at render time (fix8 round 2, review 8
# M1: a render-time handler this module does not know, a driver that is not a simple expression: either can tell a
# Cycles render from the pass's engine and from the viewport's depsgraph mode, so neither path reads what the render
# holds), sequencer strips with a foreign render-time handler, no view layer
# enabled for rendering, inside a render (counted by this module's persistent render_init / render_complete /
# render_cancel handlers, _RENDERS: a render inside a render is unsafe, q1; fix7: put back in order at the start of
# each check, so a handler added since import runs inside the count; not from inside a handler, where Blender is
# walking a handler list), the operator failed, a view layer not reported or not in RENDER mode, an error reading one;
# and, in either path, a shader the walk cannot read (CANNOT_CHECK).
RENDER_PASS = 'auto'
RENDER_PASS_MODES = ('auto', 'always')
RENDER_PASS_ENGINE = 'MH_ENV_RENDER_MODE'
RENDER_PASS_OFF = ('use_compositing', 'use_sequencer', 'use_single_layer', 'use_border', 'use_multiview')
RENDER_PASS_CAMERA = PREFIX + 'render_pass_camera'     # the stand-in camera's name (object and camera data)
CAMERA_READER_NODES = frozenset(('GeometryNodeInputActiveCamera',))
_RENDERS = {'depth': 0}                 # renders running: render_init .. render_complete / render_cancel
_PASS = {'seen': None}                  # the running pass's reads, by view layer name


def _not_plain(ob):
    """fix6: why the render may evaluate ob's materials or instances otherwise than the viewport walk reads them (str),
    or None (plain): a modifier that is not deform-only (DEFORM_ONLY_MODIFIERS), whatever its switches and levels; a
    particle system; vertex or face instancing. A collection instance is walked as set (plain)."""
    for m in ob.modifiers:
        if m.type not in DEFORM_ONLY_MODIFIERS:
            return f'modifier {m.name!r} ({m.type})'
    ps = getattr(ob, 'particle_systems', None)
    if ps is not None and len(ps):
        return f'particle system {ps[0].name!r}'
    if ob.instance_type not in ('NONE', 'COLLECTION'):
        return f'{ob.instance_type} instancing'
    return None


@bpy.app.handlers.persistent
def _mh_env_render_started(*_args):
    _RENDERS['depth'] += 1


@bpy.app.handlers.persistent
def _mh_env_render_ended(*_args):
    _RENDERS['depth'] = max(0, _RENDERS['depth'] - 1)


OWN_HANDLERS = ('_mh_env_render_started', '_mh_env_render_ended')


def _track_renders():
    """fix6: one handler of this module per event (a reload replaces its own): render_init first in its list (a handler
    after it sees the render counted), render_complete and render_cancel last. fix7 (open item): called at
    import and at the start of each light check (scene_lights_check) outside a render and outside a handler
    (_called_from_handler), so a handler added since (on the heads, the DNA extension's post_render) runs while the
    render still counts; a list already in order is left untouched."""
    for event, fn, first in (('render_init', _mh_env_render_started, True),
                             ('render_complete', _mh_env_render_ended, False),
                             ('render_cancel', _mh_env_render_ended, False)):
        hl = getattr(bpy.app.handlers, event)
        own = [f for f in hl if getattr(f, '__module__', None) == __name__ and getattr(f, '__name__', None) in OWN_HANDLERS]
        if len(own) == 1 and own[0] is fn and hl[0 if first else -1] is fn:
            continue
        for f in own:
            hl.remove(f)
        if first:
            hl.insert(0, fn)
        else:
            hl.append(fn)


_track_renders()


def _handler_code(f):
    """The code object a handler list entry runs (a function's, a bound method's, a functools.partial's), or None."""
    for _ in range(4):
        c = getattr(f, '__code__', None)
        if c is not None:
            return c
        f = getattr(f, '__func__', None) or getattr(f, 'func', None)
        if f is None:
            return None
    return None


def _called_from_handler():
    """fix7: whether this call runs inside a function of a bpy.app.handlers list (its code is on the Python stack).
    Blender walks a handler list by index while it calls the handlers, so a list reordered then makes it skip a handler
    or call one twice (fix7 test no_reorder_inside_a_handler: a counter moved behind a later handler during
    render_complete skips that handler; one moved in front during render_init calls the handler before it twice and
    leaves the render uncounted). The light check does not reorder the lists then."""
    codes = set()
    fr = sys._getframe(1)
    while fr is not None:
        codes.add(fr.f_code)
        fr = fr.f_back
    for name in dir(bpy.app.handlers):
        hl = getattr(bpy.app.handlers, name, None)
        if isinstance(hl, list) and any(_handler_code(f) in codes for f in hl):
            return True
    return False


# fix7 (3a): Python that runs at render time can change the scene for the render alone (review 6:
# a render_pre handler that shows a light hidden from render, accepted while lit). 'auto' reads through the pass when one
# of these events holds a handler this module does not know. Known: its own render counters, and the MetaHuman DNA
# extension's pre_render (2b: on every head; matched by module path suffix and name).
RENDER_TIME_EVENTS = ('render_init', 'render_pre', 'frame_change_pre', 'frame_change_post', 'depsgraph_update_pre',
                      'depsgraph_update_post')
KNOWN_RENDER_HANDLERS = (('character_dna_pro.utilities.misc', 'pre_render'),)


def _handler_name(f):
    name = getattr(f, '__qualname__', None) or getattr(f, '__name__', None) or repr(f)
    return f"{getattr(f, '__module__', None)}.{name}"


def _own_handler(f):
    return getattr(f, '__module__', None) == __name__ and getattr(f, '__name__', None) in OWN_HANDLERS


def _known_handler(f):
    mod, name = getattr(f, '__module__', None) or '', getattr(f, '__name__', None)
    return _own_handler(f) or any(name == n and (mod == m or mod.endswith('.' + m)) for m, n in KNOWN_RENDER_HANDLERS)


def unknown_render_handlers():
    """fix7: the handlers on RENDER_TIME_EVENTS this module does not know (_known_handler), as 'event: module.name'."""
    return [f'{ev}: {_handler_name(f)}' for ev in RENDER_TIME_EVENTS for f in getattr(bpy.app.handlers, ev, ())
            if not _known_handler(f)]


def _foreign_render_handlers():
    """fix7: the handlers on RENDER_TIME_EVENTS that are not this module's own (the DNA extension's included)."""
    return [f'{ev}: {_handler_name(f)}' for ev in RENDER_TIME_EVENTS for f in getattr(bpy.app.handlers, ev, ())
            if not _own_handler(f)]


# fix7 (3a): keys, drivers and NLA strips the viewport walk misread (review 6: a key on a
# viewport-hidden emitter, a driver the viewport never evaluates, a render-mode Python driver, a constant driver read
# before its first evaluation: lit, accepted). 'auto' reads through the pass when any F-curve, driver or NLA strip in
# the file writes what the walk reads (_writes_walk_value). Blender 5.2.3's actions are layered (no Action.fcurves):
# layers, strips, channelbags (one per slot), F-curves; every channelbag of an action is read, whichever slot an ID
# uses. Every ID in the file is read, used by a scene or not (an unused one cannot change the render: a pass for
# nothing, never a miss). Paths that cross IDs do not exist (Blender refuses them: fix7 probe r2), so an F-curve
# writes its own ID; an embedded node tree (a material's, a world's, a light's) has its own animation data.
# fix8 (review 7 item 1): the rest of what the walk reads. A node group's active Group Output (_shader_from's GROUP
# branch picks it; NodeGroupOutput.is_active_output is animatable in 5.2.3, review 7 probe7_api: two lit rows accepted)
# and Cycles' shading_system (the walk's osl: whether script nodes run; animatable too). is_active_output / target
# count on ANY node that has the property, not only OUTPUT_NODE_TYPES.
WALK_PROPS = frozenset(('hide_render', 'instance_type', 'use', 'is_muted', 'default_value', 'is_active_output',
                        'target', 'shading_system'))
OUTPUT_NODE_TYPES = ('OUTPUT_MATERIAL', 'OUTPUT_WORLD', 'OUTPUT_LIGHT')
_PATH_TAIL = re.compile(r'^(?:(.*)\.)?([A-Za-z_][A-Za-z0-9_]*)$')
_ANIM_COLLECTIONS = None


def _writes_walk_value(idb, path):
    """fix7: what the F-curve or driver at `path` of the ID idb writes that the viewport walk reads (str), or None: an
    object's hide_render or instance_type, a view layer's use, a node link's is_muted, an input of an emitting node
    (EMITTING_NODES) or of a Mix Shader, an output node's active flag or target. A path that does not resolve
    writes nothing. fix8 (review 7 item 1): the active flag or target of ANY node that has one (a Group Output's), and
    a scene's cycles.shading_system (OSL)."""
    m = _PATH_TAIL.match(path or '')
    if m is None or m.group(2) not in WALK_PROPS:
        return None
    head, prop = m.group(1), m.group(2)
    if prop == 'shading_system':                 # fix8 (review 7 item 1): Cycles' OSL switch, read by the walk (osl)
        return 'Cycles shading_system (OSL)' if isinstance(idb, bpy.types.Scene) and head == 'cycles' else None
    try:
        owner = idb.path_resolve(head) if head else idb
    except Exception:  # noqa: BLE001 (a path that does not resolve animates nothing)
        return None
    if prop in ('hide_render', 'instance_type'):
        return f'object {prop}' if isinstance(owner, bpy.types.Object) else None
    if prop == 'use':
        return 'view layer use' if isinstance(owner, bpy.types.ViewLayer) else None
    if prop == 'is_muted':
        return 'node link is_muted' if isinstance(owner, bpy.types.NodeLink) else None
    if prop == 'default_value':
        nd = getattr(owner, 'node', None) if isinstance(owner, bpy.types.NodeSocket) and not owner.is_output else None
        if nd is not None and (nd.type in EMITTING_NODES or nd.type == 'MIX_SHADER'):
            return f'{nd.type} input {owner.name!r}'
        return None
    if isinstance(owner, bpy.types.Node) and (owner.type in OUTPUT_NODE_TYPES or prop in owner.bl_rna.properties):
        return f'output node {prop}' if owner.type in OUTPUT_NODE_TYPES else f'{owner.type} node {prop}'   # fix8
    return None


def _anim_collections():
    """(bpy.data collection name, its IDs hold animation data, they embed a node tree), for every collection whose ID
    type has either (read once from bpy.data's RNA)."""
    global _ANIM_COLLECTIONS
    if _ANIM_COLLECTIONS is None:
        out = []
        for p in bpy.data.bl_rna.properties:
            ft = getattr(p, 'fixed_type', None) if p.type == 'COLLECTION' else None
            if ft is None:
                continue
            props = ft.properties
            ad = 'animation_data' in props
            nt = 'node_tree' in props and not getattr(props['node_tree'], 'is_deprecated', False)
            if ad or nt:
                out.append((p.identifier, ad, nt))
        _ANIM_COLLECTIONS = tuple(out)
    return _ANIM_COLLECTIONS


def _animated_ids():
    """(owner ID, the ID holding the animation data: the owner or its embedded node tree, its animation data) for
    every ID in the file with animation data."""
    for name, has_ad, has_nt in _anim_collections():
        for idb in getattr(bpy.data, name, ()):
            if has_ad:
                ad = getattr(idb, 'animation_data', None)
                if ad is not None:
                    yield idb, idb, ad
            if has_nt:
                nt = getattr(idb, 'node_tree', None)
                if nt is not None and getattr(nt, 'is_embedded_data', False):
                    ad = getattr(nt, 'animation_data', None)
                    if ad is not None:
                        yield idb, nt, ad


def _action_fcurves(action):
    """The F-curves of an action: Blender 5's layers, strips, channelbags (all of them), F-curves."""
    for layer in getattr(action, 'layers', ()):
        for strip in layer.strips:
            for cb in getattr(strip, 'channelbags', ()):
                yield from cb.fcurves
    yield from getattr(action, 'fcurves', ())         # an older Blender's action (5.2.3 has no Action.fcurves)


def _nla_actions(ad):
    """The actions of every NLA strip (meta strips walked), muted or not."""
    todo = [s for tr in ad.nla_tracks for s in tr.strips]
    while todo:
        s = todo.pop()
        if getattr(s, 'action', None) is not None:
            yield s.action
        todo.extend(getattr(s, 'strips', ()))


def animation_writes():
    """fix7 (3a): the drivers, keys (an ID's action) and NLA strips anywhere in the file that
    write what the viewport walk reads (_writes_walk_value), as "<ID type> '<name>'[ node tree]: <path> (<driver |
    action 'name' | NLA strip action 'name'>)", sorted. Muted ones count too."""
    out = set()
    for owner, holder, ad in _animated_ids():
        label = f'{type(owner).__name__} {owner.name_full!r}' + (' node tree' if holder is not owner else '')
        sources = [('driver', fc) for fc in ad.drivers]
        if ad.action is not None:
            sources += [(f'action {ad.action.name_full!r}', fc) for fc in _action_fcurves(ad.action)]
        for act in _nla_actions(ad):
            sources += [(f'NLA strip action {act.name_full!r}', fc) for fc in _action_fcurves(act)]
        for kind, fc in sources:
            if _writes_walk_value(holder, fc.data_path):
                out.add(f'{label}: {fc.data_path} ({kind})')
    return sorted(out)


# fix7 (3b): drivers that read what the render-mode pass sets for its run. The pass renders with
# its own engine and its switches off (RENDER_PASS_OFF), and with no scene camera with a stand-in at the origin; a
# driver that reads one of these reads another value in the pass than in the render (review 6: a strength driven by
# render.use_compositing, by render.engine, by the scene camera's position; lit, accepted).
def _reads_pass_setting(path):
    """'switch' (render.engine or a RENDER_PASS_OFF switch), 'camera' (the scene camera) or None, for a data path read
    from a scene."""
    p = (path or '').replace(' ', '')
    if p.startswith('render.'):
        key = re.split(r'[.\[]', p[len('render.'):], maxsplit=1)[0]
        return 'switch' if key == 'engine' or key in RENDER_PASS_OFF else None
    if p == 'camera' or p.startswith(('camera.', 'camera[')):
        return 'camera'
    return None


def python_drivers():
    """fix8 round 2 (review 8 M1): the drivers anywhere in the file that run Python: SCRIPTED and not a simple
    expression (driver.is_simple_expression: Blender evaluates a simple expression itself, from the driver's variables
    only; any other expression runs Python, which can read the depsgraph's mode, the engine or anything else, and so
    tell a Cycles render apart from the render-mode pass (another engine) and from the viewport). Muted ones count
    too; a driver whose simplicity cannot be read counts (fail closed). As "<ID type> '<name>'[ node tree]: <path>",
    sorted."""
    out = set()
    for owner, holder, ad in _animated_ids():
        label = f'{type(owner).__name__} {owner.name_full!r}' + (' node tree' if holder is not owner else '')
        for fc in ad.drivers:
            d = fc.driver
            if d.type == 'SCRIPTED' and getattr(d, 'is_simple_expression', False) is not True:
                out.add(f'{label}: {fc.data_path}')
    return sorted(out)


def _camera_target(t):
    """fix8 round 2 (review 8 M2): 'camera object' / 'camera data' when a driver variable's target is one, else None."""
    tid = getattr(t, 'id', None)
    if tid is None:
        return None
    if isinstance(tid, bpy.types.Object) and tid.type == 'CAMERA':
        return 'camera object'
    if isinstance(tid, bpy.types.Camera):
        return 'camera data'
    return None


# fix8 SHOULD 1 (the final check of fix 8 round 2: three forms measured lit in a Cycles render and accepted, auto and
# forced): a driver reaches what the pass sets for its run, or a camera, through a longer data path (another scene's
# background_set.render.engine; objects["<camera>"].location[1] on the scene) or through a transform its target
# follows (an empty parented to the camera). driver_reads resolves each variable's path one prefix at a time and walks
# the parents and constraints of every object on the way (_indirect_reads).
def _path_cuts(path):
    """fix8 SHOULD 1: (prefix, rest of the path) for every prefix of a driver variable's data path that ends before a
    '.' or a '[', then the whole path (rest ''). A superset of the prefixes that end outside a quoted key: one that ends
    inside a key does not resolve and is skipped."""
    p = path or ''
    return [(p[:i], p[i + 1:] if p[i] == '.' else p[i:]) for i in range(1, len(p)) if p[i] in '.['] + \
        ([(p, '')] if p else [])


def _constraint_objects(c):
    """fix8 SHOULD 1 (b): every object a constraint points at (its target, pole target, camera, depth object, custom
    space: any Object pointer it has), and the targets of a constraint that holds a list of them (Armature)."""
    out = []
    for p in c.bl_rna.properties:
        if p.type == 'POINTER':
            x = getattr(c, p.identifier, None)
            out += [x] if isinstance(x, bpy.types.Object) else []
        elif p.type == 'COLLECTION':
            out += [x for x in (getattr(it, 'target', None) for it in getattr(c, p.identifier, ()))
                    if isinstance(x, bpy.types.Object)]
    return out


def _follows_camera(ob):
    """fix8 SHOULD 1 (b): the first camera object whose transform `ob`'s follows through its parent chain or the objects
    its constraints point at, and theirs in turn (breadth first; muted constraints count): (the camera, the object
    whose parent or constraint it is, 'parent' or "constraint '<name>'"), or None. Not walked: a bone's own parent and
    constraints (a Transform Channel variable on a bone, an object parented to a bone)."""
    seen, todo = {ob.as_pointer()}, [ob]
    while todo:
        o = todo.pop(0)
        nxt = [(o.parent, 'parent')] if o.parent is not None else []
        for c in o.constraints:
            nxt += [(x, f'constraint {c.name!r}') for x in _constraint_objects(c)]
        for x, how in nxt:
            if x.type == 'CAMERA':
                return x, o, how
            if x.as_pointer() not in seen:
                seen.add(x.as_pointer())
                todo.append(x)
    return None


def _indirect_reads(scene, v, t):
    """fix8 SHOULD 1: what a driver variable's target reads of the pass's settings or of a camera beyond the direct
    forms driver_reads names itself (the checked scene's path read by _reads_pass_setting; a camera object or camera data
    as the target): (kind, text) or None. (a) The data path of a Single Property target, from its ID, and of a Context
    Property, from `scene` (the active scene) or from each of its view layers (the active view layer), resolved one
    prefix at a time (_path_cuts; a prefix that does not resolve is skipped): a prefix that resolves to `scene` reads
    _reads_pass_setting of the rest of the path; one that resolves to a camera object or camera data reads the camera.
    (b) An object on the way (the target of any variable type, or an object a prefix resolves to) whose transform
    follows a camera (_follows_camera) reads the camera. The first read along the path is named; a direct form at the
    target itself ends the search (driver_reads names it). Not resolved: a path through a depsgraph's evaluated scene."""
    if v.type == 'CONTEXT_PROP':
        roots = [(scene, 'the active scene')] if t.context_property == 'ACTIVE_SCENE' else []
        if t.context_property == 'ACTIVE_VIEW_LAYER':
            roots = [(x, f'the active view layer {x.name!r}') for x in scene.view_layers]
    else:
        roots = [(t.id, f'{type(t.id).__name__} {t.id.name_full!r}')] if t.id is not None else []
    path = t.data_path if v.type in ('SINGLE_PROP', 'CONTEXT_PROP') else ''
    for root, name in roots:
        for prefix, rest in [('', path)] + _path_cuts(path):
            try:
                x = root.path_resolve(prefix) if prefix else root
            except ValueError:                       # it does not resolve (a cut inside a quoted key, a bad path)
                continue
            if isinstance(x, bpy.types.Scene) and x == scene:
                k = _reads_pass_setting(rest)
                if k:
                    return (k, f'reads {rest} of the checked scene through {name} {prefix}') if prefix else None
            elif isinstance(x, bpy.types.Camera):
                return ('camera', f'reads the camera data {x.name_full!r} through {name} {prefix}') if prefix else None
            elif isinstance(x, bpy.types.Object):
                if x.type == 'CAMERA':
                    return ('camera', f'reads the camera object {x.name_full!r} through {name} {prefix}') if prefix \
                        else None
                f = _follows_camera(x)
                if f:
                    return 'camera', (f'reads {x.name_full!r}, which follows the camera object {f[0].name_full!r} '
                                      f'({f[1].name_full!r} {f[2]})' + (f' through {name} {prefix}' if prefix else ''))
    return None


def driver_reads(scene):
    """fix7: the drivers anywhere in the file whose variables read what the render-mode pass sets for its run, from
    `scene` (a Single Property variable on it) or from the active scene (a Context Property variable): {'switch': [...],
    'camera': [...]}, each "<ID type> '<name>': <driven path> reads <path>", sorted. fix8: matched by the variable's
    path, never by the value it reads (a driver reads Cycles' render.engine as 2.0 until the session reloads factory
    settings after this module registered its pass engine, and as 3.0 after that: review 7 section 6). It reads driver
    VARIABLES only: a driver-namespace function can read the engine without one (review 7 item 2: the walk beside the
    pass, _walk_also, covers it where the pass runs only for animation or handlers). fix8 round 2 (review 8 M2): every
    variable of every type (Single Property, Transform Channel, Distance, Rotational Difference, Context Property)
    whose target is a camera object or camera data reads the camera too ('camera'): such a driver reads the camera
    wherever it stands at the check, not where the shot's camera will stand. (Review 8 M1: a driver that runs Python
    is refused by the pass whatever it reads, python_drivers.) fix8 SHOULD 1: and every target that reaches the checked
    scene's pass settings or a camera through a longer data path or a transform it follows (_indirect_reads: "<ID
    type> '<name>': <driven path> reads ... through ..." or "... which follows the camera object ...")."""
    out = {'switch': set(), 'camera': set()}
    for owner, holder, ad in _animated_ids():
        label = f'{type(owner).__name__} {owner.name_full!r}' + (' node tree' if holder is not owner else '')
        for fc in ad.drivers:
            for v in fc.driver.variables:
                for t_ in v.targets:                 # fix8 r2 (review 8 M2): a camera object or data, any variable type
                    cam_ = _camera_target(t_)
                    if cam_:
                        out['camera'].add(f'{label}: {fc.data_path} reads the {cam_} {t_.id.name_full!r} ({v.type})')
                    ind = _indirect_reads(scene, v, t_)  # fix8 SHOULD 1: through a data path or a followed transform
                    if ind:
                        out[ind[0]].add(f'{label}: {fc.data_path} {ind[1]} ({v.type})')
                t = v.targets[0] if len(v.targets) else None
                if t is None:
                    continue
                if v.type == 'SINGLE_PROP':
                    if t.id_type != 'SCENE' or t.id is None or t.id != scene:
                        continue
                elif v.type != 'CONTEXT_PROP' or t.context_property != 'ACTIVE_SCENE':
                    continue
                kind = _reads_pass_setting(t.data_path)
                if kind:
                    out[kind].add(f'{label}: {fc.data_path} reads {t.data_path}')
    return {k: sorted(v) for k, v in out.items()}


def _has_strips(scene):
    """fix7: whether the scene's sequencer holds strips (a render with use_sequencer renders them instead of the scene)."""
    se = getattr(scene, 'sequence_editor', None)
    if se is None:
        return False
    strips = getattr(se, 'strips_all', None)
    if strips is None:
        strips = getattr(se, 'sequences_all', ())
    return len(strips) > 0


def render_running():
    """fix6: why a render is running now (str), or None: this module's pass; a render between its render_init and its
    render_complete / render_cancel (_RENDERS); a render job (bpy.app.is_job_running: interactive renders; a background
    render is no job, probe q1)."""
    if _PASS['seen'] is not None:
        return 'a render is running (the render-mode pass itself)'
    if _RENDERS['depth'] > 0:
        return 'a render is running (between its render_init and its render_complete)'
    try:
        if bpy.app.is_job_running('RENDER'):
            return 'a render is running (a render job)'
    except (AttributeError, TypeError, ValueError):
        pass
    return None


def _osl_on(scene, depsgraph=None):
    """fix8 (review 7 item 1): whether Cycles' OSL is on for a render: the scene's shading_system as stored, or as the
    depsgraph evaluated it (Depsgraph.scene is the ORIGINAL scene; a key or driver on cycles.shading_system shows only
    in scene_eval). On in either counts as on (fail closed: script nodes are then read as running)."""
    on = bool(getattr(getattr(scene, 'cycles', None), 'shading_system', False))
    ev = getattr(depsgraph, 'scene_eval', None) if depsgraph is not None else None
    return on or bool(getattr(getattr(ev, 'cycles', None), 'shading_system', False))


def _read_render_depsgraph(dg):
    """fix6: what a render depsgraph holds that emits, read inside the pass's RenderEngine.render: the LIGHT objects
    (their originals' names; instances not included), the lights among the instances (collection, vertex, face,
    particle, geometry nodes: whatever the render instances), and, for every other object and instance, the first of
    its materials as the render evaluated them that emits (material_emits: a geometry nodes Set Material, a Boolean's
    transferred material, render-only modifiers and levels count) or cannot be read (CANNOT_CHECK); the mode and the
    counts."""
    sc = dg.scene
    osl = _osl_on(sc, dg)                        # fix8 (review 7 item 1): as the render evaluated it, or as stored
    lights, inst_lights, emissive, unverifiable = set(), set(), set(), set()
    cache = {}
    n = n_inst = 0
    for inst in dg.object_instances:
        n += 1
        ob = inst.object
        if inst.is_instance:
            n_inst += 1
            x, p = inst.instance_object, inst.parent
            src = (getattr(x, 'original', None) or x) if x is not None else ob
            par = (getattr(p, 'original', None) or p) if p is not None else None
            label = f'{src.name!r} (instanced by {getattr(par, "name", None)!r})'
        else:
            label = repr((getattr(ob, 'original', None) or ob).name)
        if ob.type == 'LIGHT':
            if inst.is_instance:
                inst_lights.add(label)
            else:
                lights.add((getattr(ob, 'original', None) or ob).name)
            continue
        for m in _materials(ob):
            k = m.as_pointer()
            if k not in cache:
                cache[k] = material_emits(m, osl)
            if cache[k]:
                (unverifiable if cache[k].startswith(CANNOT_CHECK) else emissive).add(f'{label}: {cache[k]}')
                break
    return {'mode': dg.mode, 'lights': sorted(lights), 'instanced_lights': sorted(inst_lights),
            'emissive': sorted(emissive), 'unverifiable': sorted(unverifiable), 'objects': n - n_inst,
            'instances': n_inst}


class _RenderModeEngine(bpy.types.RenderEngine):
    """fix6: the render-mode pass's engine. Renders nothing; during a pass (run_render_pass) it records what each view
    layer's render depsgraph holds (_read_render_depsgraph)."""
    bl_idname = RENDER_PASS_ENGINE
    bl_label = 'mh_env light check (renders nothing)'
    bl_use_preview = False

    def render(self, depsgraph):
        seen = _PASS['seen']
        if seen is None:                     # chosen as a scene's engine by hand: renders nothing
            return
        name = depsgraph.view_layer.name
        try:
            seen[name] = _read_render_depsgraph(depsgraph)
        except Exception as ex:  # noqa: BLE001 (any error leaves that view layer unread: 'cannot check')
            seen[name] = {'error': f'{type(ex).__name__}: {ex}'}


def camera_readers():
    """fix6: the geometry nodes trees in use that read the active camera (a CAMERA_READER_NODES node in the tree; a
    group inside a tree is a tree of its own here), as "'tree': 'node'", sorted. Any tree in the file, not only the
    scene's: an object outside the scene can reach the render (Object Info, a collection instance)."""
    out = []
    for g in bpy.data.node_groups:
        if g.bl_idname != 'GeometryNodeTree' or g.users - int(g.use_fake_user) <= 0:
            continue
        for n in g.nodes:
            if n.bl_idname in CAMERA_READER_NODES:
                out.append(f'{g.name!r}: {n.name!r}')
                break
    return sorted(out)


def run_render_pass(scene):
    """fix6: the render-mode pass over scene, once for every view layer enabled for rendering (see the note above
    RENDER_PASS): {'layers': {view layer name: _read_render_depsgraph's answer, or {'error': ...}}, 's': seconds}, with
    'cannot': why, when it cannot run (no view layer enabled, inside a render, no scene camera while geometry nodes
    read the active camera: nothing is rendered) or failed. With no scene camera it renders with a stand-in camera
    (RENDER_PASS_CAMERA), removed after. The render switches it changes and the scene camera are set back in every
    case. fix7: it does not run either when drivers read what it sets for its run (driver_reads: render.engine or a
    RENDER_PASS_OFF switch; with no scene camera, the scene camera), or when the scene has sequencer strips and a
    render-time handler this module does not own; use_sequencer is turned off only when the scene has strips. fix8
    (review 7 item 4): drivers that read the scene camera stop it with a scene camera too, with one text either way.
    fix8 round 2: a driver variable on a camera object or camera data stops it too (M2); and it does not
    run when a render-time handler this module does not know is installed or a driver runs Python (M1)."""
    if not any(v.use for v in scene.view_layers):
        return {'cannot': 'no view layer is enabled for rendering, so the render-mode pass cannot render one'}
    busy = render_running()
    if busy:
        return {'cannot': f'{busy}: the render-mode pass cannot run inside a render'}
    # fix7: drivers that read what the pass sets for its run (before the camera rules: the same answer with or without
    # a scene camera)
    reads = driver_reads(scene)
    if reads['switch']:
        return {'cannot': f'drivers read what the render-mode pass changes for its run ({"; ".join(reads["switch"][:6])}'
                          f'): it renders with its own engine and with {", ".join(RENDER_PASS_OFF)} off, so it would '
                          'read another scene than the render'}
    # fix8 (review 7 item 4): drivers that read the scene camera, with a camera or without one (the same answer)
    if reads['camera']:
        return {'cannot': f'drivers read the scene camera or a camera ({"; ".join(reads["camera"][:6])}), so what the '
                          'render holds depends on the camera that renders it, which may not be the scene camera at the '
                          'check (a camera set or moved later, or a stand-in): the render-mode pass cannot read it'}
    # fix8 round 2 (review 8 M1): Python that runs at render time can tell a Cycles render apart from this pass (another
    # engine) and from the viewport (another depsgraph mode), so neither reads what the render holds: a render-time
    # handler this module does not know, or a driver that runs Python (not a simple expression)
    handlers = unknown_render_handlers()
    if handlers:
        return {'cannot': f'render-time handlers this module does not know run Python at render time '
                          f'({", ".join(handlers[:6])}): they can tell a Cycles render from the render-mode pass and '
                          'from the viewport, so neither can read what the render holds'}
    py_drivers = python_drivers()
    if py_drivers:
        return {'cannot': f'Python drivers (not simple expressions) run Python at render time '
                          f'({"; ".join(py_drivers[:6])}): they can tell a Cycles render from the render-mode pass and '
                          'from the viewport, so neither can read what the render holds'}
    strips = _has_strips(scene)
    if strips and scene.render.use_sequencer:
        foreign = _foreign_render_handlers()
        if foreign:
            return {'cannot': 'the scene has sequencer strips and render-time handlers this module does not own '
                              f'({", ".join(foreign[:6])}): turning the sequencer off for the render-mode pass while '
                              'such a handler changes the scene crashed Blender (review 6, 3c), so the pass does not run'}
    cam0 = scene.camera
    if cam0 is None:
        readers = camera_readers()
        if readers:
            return {'cannot': 'the scene has no camera yet and geometry nodes read the active camera '
                              f'({", ".join(readers[:6])}), so what the render holds depends on the camera that renders '
                              'it: the render-mode pass cannot read it with a stand-in camera'}
    r = scene.render
    keep = [(k, getattr(r, k)) for k in ('engine',) + RENDER_PASS_OFF]
    seen, err = {}, None
    stand_in = stand_in_data = None
    t0 = time.perf_counter()
    try:
        if cam0 is None:                     # a stand-in camera for the pass (linked to no collection)
            stand_in_data = bpy.data.cameras.new(RENDER_PASS_CAMERA)
            stand_in = bpy.data.objects.new(RENDER_PASS_CAMERA, stand_in_data)
            scene.camera = stand_in
        if not getattr(_RenderModeEngine, 'is_registered', False):
            bpy.utils.register_class(_RenderModeEngine)
        _PASS['seen'] = seen
        r.engine = RENDER_PASS_ENGINE
        for k in RENDER_PASS_OFF:
            if k == 'use_sequencer' and not strips:
                continue                     # fix7: no strips, a render renders the scene: left as it is (3c)
            if getattr(r, k):
                setattr(r, k, False)
        bpy.ops.render.render(scene=scene.name)
    except Exception as ex:  # noqa: BLE001 (the operator's error, or a switch that cannot be set: 'cannot check')
        err = f'{type(ex).__name__}: {ex}'
    finally:
        _PASS['seen'] = None
        for k, v in keep:
            if getattr(r, k) != v:
                setattr(r, k, v)
        if scene.camera != cam0:
            scene.camera = cam0
        if stand_in is not None:
            bpy.data.objects.remove(stand_in)
        if stand_in_data is not None:
            bpy.data.cameras.remove(stand_in_data)
    out = {'layers': seen, 's': round(time.perf_counter() - t0, 4)}
    if err is not None:
        out['cannot'] = f'the render-mode pass failed: {err[:300]}'
    return out


def _collection_instances(R):
    """The collection instances the objects R render (fix3's walk): (members: every object met, rendered: those that
    render (the instancer renders; the instanced collection, any collection between and the object are not
    hide_render), via: {rendered object: its top instancer}), at most INSTANCE_LEVELS_RENDERED instancers deep."""
    members, rendered, via = set(), set(), {}

    def walk_c(c, visible, top, level):
        vis = visible and not c.hide_render
        for o in c.objects:
            members.add(o)
            ovis = vis and not o.hide_render
            if ovis:
                rendered.add(o)
                via.setdefault(o, top)
            if o.instance_type == 'COLLECTION' and o.instance_collection is not None and \
                    level < INSTANCE_LEVELS_RENDERED:
                walk_c(o.instance_collection, ovis, top, level + 1)
        for ch in c.children:
            walk_c(ch, vis, top, level)
    for o in R:
        if o.instance_type == 'COLLECTION' and o.instance_collection is not None:
            walk_c(o.instance_collection, True, o, 1)
    return members, rendered, via


def render_pass_reasons(view_layer):
    """fix6: why RENDER_PASS 'auto' reads view_layer through the render-mode pass: each object the render holds
    (render-visible, or rendered through a collection instance) that is not plain (_not_plain), as "'name': why",
    sorted. fix7 (3a), for the whole file: each key, driver or NLA strip that writes what the walk reads
    (animation_writes, as 'animated: ...') and each render-time handler this module does not know
    (unknown_render_handlers, as 'render-time handler: ...'). [] = the viewport walk reads it: no object that is not
    plain, nothing animated that the walk reads, no unknown render-time Python (the values as set are then the
    render's; fix6's 'exactly' did not hold without this rule). fix8 round 2 (review 8 M1): each driver that runs
    Python (python_drivers, as 'python driver: ...'), whatever it writes, so that the pass, which refuses them, is
    asked: a Python driver on a value the walk does not read can still differ between the render and the viewport."""
    R = render_visible_objects(view_layer)
    out = []
    for o in sorted(R | _collection_instances(R)[1], key=lambda x: x.name):
        why = _not_plain(o)
        if why:
            out.append(f'{o.name!r}: {why}')
    out += [f'animated: {x}' for x in animation_writes()]
    out += [f'render-time handler: {x}' for x in unknown_render_handlers()]
    out += [f'python driver: {x}' for x in python_drivers()]       # fix8 r2 (review 8 M1): the pass refuses them
    return out


def render_visible_objects(view_layer):
    """The objects a render of view_layer holds (originals; instances not included): those in a collection the view
    layer renders (its layer collection not excluded, the collection and every parent not hide_render) and not
    hide_render themselves. Viewport hiding, holdout and indirect-only hide nothing from the render."""
    out = set()

    def walk(lc):
        if lc.exclude or lc.collection.hide_render:
            return
        for o in lc.collection.objects:
            if not o.hide_render:
                out.add(o)
        for ch in lc.children:
            walk(ch)
    walk(view_layer.layer_collection)
    return out


def _viewport_walk(view_layer, R):
    """fix3 / fix4's walk (what fix6 reads a plain scene with): the render-visible lights; collection instances walked
    as set (members that render: lights, materials); the view layer's evaluated depsgraph for every other kind of
    instance (an instancer that renders), and the render-visible objects' evaluated materials. view_layer is updated."""
    lights = sorted(o.name for o in R if o.type == 'LIGHT')
    inst_lights, emissive, unverifiable = [], [], []
    cache = {}
    osl = _osl_on(view_layer.id_data, view_layer.depsgraph)     # fix8: as stored, or as the viewport evaluated it

    def check_materials(ob, label):
        for m in _materials(ob):
            k = m.as_pointer()
            if k not in cache:
                cache[k] = material_emits(m, osl)
            if cache[k]:
                (unverifiable if cache[k].startswith(CANNOT_CHECK) else emissive).append(f'{label}: {cache[k]}')
                return
    members, rendered, via = _collection_instances(R)
    for o in sorted(rendered, key=lambda x: x.name):
        if o.type == 'LIGHT':
            inst_lights.append(f'{o.name!r} (collection instance under {via[o].name!r})')
        check_materials(o, f'{o.name!r} (collection instance under {via[o].name!r})')
    # the evaluated depsgraph: every other kind of instance (none in a plain scene; read all the same). fix4:
    # ViewLayer.update builds the depsgraph of a layer never evaluated (a second view layer: fix3 failed there)
    view_layer.update()
    dg = view_layer.depsgraph
    evaluated = set()
    for inst in dg.object_instances:
        ob = inst.object
        if not inst.is_instance:
            evaluated.add(ob.original)
            continue
        p = inst.parent.original if inst.parent else None
        x = inst.instance_object.original if inst.instance_object else None
        if p is None or p not in R:
            continue                                   # the instancer does not render
        if x is not None and x in members and x not in rendered:
            continue                                   # hidden inside a collection instance (walked above)
        label = f'{(x or ob).name!r} (instanced by {p.name!r})'
        if ob.type == 'LIGHT' and (x is None or x not in rendered):
            inst_lights.append(label)
        check_materials(ob, label)
    for o in sorted(R, key=lambda x: x.name):
        if o.type != 'LIGHT':
            check_materials(o.evaluated_get(dg) if o in evaluated else o, repr(o.name))
    return {'lights': lights, 'instanced_lights': sorted(set(inst_lights)), 'emissive': sorted(set(emissive)),
            'unverifiable': sorted(set(unverifiable))}


def _from_render_pass(view_layer, R, rp):
    """fix6: render_emitters' answer for view_layer from a render-mode pass's result rp (run_render_pass); when the
    pass cannot read the view layer, its reason is the one 'unverifiable' entry (and the lights are the render-visible
    ones, for the check's lights message)."""
    lay = (rp.get('layers') or {}).get(view_layer.name)
    why = rp.get('cannot')
    if why is None:
        if lay is None:
            why = f'the render-mode pass did not report view layer {view_layer.name!r}'
        elif 'error' in lay:
            why = f'the render-mode pass could not read view layer {view_layer.name!r}: {lay["error"]}'
        elif lay.get('mode') != 'RENDER':
            why = f'the render-mode pass evaluated view layer {view_layer.name!r} in {lay.get("mode")!r} mode, not RENDER'
    if why is not None:
        return {'read': 'none', 'lights': sorted(o.name for o in R if o.type == 'LIGHT'), 'instanced_lights': [],
                'emissive': [], 'unverifiable': [why]}
    return {'read': 'render pass', 'lights': list(lay['lights']), 'instanced_lights': list(lay['instanced_lights']),
            'emissive': list(lay['emissive']), 'unverifiable': list(lay['unverifiable'])}


WALK_ALSO_REASONS = ('animated: ', 'render-time handler: ')


def _evaluate_viewport_now(scene):
    """fix8 (review 7 item 2): the scene's current frame evaluated again in the viewport before the walk beside the pass
    reads it. A render (the pass included) ends by evaluating the viewport's animation again with ITS settings (the
    pass: its engine, its switches off; fix6 probe q2), so a driver that reads them through a driver-namespace function
    keeps the pass's value until the next evaluation, and a walk after an earlier check's pass would read that value.
    Runs the frame_change handlers once more (as a frame_set by the user would). Not inside a render or a handler."""
    if render_running() is None and not _called_from_handler():
        scene.frame_set(scene.frame_current, subframe=scene.frame_subframe)


def _walk_also(rp):
    """fix8 (review 7 item 2): whether the viewport walk runs beside a render-mode pass: the pass ran (no 'cannot')
    and every reason it ran for is a key, driver or NLA strip that writes what the walk reads, or a render-time handler
    (WALK_ALSO_REASONS), none an object that is not plain (there the walk reads the viewport's evaluation, which may
    differ from the render's in either direction). In 'always' mode the same rule reads render_pass_reasons. fix8
    round 2 (review 8 M1): a render-time handler this module does not know, and a Python driver ('python driver: '
    reasons), stop the pass ('cannot'), so the walk runs beside it only for keys, NLA strips and simple-expression
    drivers; a handler reason left in WALK_ALSO_REASONS reads a walk that is never used."""
    if rp is None or rp.get('cannot'):
        return False
    reasons = rp.get('reasons') or []
    return bool(reasons) and all(str(x).startswith(WALK_ALSO_REASONS) for x in reasons)


def render_emitters(view_layer, render_pass=None, walk=None):
    """What a render of view_layer holds that emits light, for the light check: {'lights': names of the render-visible
    LIGHT objects (not instances), 'instanced_lights', 'emissive', 'unverifiable': descriptions; fix6: 'read' ('render
    pass', 'viewport walk', or 'none' when the pass cannot read the view layer), 'render_pass_for' (why the pass ran:
    render_pass_reasons, at most 6), 'render_pass_s'}.
    instanced_lights: lights that render through an instance (collection, vertex, face, particle, geometry nodes).
    emissive: an emissive material (material_emits) on an object or instance the render holds, or the view layer's
    material override. unverifiable: a material the walk cannot read (fix4: CANNOT_CHECK, OSL with Cycles' OSL on, node
    groups too deep); fix6: why the render-mode pass cannot read the view layer.
    fix6 (review 5 finding 1; the note above RENDER_PASS): read through the render-mode pass, as the RENDER evaluates
    the scene (_read_render_depsgraph), when RENDER_PASS is 'always', when render_pass_reasons(view_layer) names an
    object that is not plain, or when the caller gives a pass's result (render_pass: scene_lights_check runs the pass
    once for all its view layers); otherwise (a plain scene) the viewport walk of fix3 / fix4 (_viewport_walk;
    collection instances deeper than INSTANCE_LEVELS_RENDERED are not walked: Blender does not render them). fix5's
    viewport-gap refusals ('cannot check' for what the viewport evaluates otherwise) are gone: the pass reads what
    the render evaluates. The view layer's depsgraph is updated in both paths (the own-light state check reads it).
    fix8 (review 7 item 2): when the pass ran only for keys, drivers, NLA strips or render-time handlers (_walk_also),
    'walk' holds the viewport walk's answer as well (the same keys), and scene_lights_check refuses what either
    names. The walk is read BEFORE the pass (the pass evaluates drivers with its own engine, and the viewport keeps
    the values its last evaluation wrote): scene_lights_check hands it in (walk); without one, render_emitters reads
    it before the pass it runs itself, and after a pass handed in only when no walk was (a caller's own order)."""
    if RENDER_PASS not in RENDER_PASS_MODES:
        raise ValueError(f'env_prims.RENDER_PASS is {RENDER_PASS!r}, not one of {RENDER_PASS_MODES}')
    R = render_visible_objects(view_layer)
    if render_pass is None:
        reasons = render_pass_reasons(view_layer)
        if RENDER_PASS == 'always' or reasons:
            if walk is None and _walk_also({'reasons': reasons}):     # fix8: the walk before the pass
                _evaluate_viewport_now(view_layer.id_data)
                walk = _viewport_walk(view_layer, render_visible_objects(view_layer))
            render_pass = dict(run_render_pass(view_layer.id_data), reasons=reasons)
    if render_pass is None:
        out = _viewport_walk(view_layer, R)
        out.update(read='viewport walk', render_pass_for=[], render_pass_s=None)
    else:
        view_layer.update()
        out = _from_render_pass(view_layer, R, render_pass)
        out.update(render_pass_for=(render_pass.get('reasons') or [])[:6], render_pass_s=render_pass.get('s'))
        if _walk_also(render_pass):              # fix8 (review 7 item 2): the walk too; either refusing refuses
            out['walk'] = walk if walk is not None else _viewport_walk(view_layer, R)
    ov = view_layer.material_override
    if ov is not None:
        why = material_emits(ov, _osl_on(view_layer.id_data, view_layer.depsgraph))     # fix8: OSL as evaluated too
        if why:
            (out['unverifiable'] if why.startswith(CANNOT_CHECK) else out['emissive']).append(
                f'the view layer {view_layer.name!r} material override: {why}')
    return out


# ------------------------------------------------------------------------------------------------ the module's own lights
# fix5 (review 4 finding 6): the meter counts a light env.light set from its own numbers (state['lights']); a change
# made to that light afterwards (a ray visibility switched off, light linking, its energy, colour, size, place, ...)
# reached the render but not the meter (review 4: visible_diffuse off and a receiver collection rendered black, both
# accepted). env.light records the light's render state (light_state); the light check refuses a light whose state
# differs (light_state_changes), in metering and in replay. What the state holds: the light object's ray visibility,
# holdout and shadow catcher flags (LIGHT_OBJECT_STATE: the object's other properties do not change how a light
# renders, hide_render aside, which the check reads already); EVERY value property of the light data and of its Cycles
# settings (light.cycles), as Blender lists them (bl_rna: energy, colour, temperature, exposure, normalize, shape,
# sizes, spread, spot cone, sun angle, shadow, soft falloff, the EEVEE factors and shadow settings, portal, caustics,
# bounces, MIS, ...; pointers, collections, the datablock's own bookkeeping, deprecated properties and the viewport
# display LIGHT_DATA_NOT_RENDER aside), so none is missed by a list; light linking; the node tree; animation; the
# transform. Not the light data's name: another datablock with the same values renders the same.
LIGHT_OBJECT_STATE = ('visible_camera', 'visible_diffuse', 'visible_glossy', 'visible_transmission',
                      'visible_volume_scatter', 'visible_shadow', 'visible_raycast', 'is_holdout', 'is_shadow_catcher')
LIGHT_DATA_NOT_RENDER = ('show_cone',)                 # a spot light's cone drawn in the viewport
LIGHT_MATRIX_TOL = 1e-5               # metres / matrix entries: the transform env.light set, as Blender evaluates it
# Where the state is read: the light as set (the original object and data: what a render builds its own depsgraph
# from) AND, at check time, the light as the view layer's depsgraph evaluated it (drivers, parents, constraints). Both,
# because each misses something: a Python change to an add-on property (light.cycles.is_portal) does not tag the
# light, so the evaluated copy keeps the old value (fix5 probe p1: is_portal True on the light, False on its evaluated
# copy until update_tag), while a parent or a driver shows only in the evaluated copy. Cycles ignores diffuse_factor,
# specular_factor, transmission_factor and volume_factor (EEVEE reads them; a Cycles render does not change, measured
# for diffuse_factor 0): a change to them is refused all the same (the scene may be rendered with EEVEE).
# A Blender 5.2 light always uses its node tree (Emission, white at strength 1, into Light Output; Light.use_nodes is
# deprecated and stays True when set False: fix5 probes p1, p2), and Cycles multiplies the light by that tree: the tree
# (nodes, their settings and input values, links, node groups) is part of the state, and its keyframes or drivers
# count as animation.


def _plain(v):
    """A property value as JSON-safe plain data (floats, bools, strings, lists; enum flag sets sorted; an ID by its
    type and full name)."""
    if isinstance(v, (bool, int, str, float)) or v is None:
        return v
    if isinstance(v, (set, frozenset)):
        return sorted(str(x) for x in v)
    if isinstance(v, bpy.types.ID):
        return [type(v).__name__, v.name_full]
    try:
        return [_plain(x) for x in v]
    except TypeError:
        return type(v).__name__


def _animated(idb):
    ad = getattr(idb, 'animation_data', None)
    return bool(ad is not None and (ad.action is not None or len(ad.drivers) or len(ad.nla_tracks)))


_NODE_BASE_PROPS = None
NODE_PROP_TYPES = ('BOOLEAN', 'INT', 'FLOAT', 'STRING', 'ENUM', 'POINTER')


def _node_settings(n):
    """A node's own settings (the properties its type adds to bpy.types.Node: a blend type, an operation, an image,
    ...) as [[identifier, plain value], ...]; where it sits in the editor is not a setting."""
    global _NODE_BASE_PROPS
    if _NODE_BASE_PROPS is None:
        _NODE_BASE_PROPS = {p.identifier for p in bpy.types.Node.bl_rna.properties}
    out = []
    for p in n.bl_rna.properties:
        if p.identifier in _NODE_BASE_PROPS or p.type not in NODE_PROP_TYPES:
            continue
        try:
            v = getattr(n, p.identifier)
        except Exception:                                  # noqa: BLE001 (a property that cannot be read here)
            v = 'unreadable'
        if p.type == 'POINTER' and v is not None and not isinstance(v, bpy.types.ID):
            continue                                       # embedded structs (image_user, mappings): not walked
        out.append([p.identifier, _plain(v)])
    return out


def node_tree_print(tree):
    """fix5: a node tree as plain data, node groups walked once each: [[tree name, nodes, links], ...]; a node =
    [name, bl_idname, muted, [[input identifier, default value], ...], its settings (_node_settings), its group's
    tree name or None]; a link = [from node, from socket, to node, to socket, muted]."""
    out, seen, todo = [], set(), [tree]
    while todo:
        t = todo.pop()
        if t is None or t.name_full in seen:
            continue
        seen.add(t.name_full)
        nodes = []
        for n in sorted(t.nodes, key=lambda x: x.name):
            ins = [[s.identifier, _plain(s.default_value)] for s in n.inputs if hasattr(s, 'default_value')]
            g = getattr(n, 'node_tree', None)
            nodes.append([n.name, n.bl_idname, bool(n.mute), ins, _node_settings(n), g.name_full if g else None])
            if g is not None:
                todo.append(g)
        links = sorted([lk.from_node.name, lk.from_socket.identifier, lk.to_node.name, lk.to_socket.identifier,
                        bool(getattr(lk, 'is_muted', False))] for lk in t.links)
        out.append([t.name_full, nodes, links])
    return out


_ID_BASE_PROPS = None


def _rna_values(st, skip):
    """{identifier: plain value} for every value property of the RNA struct `st` (not a pointer or collection, not
    deprecated, not in `skip`)."""
    return {p.identifier: _plain(getattr(st, p.identifier)) for p in st.bl_rna.properties
            if p.identifier not in skip and p.type not in ('POINTER', 'COLLECTION')
            and not getattr(p, 'is_deprecated', False)}


def _light_render_props(src):
    """The ray visibility and holdout flags (LIGHT_OBJECT_STATE), the light data's and its Cycles settings' value
    properties (_rna_values), and the light linking of the light object `src` (an original or an evaluated copy)."""
    global _ID_BASE_PROPS
    if _ID_BASE_PROPS is None:
        _ID_BASE_PROPS = frozenset(p.identifier for p in bpy.types.ID.bl_rna.properties)
    ld = src.data
    cyc = getattr(ld, 'cycles', None)
    ll = getattr(src, 'light_linking', None)
    return {'object': {k: _plain(getattr(src, k)) for k in LIGHT_OBJECT_STATE if hasattr(src, k)},
            'data': _rna_values(ld, _ID_BASE_PROPS | set(LIGHT_DATA_NOT_RENDER)),
            'cycles': _rna_values(cyc, ('name',)) if cyc is not None else {},
            'light_linking': [getattr(getattr(ll, 'receiver_collection', None), 'name', None),
                              getattr(getattr(ll, 'blocker_collection', None), 'name', None)]}


def light_state(ob, evaluated=None):
    """fix5: how the light object `ob` renders, as plain data, read from the light as set (the original object and
    data): its ray visibility and holdout flags (LIGHT_OBJECT_STATE), every value property of its light data and of
    the data's Cycles settings (_rna_values), its light linking (receiver and blocker collection names), its node tree
    (node_tree_print), whether the object, its data or its node tree is animated or driven, and its transform
    (matrix_basis: location, rotation, scale and their deltas). evaluated: the object as a depsgraph
    evaluated it; given, the same properties and its world matrix (parents and constraints in it) as that copy holds
    them go in 'evaluated' (see the note above LIGHT_MATRIX_TOL: each source misses what the other shows)."""
    st = _light_render_props(ob)
    nt = getattr(ob.data, 'node_tree', None)
    st.update({'node_tree': node_tree_print(nt) if nt is not None else None,
               'animated': _animated(ob) or _animated(ob.data) or (nt is not None and _animated(nt)),
               'matrix_world': [float(x) for row in ob.matrix_basis for x in row]})
    if evaluated is not None and evaluated is not ob:
        ev = _light_render_props(evaluated)
        ev['matrix_world'] = [float(x) for row in evaluated.matrix_world for x in row]
        st['evaluated'] = ev
    return st


def _node_tree_changes(a, b):
    """Which nodes and which trees' links differ between two node_tree_print results (names, sorted)."""
    na = {(t[0], n[0]): n for t in (a or []) for n in t[1]}
    nb = {(t[0], n[0]): n for t in (b or []) for n in t[1]}
    la, lb = {t[0]: t[2] for t in (a or [])}, {t[0]: t[2] for t in (b or [])}
    nodes = sorted(f'{k[0]}/{k[1]}' for k in set(na) | set(nb) if na.get(k) != nb.get(k))
    links = sorted(k for k in set(la) | set(lb) if la.get(k) != lb.get(k))
    return f'node_tree: nodes {nodes[:4]} changed' + (f', links in {links[:3]}' if links else '')


def light_state_changes(was, now):
    """['what: was -> now', ...]: how the light state `now` differs from `was` (light_state); the matrices within
    LIGHT_MATRIX_TOL, everything else exactly. now['evaluated'] (the depsgraph's copy), when given, is compared with
    `was` too; what it alone shows is marked '(as evaluated)'."""
    def props(a, b, tag):
        res = []
        for part in ('object', 'data', 'cycles'):
            x, y = a.get(part) or {}, b.get(part) or {}
            for k in sorted(set(x) | set(y)):
                if x.get(k, 'absent') != y.get(k, 'absent'):
                    res.append((k, f"{k}: {x.get(k, 'absent')!r} -> {y.get(k, 'absent')!r}{tag}"))
        if a.get('light_linking') != b.get('light_linking'):
            res.append(('light_linking', f"light_linking: {a.get('light_linking')!r} -> {b.get('light_linking')!r}{tag}"))
        ma, mb = a.get('matrix_world') or [], b.get('matrix_world') or []
        if len(ma) != len(mb) or any(abs(x - y) > LIGHT_MATRIX_TOL for x, y in zip(ma, mb)):
            res.append(('matrix_world', f'matrix_world: moved, turned or scaled (parent, constraint, transform){tag}'))
        return res
    found = props(was, now, '')
    out = [m for _, m in found]
    if was.get('animated') != now.get('animated'):
        out.append(f"animated: {was.get('animated')!r} -> {now.get('animated')!r}")
    if was.get('node_tree') != now.get('node_tree'):
        out.append(_node_tree_changes(was.get('node_tree'), now.get('node_tree')))
    if now.get('evaluated') is not None:
        keys = {k for k, _ in found}
        out += [m for k, m in props(was, now['evaluated'], ' (as evaluated)') if k not in keys]
    return out


# ------------------------------------------------------------------------------------------------ the module's own world
# fix7 (3b): the meter counts the world env.hdri / env.world_grey set from its own numbers; a
# change made to that world afterwards reached the render but not the meter (review 6: its strength raised, a
# render-mode driver on its strength, its diffuse rays off: accepted). Each call records the world's render state
# (world_state) and the light check refuses a world whose state differs (world_state_changes), as fix5 does for its
# lights. What the state holds: every value property of the world (the ID's own bookkeeping aside) and of its Cycles
# settings, ray visibility, light and mist settings, as Blender lists them (_rna_values; EEVEE's and the viewport
# colour count too: a conservative refusal where Cycles ignores them); its node tree (node_tree_print: nodes, inputs,
# settings, links, groups); whether the world or its tree is animated or driven. Not the HDRI image's pixels or file
# (the image is this module's, named after its file). Each call makes a FRESH world (the old one of that name removed),
# so the state recorded is the module's own and a change made before the call is not kept.
WORLD_SETTINGS = ('cycles', 'cycles_visibility', 'light_settings', 'mist_settings')


def world_state(w):
    """fix7: how the world `w` renders, as plain data (see the note above WORLD_SETTINGS)."""
    global _ID_BASE_PROPS
    if _ID_BASE_PROPS is None:
        _ID_BASE_PROPS = frozenset(p.identifier for p in bpy.types.ID.bl_rna.properties)
    st = {'world': _rna_values(w, _ID_BASE_PROPS)}
    for k in WORLD_SETTINGS:
        s = getattr(w, k, None)
        st[k] = _rna_values(s, ('name',)) if s is not None else None
    nt = getattr(w, 'node_tree', None)
    st['node_tree'] = node_tree_print(nt) if nt is not None else None
    st['animated'] = _animated(w) or (nt is not None and _animated(nt))
    return st


def world_state_changes(was, now):
    """fix7: ['what: was -> now', ...]: how the world state `now` differs from `was` (world_state), exactly."""
    out = []
    for part in ('world',) + WORLD_SETTINGS:
        x, y = was.get(part) or {}, now.get(part) or {}
        tag = '' if part == 'world' else part + '.'
        for k in sorted(set(x) | set(y)):
            if x.get(k, 'absent') != y.get(k, 'absent'):
                out.append(f"{tag}{k}: {x.get(k, 'absent')!r} -> {y.get(k, 'absent')!r}")
    if was.get('animated') != now.get('animated'):
        out.append(f"animated: {was.get('animated')!r} -> {now.get('animated')!r}")
    if was.get('node_tree') != now.get('node_tree'):
        out.append(_node_tree_changes(was.get('node_tree'), now.get('node_tree')))
    return out


def _fresh_world(name):
    """fix7: a new world of this name, the old one of that name removed first (the scenes that used it have none)."""
    old = bpy.data.worlds.get(name)
    if old is not None:
        bpy.data.worlds.remove(old)
    return bpy.data.worlds.new(name)


# ------------------------------------------------------------------------------------------------ primitives
class EnvPrims:
    """The primitives bound to one scene (bpy Scene) and one light target (the face centre, world metres)."""

    def __init__(self, scene, target=(0.0, 0.0, 0.0), res='4k', out_dir=None):
        self.scene, self.target, self.res = scene, Vector([float(x) for x in target]), res
        self.out_dir = out_dir or bpy.app.tempdir
        self.state = {'world': None, 'lights': [], 'wb': None, 'ev': None}
        self.last_check = None        # fix6: how the last light check read the render (scene_lights_check)

    def table(self):
        """{API name: callable}: env_draw.TOOLS maps each method to its API name."""
        return {api: getattr(self, internal) for internal, api in D.TOOLS.items()}

    # ---- env.hdri ------------------------------------------------------------------------------------------------
    def env_hdri(self, hdri_id, rotation_deg=0.0, strength=1.0, md5=None, path=None, map_resolution=1024, pack=True):
        """md5: the file a record pinned; the call refuses any other file. The file's md5 must also match the API's
        md5 in a manifest.json beside it, when there is one. map_resolution: the world's importance map (Cycles
        'Manual'; 0 = 'Automatic'). pack: hand Cycles the decoded pixels (no change to their values)."""
        t0 = time.time()
        p = path or find_hdri(hdri_id, self.res, md5)
        h = M.file_md5(p)
        if md5 and h != md5:
            raise ValueError(f'HDRI {hdri_id!r}: the file {p} has md5 {h}, the record pinned {md5}')
        mf = manifest_md5(p)
        if mf and mf != h:
            raise ValueError(f"HDRI {hdri_id!r}: the file {p} has md5 {h}, Poly Haven's manifest lists {mf}")
        if S.strict_active():                   # fix8: refused before the image loads (StrictFrozenError)
            S.stats_for_md5(h)
        img = bpy.data.images.get(PREFIX + os.path.basename(p))
        t_load = time.time()
        if img is None or img.filepath != p:
            img = bpy.data.images.load(p, check_existing=False)
            img.name = PREFIX + os.path.basename(p)
        _ = img.size[0]                                         # force the load
        if pack and img.packed_file is None:
            # Cycles then takes the pixels Blender already decoded; from the file it decodes the .hdr again itself:
            # 19.4-20.0 s for the first render after a new 4K HDRI on the laptop (WSL, /data), 0.32 s packed (+0.25 s
            # to pack), measured 11 Nov (design_note.json, cost)
            img.pack()
        t_load = time.time() - t_load
        st = hdri_stats(p, img)
        w = _fresh_world(PREFIX + 'world')              # fix7: a fresh world each call (its state is recorded below)
        w.use_nodes = True
        nt = w.node_tree
        nt.nodes.clear()
        out = nt.nodes.new('ShaderNodeOutputWorld')
        bg = nt.nodes.new('ShaderNodeBackground')
        bg.name = 'env_bg'
        tex = nt.nodes.new('ShaderNodeTexEnvironment')
        tex.name = 'env_tex'
        mp = nt.nodes.new('ShaderNodeMapping')
        mp.name = 'env_map'
        mp.vector_type = 'POINT'
        tc = nt.nodes.new('ShaderNodeTexCoord')
        nt.links.new(tc.outputs['Generated'], mp.inputs['Vector'])
        nt.links.new(mp.outputs['Vector'], tex.inputs['Vector'])
        nt.links.new(tex.outputs['Color'], bg.inputs['Color'])
        nt.links.new(bg.outputs['Background'], out.inputs['Surface'])
        tex, mp, bg = nt.nodes['env_tex'], nt.nodes['env_map'], nt.nodes['env_bg']
        if tex.image is not img:
            tex.image = img
        tex.interpolation = 'Linear'
        mp.inputs['Rotation'].default_value = (0.0, 0.0, -math.radians(float(rotation_deg)))   # content turns by +t
        ws = float(strength) / max(float(st['mean_lum']), 1e-6)
        bg.inputs['Strength'].default_value = ws
        if int(map_resolution) > 0:
            w.cycles.sampling_method = 'MANUAL'
            w.cycles.sample_map_resolution = int(map_resolution)
        else:
            w.cycles.sampling_method = 'AUTOMATIC'
        self.scene.world = w
        for old in [i for i in bpy.data.images if i.name.startswith(PREFIX) and i is not img and i.users == 0]:
            bpy.data.images.remove(old)
        rot = float(rotation_deg)
        self.state['world'] = {'kind': 'hdri', 'hdri_id': hdri_id, 'rotation_deg': rot, 'strength': float(strength),
                               'world_strength': ws, 'md5': h, 'path': p, 'mean_rgb': st['mean_rgb'],
                               'render_state': world_state(w)}           # fix7
        args = {'hdri_id': hdri_id, 'rotation_deg': rot, 'strength': float(strength), 'md5': h}
        if path:
            args['path'] = path
        if int(map_resolution) != 1024:
            args['map_resolution'] = int(map_resolution)
        return {'tool': D.T('env_hdri'), 'args': args,
                'set': {'file': os.path.basename(p), 'md5': h, 'manifest_md5': mf, 'size': list(img.size),
                        'packed': img.packed_file is not None, 'mean_lum': st['mean_lum'],
                        'world_strength': round(ws, 6), 'sampling_method': w.cycles.sampling_method,
                        'sample_map_resolution': int(w.cycles.sample_map_resolution),
                        'dominant_az_deg': round(D.wrap180(st['dominant_az_deg'] + rot), 2),
                        'dominant_el_deg': st['dominant_el_deg'], 'dominance': st['dominance'],
                        'peak_az_deg': round(D.wrap180(st['peak_az_deg'] + rot), 2), 'peak_el_deg': st['peak_el_deg'],
                        'sun_share': st.get(M.SUN_SHARE_KEY), 'load_s': round(t_load, 3),
                        'seconds': round(time.time() - t0, 3)}}

    # ---- env.world_grey ------------------------------------------------------------------------------------------
    def env_world_grey(self, level=0.35, rgb=(0.5, 0.5, 0.52)):
        """A plain grey world (the studio rigs' world: envrender._lights colour x level). fix7: a fresh world each call,
        its render state recorded (world_state; the light check refuses a change made after)."""
        w = _fresh_world(PREFIX + 'grey')
        w.use_nodes = True
        bg = w.node_tree.nodes.get('Background')
        bg.inputs[0].default_value = (*[float(x) for x in rgb], 1.0)
        bg.inputs[1].default_value = float(level)
        self.scene.world = w
        L = float(level) * float(np.dot([float(x) for x in rgb], LUM))
        self.state['world'] = {'kind': 'grey', 'luminance': L, 'rgb': [float(x) for x in rgb],
                               'render_state': world_state(w)}
        return {'tool': D.T('env_world_grey'), 'args': {'level': float(level), 'rgb': [float(x) for x in rgb]},
                'set': {'luminance': round(L, 6)}}

    # ---- env.light -----------------------------------------------------------------------------------------------
    def env_light(self, kind, azimuth_deg, elevation_deg, distance_m, size_m, power_w, colour_k=None, rgb=None,
                  name=None, size_y_m=None, reference_k=None, colour_from=None, colour_model=None):
        """Colour, first that applies: rgb (as given); colour_from='hdri_mean' (the loaded HDRI's mean colour, or the
        grey world's, at luminance 1: a bounce of the ambient light; resolved into 'rgb' in the returned args);
        colour_k (a real light's colour temperature) with reference_k (the HDRI's whitebalance; None = 6500 K):
        light_colour_k in colour_model, at luminance 1 ('blender_k' in 'set' is for reading only); else white.
        A second light of the same name replaces the first, in the scene and in the meter's list. fix3: a reference_k
        below env_draw.REFERENCE_K_MIN or a colour_k outside env_draw.COLOUR_K_RANGE is refused (ValueError) whatever
        the colour comes from, before the scene changes (a light of the same name stays).
        fix4: colour_model (env_draw.COLOUR_MODELS) is REQUIRED on every call, whatever the colour comes from: a call
        that names none (absent or None: e.g. a server or agent that forwarded the args without the field) or an
        unknown one is refused before the scene changes (ValueError naming colour_model; no silent default, so no
        such call can get another colour than the v5 data at the same colour_k). 'rec709_div' is fix3's ratio above,
        to the bit; 'bradford' is what env_draw v5 draws name (light_colour_k). It changes the colour only when it
        comes from colour_k; it is returned in 'args' always. A v3 / v4 record (written before the field) runs
        through env_draw.run / replay, which name 'rec709_div' for its lights from the record's env_version
        (env_draw.with_colour_models).
        fix5 (review 4 finding 5): the numbers are checked before the scene changes too (env_draw.check_light_args:
        finite angles; distance_m and power_w above 0; size_m >= 0, above 0 for an area light; size_y_m above 0; rgb
        exactly 3 finite channels in 0..2, a resolved fill's at luminance 1; colour_from None or 'hdri_mean').
        fix5 (finding 6): the light's render state is recorded (light_state) and the light check refuses the light
        when it differs later (ray visibility, light linking, energy, colour, shape, transform, its node tree,
        keyframes or drivers, ...)."""
        D.check_light_args(kind, azimuth_deg, elevation_deg, distance_m, size_m, power_w, rgb=rgb, size_y_m=size_y_m,
                           colour_from=colour_from)
        D.check_reference_k(reference_k)
        if colour_k is not None:
            D.check_colour_k(colour_k)
        D.check_colour_model(colour_model)
        K = D.KINDS[kind]
        nm = PREFIX + 'light_' + (name or f'{len(self.state["lights"])}_{kind}')
        old = bpy.data.objects.get(nm)
        if old is not None:
            bpy.data.objects.remove(old)
        ld = bpy.data.lights.new(nm, K['light'])
        ld.energy = float(power_w)
        if K['light'] == 'AREA':
            ld.shape = K['shape']
            ld.size = float(size_m)
            if K['shape'] in ('RECTANGLE', 'ELLIPSE'):
                ld.size_y = float(size_y_m if size_y_m is not None else size_m * K['aspect'])
        else:
            ld.shadow_soft_size = 0.5 * float(size_m)
        blender_k, mode = None, 'white'
        if rgb is not None:
            col, mode = [float(x) for x in rgb[:3]], 'rgb'
        elif colour_from == 'hdri_mean':
            w = self.state['world']
            if w is None:
                raise ValueError("env.light colour_from='hdri_mean' needs env.hdri or env.world_grey first")
            col = _unit_lum(w['mean_rgb'] if w['kind'] == 'hdri' else w['rgb'])
            rgb, mode = [round(x, 6) for x in col], 'hdri_mean'
        elif colour_k is not None:
            blender_k = D.blender_light_k(colour_k, reference_k)          # the mired-shift K: for reading only
            col, mode = light_colour_k(colour_k, reference_k, colour_model)
        else:
            col = [1.0, 1.0, 1.0]
        ld.use_temperature = False
        ld.color = tuple(col)
        colour = list(col)
        o = bpy.data.objects.new(nm, ld)
        self.scene.collection.objects.link(o)
        a, e, d = math.radians(float(azimuth_deg)), math.radians(float(elevation_deg)), float(distance_m)
        o.location = self.target + Vector((math.sin(a) * math.cos(e) * d, -math.cos(a) * math.cos(e) * d,
                                           math.sin(e) * d))
        o.rotation_euler = (self.target - o.location).to_track_quat('-Z', 'Y').to_euler()
        o.visible_camera = False                         # the HDRI already shows the place; catchlights stay
        # fix5 (finding 6): every other ray sees the light (Blender's defaults, set so the state is this module's)
        o.visible_diffuse = o.visible_glossy = o.visible_transmission = o.visible_volume_scatter = True
        o.visible_shadow = True
        area = 0.0 if K['light'] != 'AREA' else M.light_area_m2(
            ld.shape, ld.size, ld.size_y if ld.shape in ('RECTANGLE', 'ELLIPSE') else None)
        e_t = M.irradiance_at(K['light'], float(power_w), d, area)
        lum = float(np.dot(colour, LUM))
        args = {'kind': kind, 'azimuth_deg': float(azimuth_deg), 'elevation_deg': float(elevation_deg),
                'distance_m': d, 'size_m': float(size_m), 'power_w': float(power_w), 'colour_k': colour_k,
                'reference_k': None if reference_k is None else float(reference_k),
                'rgb': None if rgb is None else [float(x) for x in rgb[:3]], 'name': name}
        if colour_from is not None:
            args['colour_from'] = colour_from
        if size_y_m is not None:
            args['size_y_m'] = float(size_y_m)
        args['colour_model'] = colour_model
        # a light of the same name replaced the old object above: replace it in the meter's list too (fix2)
        self.state['lights'] = [L for L in self.state['lights'] if L['object'] not in (nm, o.name)]
        self.state['lights'].append({'object': o.name, 'kind': kind, 'light': K['light'], 'power_w': float(power_w),
                                     'distance_m': d, 'area_m2': area, 'azimuth_deg': float(azimuth_deg),
                                     'elevation_deg': float(elevation_deg), 'lum': lum,
                                     'render_state': light_state(o)})
        return {'tool': D.T('env_light'), 'args': args,
                'set': {'object': nm, 'type': K['light'], 'shape': K['shape'], 'location': [round(x, 4) for x in o.location],
                        'energy_w': round(ld.energy, 4), 'irradiance_at_target': round(e_t, 5), 'area_m2': round(area, 4),
                        'colour_mode': mode, 'blender_k': blender_k, 'colour': [round(x, 4) for x in colour],
                        'colour_lum': round(lum, 4)}}

    def env_lights_clear(self):
        gone = [o for o in self.scene.collection.objects if o.type == 'LIGHT' and o.name.startswith(PREFIX + 'light_')]
        for o in gone:
            ld = o.data
            bpy.data.objects.remove(o)
            if ld.users == 0:
                bpy.data.lights.remove(ld)
        self.state['lights'] = []
        return {'tool': D.T('env_lights_clear'), 'args': {}, 'set': {'removed': len(gone)}}

    # ---- camera --------------------------------------------------------------------------------------------------
    def camera_white_balance(self, kelvin, reference_k=None, tint_offset=0.0):
        """kelvin = the camera's white balance; the HDRI's own whitebalance (reference_k) renders as published.
        kelvin None switches the view white balance off (the studio rigs, as today). fix3: refuses (ValueError), before
        the view changes, a reference_k below env_draw.REFERENCE_K_MIN (the white balance off too) and a temperature or
        tint Blender would clamp (env_draw.blender_wb_temperature, blender_wb_tint)."""
        D.check_reference_k(reference_k)
        vs = self.scene.view_settings
        if kelvin is None:
            vs.use_white_balance = False
            self.state['wb'] = None
            return {'tool': D.T('camera_white_balance'), 'args': {'kelvin': None, 'reference_k': reference_k,
                                                                   'tint_offset': float(tint_offset)},
                    'set': {'use_white_balance': False}}
        Tk = D.blender_wb_temperature(kelvin, reference_k)
        tint = D.blender_wb_tint(tint_offset)                 # Blender's neutral tint at 6500 K is 10
        vs.use_white_balance = True
        vs.white_balance_temperature = Tk
        vs.white_balance_tint = tint
        self.state['wb'] = {'kelvin': float(kelvin), 'reference_k': reference_k}
        return {'tool': D.T('camera_white_balance'), 'args': {'kelvin': float(kelvin), 'reference_k': reference_k,
                                                               'tint_offset': float(tint_offset)},
                'set': {'white_balance_temperature': Tk, 'white_balance_tint': vs.white_balance_tint,
                        'whitepoint': [round(x, 4) for x in vs.white_balance_whitepoint],
                        'mired_shift': round(D.mired(kelvin) - D.mired(reference_k or D.NEUTRAL_K), 2)}}

    def scene_lights_check(self):
        """review 2 C7: the incident meter adds up the world and the lights env.light set (state['lights']). A light
        in the scene that env.light did not set would light the face but not the meter; a light env.light set that
        is gone or hidden from render would light the meter but not the face. Either raises ValueError (camera.exposure
        calls this in 'incident' mode, metering or replaying).

        fix3 (review 3 t11): what counts is what the RENDER holds (render_emitters, for every view layer that
        renders), not scene.objects: a light in an excluded or hide_render collection is no light (review 3's false
        alarm, fixed), a light hidden only in the viewport is one. Refused besides: a light from any instance
        (collection, vertex, face, particle, geometry nodes), an emissive material on any render-visible object or
        instance (the module owns none) or as the view layer's override, a render-visible object hidden in the viewport
        whose geometry nodes / instancing / particles cannot be evaluated here, a background set scene, and a world
        that is not the one env.hdri / env.world_grey set. Returns the sorted render-visible light names.

        fix5: refused as 'cannot check' besides, what the viewport evaluates otherwise than the render
        (render_emitters: a modifier on in one and off in the other, a geometry nodes Is Viewport or Viewport
        Transform node, a particle system that shows less in the viewport); and 'changed after env.light': a light
        env.light set whose render state differs from the one it set (light_state: ray visibility, light linking,
        energy, colour, size, transform, node tree, animation, ...), as set and as each view layer evaluates it.

        fix6 (review 5 findings 1, 3): what the render holds is read as the RENDER evaluates it, through the
        render-mode pass (run_render_pass, once for all the view layers checked) whenever an object the render holds
        is not plain (render_pass_reasons) or RENDER_PASS is 'always'; a plain scene by the viewport walk. fix5's
        refusals of what the viewport evaluates otherwise are gone (the pass decides them); with no scene camera (a
        head's first shot: the pilot calls camera.exposure before camera.set) the pass renders with a stand-in camera
        it removes after; 'cannot check' remains for what the pass cannot see: no scene camera while geometry nodes
        read the active camera, no view layer enabled, inside a render, a failed pass, and a shader the walk cannot
        read. self.last_check records how: {'read': 'render pass' / 'viewport walk' / 'none', 'render_pass_s',
        'render_pass_for', 'render_pass_cannot'}.

        fix7: 'auto' also reads through the pass when anything in the file animates what the walk reads or
        a render-time handler this module does not know is installed (render_pass_reasons); a view layer the pass
        rendered is checked even when its stored use flag is off (a driver on use: the render operator evaluates it
        first, probe r3); 'changed after env.hdri' / 'changed after env.world_grey': the world env.hdri /
        env.world_grey set whose render state differs from the one it set (world_state); 'cannot check' besides when
        drivers read what the pass sets for its run, or the scene camera while there is none, or the scene has
        sequencer strips and a foreign render-time handler (run_render_pass). The module's render counters are put back
        in order first (_track_renders), except inside a render or a handler (_called_from_handler).

        fix8: the gate also reads an animated active flag or target on any node (a Group Output's) and
        Cycles' shading_system, and the pass reads OSL as the render evaluates it [1]; when the pass ran only for keys,
        drivers, NLA strips or render-time handlers, the viewport walk runs too, and what either names is refused [2]
        (self.last_check['walk_also']); a rendered view layer's world_override (other than the scene's world) is
        refused [3]; drivers that read the scene camera are 'cannot check' with a camera too [4]. The verdict holds
        for the scene camera at the check where geometry nodes read the active camera: set the shot's camera first."""
        sc = self.scene
        if render_running() is None and not _called_from_handler():
            _track_renders()                     # fix7: a handler added since import runs inside the render count
        tracked = sorted(L['object'] for L in self.state['lights'])
        problems = []
        if len(set(tracked)) != len(tracked):
            problems.append('listed twice')
        w = self.state['world']
        if w is not None:
            want = PREFIX + ('world' if w['kind'] == 'hdri' else 'grey')
            if sc.world is None or sc.world.name != want:
                problems.append(f"the scene's world is {getattr(sc.world, 'name', None)!r}, not the one env.hdri / "
                                f'env.world_grey set ({want!r})')
            elif w.get('render_state') is not None:  # fix7: the world as env.hdri / env.world_grey set it
                diff = world_state_changes(w['render_state'], world_state(sc.world))
                if diff:
                    problems.append(f"changed after env.{'hdri' if w['kind'] == 'hdri' else 'world_grey'}: "
                                    f'{sc.world.name!r} ' + '; '.join(diff[:6])
                                    + (f' (+{len(diff) - 6})' if len(diff) > 6 else ''))
        if sc.background_set is not None:
            problems.append(f'the background set scene {sc.background_set.name!r} renders too (its lights and '
                            f'emitters are not metered)')
        seen = None
        changed = {}
        layers = [v for v in sc.view_layers if v.use] or list(sc.view_layers)
        if RENDER_PASS not in RENDER_PASS_MODES:
            raise ValueError(f'env_prims.RENDER_PASS is {RENDER_PASS!r}, not one of {RENDER_PASS_MODES}')
        # fix6: the render-mode pass, once for every view layer checked, when one of them holds an object that is not
        # plain (or RENDER_PASS 'always')
        reasons = sorted({x for vl in layers for x in render_pass_reasons(vl)})
        # fix8 (review 7 item 2): when the pass runs only for keys, drivers, NLA strips or render-time handlers, the
        # viewport walk of every view layer, read BEFORE the pass (the pass evaluates drivers with its own engine, and
        # the viewport keeps what that evaluation wrote until it evaluates again)
        walks = {}
        if (RENDER_PASS == 'always' or reasons) and _walk_also({'reasons': reasons}):
            _evaluate_viewport_now(sc)
            walks = {v.name: _viewport_walk(v, render_visible_objects(v)) for v in sc.view_layers}
        rp = dict(run_render_pass(sc), reasons=reasons) if (RENDER_PASS == 'always' or reasons) else None
        if rp is not None and not rp.get('cannot'):  # fix7: a view layer the pass rendered, its stored use off
            layers += [v for v in sc.view_layers if v not in layers and v.name in (rp.get('layers') or {})]
        self.last_check = {'read': 'viewport walk' if rp is None else 'none' if rp.get('cannot') else 'render pass',
                           'render_pass_s': rp.get('s') if rp else None, 'render_pass_for': reasons[:6],
                           'render_pass_cannot': rp.get('cannot') if rp else None,
                           'walk_also': _walk_also(rp)}             # fix8 (review 7 item 2)
        for vl in layers:
            em = render_emitters(vl, render_pass=rp, walk=walks.get(vl.name))
            seen = em['lights'] if seen is None else seen
            tag = f' (view layer {vl.name!r})' if len(sc.view_layers) > 1 else ''
            # fix8 (review 7 item 2): the pass's answer, then the walk's when it ran beside the pass (_walk_also); a
            # problem the walk names that the pass named too is listed once
            for src in [em] + ([em['walk']] if em.get('walk') is not None else []):
                found = []
                lights = src['lights']
                if lights != sorted(set(tracked)):
                    found.append(f'Not set by env.light{tag}: {sorted(set(lights) - set(tracked))}; set by env.light '
                                 f'but gone or hidden{tag}: {sorted(set(tracked) - set(lights))}')
                for k, what in (('instanced_lights', 'lights from instances'), ('emissive', 'emissive materials'),
                                ('unverifiable', 'cannot check')):
                    if src[k]:
                        found.append(f'{what}{tag}: {src[k][:6]}'
                                     + (f' (+{len(src[k]) - 6})' if len(src[k]) > 6 else ''))
                problems += [x for x in found if x not in problems] if src is not em else found
            # fix8 (review 7 item 3): a view layer's world override renders instead of the scene's world, which is the
            # one the meter counts (the module's)
            wo = getattr(vl, 'world_override', None)
            if wo is not None and wo != sc.world:
                problems.append(f'the view layer {vl.name!r} world override {wo.name!r} renders instead of the world '
                                f'env.hdri / env.world_grey set (its light is not metered)')
            # fix5 (finding 6): each light env.light set must still render as it was set (as this layer evaluates it)
            dg = vl.depsgraph
            for L in self.state['lights']:
                ob = bpy.data.objects.get(L['object'])
                if ob is None or ob.type != 'LIGHT' or 'render_state' not in L or L['object'] in changed:
                    continue
                diff = light_state_changes(L['render_state'], light_state(ob, ob.evaluated_get(dg) if dg else ob))
                if diff:
                    changed[L['object']] = diff
        for name, diff in sorted(changed.items()):
            problems.append(f'changed after env.light: {name!r} ' + '; '.join(diff[:6])
                            + (f' (+{len(diff) - 6})' if len(diff) > 6 else ''))
        if problems:
            raise ValueError('camera.exposure (incident): the scene lights are not the lights env.light set, so the '
                             'meter would be wrong. ' + '; '.join(problems))
        return seen

    def card_normal(self, card_az_deg=None, card_el_deg=None):
        """The meter card's unit normal: toward (card_az_deg, card_el_deg), or toward the scene camera."""
        if card_az_deg is None or card_el_deg is None:
            cam = self.scene.camera
            if cam is None:
                raise ValueError('camera.exposure: no card direction given and the scene has no camera')
            card_az_deg, card_el_deg = M.az_el_of(np.array(cam.matrix_world.translation - self.target))
        return M.unit(card_az_deg, card_el_deg), float(card_az_deg), float(card_el_deg)

    def incident_irradiance(self, normal):
        """(E, E_world, [E per light]) on a card of this normal at the target, from the world and lights the
        primitives set (env_meter)."""
        w = self.state['world']
        if w is None:
            raise ValueError("camera.exposure('incident') needs env.hdri or env.world_grey first")
        if w['kind'] == 'hdri':
            e_w = M.world_irradiance(hdri_map(w['md5'], w['path']), w['world_strength'], w['rotation_deg'], normal)
        else:
            e_w = M.uniform_world_irradiance(w['luminance'])
        e_l = [M.light_irradiance(L['light'], L['power_w'], L['distance_m'], L['area_m2'], L['azimuth_deg'],
                                  L['elevation_deg'], normal) * L['lum'] for L in self.state['lights']]
        return e_w + sum(e_l), e_w, e_l

    def camera_exposure(self, mode='incident', ev=None, eps_ev=0.0, face_box=D.FACE_BOX, card_az_deg=None,
                        card_el_deg=None, grey_target=M.G, face_target=D.FACE_TARGET, preview_div=10, preview_min=None,
                        preview_spp=None, headroom_ev=3.0, mask_background=True, stat=METER_STAT):
        """See the module docstring. Returns args with the EV that was set ('ev'), so the call replays exactly; a
        call WITH ev sets it and does not meter (replay). face_box = (x centre, y centre from the top, half size as
        a fraction of the shorter side): where the greycard and auto_face previews read the face."""
        if mode not in MODES:
            raise KeyError(f'camera_exposure mode {mode!r}: {MODES}')
        vs = self.scene.view_settings
        fb = [float(x) for x in face_box]
        base = {'mode': mode, 'eps_ev': float(eps_ev), 'face_box': fb}
        if card_az_deg is not None:
            base.update(card_az_deg=float(card_az_deg), card_el_deg=float(card_el_deg))
        if mode == 'incident':
            self.scene_lights_check()                          # C7: the meter must see every light the render sees
        if mode in ('greycard', 'auto_face'):
            preview_min = int(PREVIEW[mode]['preview_min'] if preview_min is None else preview_min)
            preview_spp = int(PREVIEW[mode]['preview_spp'] if preview_spp is None else preview_spp)
            target = float(grey_target) if mode == 'greycard' else float(face_target)
            base.update(preview_div=int(preview_div), preview_min=int(preview_min), preview_spp=int(preview_spp),
                        headroom_ev=float(headroom_ev), mask_background=bool(mask_background), stat=stat)
            base['grey_target' if mode == 'greycard' else 'face_target'] = target
        if ev is not None:                                     # a recorded or given EV: set it, never meter
            vs.exposure = float(ev)
            self.state['ev'] = float(ev)
            return {'tool': D.T('camera_exposure'), 'args': dict(base, ev=float(ev)),
                    'set': {'ev': float(ev), 'metered': False}}
        if mode == 'ev':
            raise ValueError("camera_exposure mode 'ev' needs ev")
        t0 = time.time()
        info = {}
        if mode == 'incident':
            n, caz, cel = self.card_normal(card_az_deg, card_el_deg)
            E, e_w, e_l = self.incident_irradiance(n)
            ev_m = M.incident_ev(E)
            base.update(card_az_deg=round(caz, 4), card_el_deg=round(cel, 4))
            info = {'E': round(E, 6), 'E_world': round(e_w, 6), 'E_lights': [round(x, 6) for x in e_l], 'G': M.G}
        else:
            face, px_info = self._preview_face(fb, override_grey=(mode == 'greycard'), preview_div=preview_div,
                                               preview_min=preview_min, preview_spp=preview_spp,
                                               headroom_ev=headroom_ev, mask_background=mask_background, stat=stat)
            ev_m = math.log2(target / max(face, 1e-7))
            info = dict(px_info, face_lum_preview=round(face, 6))
        evv = round(float(np.clip(ev_m + float(eps_ev), -10.0, 10.0)), 4)
        vs.exposure = evv
        self.state['ev'] = evv
        return {'tool': D.T('camera_exposure'), 'args': dict(base, ev=evv),
                'set': dict(info, ev=evv, ev_meter=round(ev_m, 4), metered=True, seconds=round(time.time() - t0, 4))}

    def _grey_material(self):
        m = bpy.data.materials.get(PREFIX + 'grey18')
        if m is None:
            m = bpy.data.materials.new(PREFIX + 'grey18')
            m.use_nodes = True
            nt = m.node_tree
            nt.nodes.clear()
            df = nt.nodes.new('ShaderNodeBsdfDiffuse')
            df.inputs['Color'].default_value = (M.GREY, M.GREY, M.GREY, 1.0)
            out = nt.nodes.new('ShaderNodeOutputMaterial')
            nt.links.new(df.outputs[0], out.inputs['Surface'])
        return m

    def _preview_face(self, face_box, override_grey, preview_div, preview_min, preview_spp, headroom_ev,
                      mask_background, stat):
        """A small Standard-view preview (1/preview_div of the frame, preview_spp samples, no denoiser, depth of field
        off, 16-bit PNG rendered headroom_ev below, background masked by film transparency), optionally with every
        material overridden by 18 % grey; returns (the face box statistic of linear luminance, info)."""
        sc = self.scene
        vs = sc.view_settings
        r, c = sc.render, sc.cycles
        cd = sc.camera.data
        keep = {'vt': vs.view_transform, 'look': vs.look, 'ex': vs.exposure, 'res': (r.resolution_x, r.resolution_y),
                'pct': r.resolution_percentage, 'spp': c.samples, 'dn': c.use_denoising, 'dof': cd.dof.use_dof,
                'ft': r.film_transparent, 'fmt': (r.image_settings.file_format, r.image_settings.color_mode,
                                                 r.image_settings.color_depth), 'fp': r.filepath,
                'ovr': [(vl, vl.material_override) for vl in sc.view_layers]}
        full = keep['res']
        pw, ph = max(preview_min, full[0] // preview_div), max(preview_min, full[1] // preview_div)
        if full[0] != full[1]:                                  # keep the aspect
            s = max(preview_min / min(full), 1.0 / preview_div)
            pw, ph = max(8, round(full[0] * s)), max(8, round(full[1] * s))
        prev = os.path.join(self.out_dir, f'{PREFIX}meter_{os.getpid()}.png')
        try:
            vs.view_transform, vs.look, vs.exposure = 'Standard', 'None', -float(headroom_ev)
            r.resolution_x, r.resolution_y, r.resolution_percentage = pw, ph, 100
            c.samples, c.use_denoising = int(preview_spp), False
            cd.dof.use_dof = False
            r.film_transparent = bool(mask_background)
            if override_grey:
                g = self._grey_material()
                for vl in sc.view_layers:
                    vl.material_override = g
            ims = r.image_settings
            ims.file_format, ims.color_mode, ims.color_depth = 'PNG', 'RGBA', '16'
            r.filepath = prev
            bpy.ops.render.render(write_still=True, scene=sc.name)
            px = read_png(prev)
        finally:
            vs.view_transform, vs.look, vs.exposure = keep['vt'], keep['look'], keep['ex']
            r.resolution_x, r.resolution_y = keep['res']
            r.resolution_percentage = keep['pct']
            c.samples, c.use_denoising = keep['spp'], keep['dn']
            cd.dof.use_dof = keep['dof']
            r.film_transparent = keep['ft']
            for vl, ov in keep['ovr']:
                vl.material_override = ov
            ims = r.image_settings
            ims.file_format, ims.color_mode, ims.color_depth = keep['fmt']
            r.filepath = keep['fp']
            if os.path.exists(prev):
                os.remove(prev)
        h, w = px.shape[:2]
        lum = srgb_to_linear(px[..., :3]) @ LUM * 2.0 ** float(headroom_ev)
        cx, cy, hb = face_box
        half = hb * min(w, h)
        x0, x1 = int(round(cx * w - half)), int(round(cx * w + half))
        y0, y1 = int(round(cy * h - half)), int(round(cy * h + half))      # rows from the top (read_png flips)
        box = lum[max(0, y0):max(y0 + 1, y1), max(0, x0):max(x0 + 1, x1)]
        alpha = px[max(0, y0):max(y0 + 1, y1), max(0, x0):max(x0 + 1, x1), 3]
        m = (alpha > 0.99) if mask_background else np.ones(box.shape, bool)
        used = 'masked'
        if int(m.sum()) < 10:
            m, used = np.ones(box.shape, bool), 'box (mask had < 10 pixels)'
        return face_statistic(box, m, stat), {'pixels': int(m.sum()), 'pixels_from': used, 'preview_res': [pw, ph],
                                              'preview_spp': int(preview_spp)}


# ------------------------------------------------------------------------------------------------ image helpers
def face_statistic(lum, mask, stat='median'):
    """One number for the face's luminance from the box pixels lum (h, w) where mask is True."""
    v = lum[mask]
    if stat == 'median':
        return float(np.median(v))
    if stat == 'mean':
        return float(np.mean(v))
    if stat == 'trimmed_mean':
        lo, hi = np.percentile(v, [10, 90])
        return float(np.mean(v[(v >= lo) & (v <= hi)]))
    if stat == 'median_blur3':
        mf = mask.astype(np.float64)
        num, den = np.pad(lum * mf, 1), np.pad(mf, 1)
        h, w = lum.shape
        sn = sum(num[i:i + h, j:j + w] for i in range(3) for j in range(3))
        sd = sum(den[i:i + h, j:j + w] for i in range(3) for j in range(3))
        loc = sn / np.maximum(sd, 1e-9)
        return float(np.median(loc[mask]))
    raise KeyError(f"stat {stat!r}: median, median_blur3, mean, trimmed_mean")


def read_png(path):
    """An image file's STORED values as float (h, w, 4) in [0, 1] (sRGB-encoded for a PNG: decode with
    srgb_to_linear), rows from the TOP (Blender's pixels run bottom to top). Non-Color is set before reading:
    Blender 5.2 otherwise linearises a 16-bit PNG on load but not an 8-bit one (measured 11 Nov)."""
    im = bpy.data.images.load(path, check_existing=False)
    try:
        im.colorspace_settings.name = 'Non-Color'
        w, h = im.size
        px = np.empty(w * h * 4, np.float32)
        im.pixels.foreach_get(px)
    finally:
        bpy.data.images.remove(im)
    return px.reshape(h, w, 4)[::-1].copy()


def srgb_to_linear(v):
    v = np.asarray(v, np.float64)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
