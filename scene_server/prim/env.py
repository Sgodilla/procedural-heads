"""The env part's authority side (P3; BUILD_PLAN M1 env; Q7 (15 Nov 2026, 19:43)).
chargen scene_server/prim. Pure: hashlib, json, math, os, re; no bpy, numpy or mh_* (the tests compare its numbers
with mh_env's).

What lives here: the five api.json env rows' meanings (ARGS, DEFAULTS, RANGES), the env spec built from the document
(spec_of: fail closed), the mh_env calls of a spec (calls_of: the call form of env_draw's records, so a record and a
document compare call for call), the start env (Q6: the studio rig as api calls), env.set_hdri's reply and its
unknown-id text, and find('hdri').

THE ROWS (api.json env.*; slots are scene_doc.Document's)
  set_hdri(hdri_id, rotation_deg=0, strength=1)   the world: a drawable manifest row's HDRI (hdri_manifest.py)
  set_grey_world(level=0.35, rgb=[0.5,0.5,0.52])  the world: a grey surround
      Q7: ONE world slot. Each call replaces the other's slot (scene_doc: the later call wins; the reply notes the
      replace), so a document holds at most one; spec_of refuses two (a document that bypassed the proto).
  add_light(kind, azimuth_deg=0, elevation_deg=10, distance_m=1.5, size_m=0.5, power_w, colour_k='white',
            reference_k='scene', gel_rgb='none', colour_from='none', name='auto')   one slot per light, keyed by the
      document's light counter (seq); its name is the call's own or light<seq> (S70, scene_doc._light_name)
  remove_light(name), clear_lights()               remove slots (scene_doc); nothing of their own in the spec

THE SPEC (spec_of; canonical JSON is the part key's input)
  {'version': VERSION,
   'world': {'kind': 'hdri', 'hdri_id', 'md5', 'rotation_deg', 'strength', 'whitebalance_k', 'class', 'files_hash',
             'manifest_sha256', 'subset_sha256'}
          | {'kind': 'grey', 'level', 'rgb'},
   'lights': [{'name', 'kind', 'azimuth_deg', 'elevation_deg', 'distance_m', 'size_m', 'power_w', 'colour_k',
               'reference_k', 'rgb', 'colour_from', 'colour_model'}, ...] in seq order}
  Every value resolved: defaults filled; colour_k 'white' -> None; gel_rgb 'none' -> rgb None; colour_from 'none' ->
  None; reference_k 'scene' -> the HDRI row's whitebalance_k, else 6500.0 (always a number: S69, api.json's note);
  colour_model 'bradford' on every light (S69; env_draw v5's COLOUR_MODEL). Numbers are floats. A defaults-only call
  gives the spec of no call; an explicit default the spec of an omitted one.
  No world is refused (S37: no hidden default; the start document sets one).

THE START ENV: START_CALLS, the studio rig as api calls: env_draw.rig_calls('studio', 20.0) (M0's az_offset_deg
20) as one set_grey_world and three add_light 'softbox' calls named rig_studio_key / _fill / _rim, gel_rgb white.
P6 writes them into the silent start transaction; the agent may change the world or remove any of the lights.
"""
import hashlib
import json
import math
import random

VERSION = 'env_v1'
MH_ENV_COMMIT = '7b9ae9933ca775bcc096bcae7826f6a1d34724c5'     # mh_env fix 8 SHOULD 1 + B1 (main)
# stage C review MUST 1: the worker pins mh_env's git TREE id (git rev-parse <commit>:mh_env), computed from the files
# on any host (worker.git_tree_id: no .git needed; every box gets code by git archive). The records keep
# mh_env_commit = MH_ENV_COMMIT; on main, MH_ENV_COMMIT:mh_env must be MH_ENV_TREE (m1_env_pin_main_test).
MH_ENV_TREE = 'c5d1eb8fe52c2852301447ff6577d3460ed89491'     # git tree id of this repository's mh_env folder
# Q1: the drawable manifest a server starts with (scene_server/tools/build_hdri_manifest.py; the laptop's copy in
# HDRI_MANIFEST_DIR; a box gets the folder in its bundle). The pin is the manifest file's sha256; the manifest pins
# its subset. Re-pinned whenever the builder, the frozen set, the catalogue or the H3 / people pins change.
HDRI_MANIFEST_SHA256 = '63f0221af15cc666b30b7cbb950804bd3f44a574ef43ad585fe7ea7d8af496fb'
HDRI_MANIFEST_DIR = '/data/chargen_data/server_env/hdri_manifest_63f0221a'
HDRI_MANIFEST_NAME = 'hdri_manifest.json'
NEUTRAL_K = 6500.0              # mh_env env_draw.NEUTRAL_K (= serverlib wb_rule.NEUTRAL_K)
COLOUR_MODEL = 'bradford'       # mh_env env_draw.COLOUR_MODEL (env_version v5)
MAX_LIGHTS = 8                  # proto server.MAX_LIGHTS
MAX_STR = 64                    # proto server.MAX_STR
FACE_BOX = (0.5, 0.45, 0.18)    # mh_env env_draw.FACE_BOX (the meter's face box; S72: the server meters 'incident')
EV_CLIP = 10.0                  # mh_env camera_exposure clips the EV to +-10 (S72: ev_clipped)
# The exposure noise of a shot. Until 22 Nov 2026 mh_env's own (sigma 0.3, +-0.7 stops): with incident metering that
# left medium and deep skin under weak light too dark in several R3b reference photos. Narrowed, with a floor: a shot
# is never more than EPS_FLOOR_EV under its metered exposure (a shot record keeps its own eps, so replays are exact).
EPS_SIGMA_EV, EPS_CLIP_EV, EPS_FLOOR_EV = 0.2, 0.5, -0.2
ENV_VERSION = 'env_draw v5 (2026-11-11, fix4)'     # mh_env env_draw.ENV_VERSION, exactly (the shot record's env_version)
ROWS = ('env.set_hdri', 'env.set_grey_world', 'env.add_light', 'env.remove_light', 'env.clear_lights')
WORLD_ROWS = ('env.set_hdri', 'env.set_grey_world')
ARGS = {'env.set_hdri': ('hdri_id', 'rotation_deg', 'strength'),
        'env.set_grey_world': ('level', 'rgb'),
        'env.add_light': ('kind', 'azimuth_deg', 'elevation_deg', 'distance_m', 'size_m', 'power_w', 'colour_k',
                          'reference_k', 'gel_rgb', 'colour_from', 'name'),
        'env.remove_light': ('name',), 'env.clear_lights': ()}
# api.json's defaults (None: required); test E-1 checks them and RANGES against api.json
DEFAULTS = {'env.set_hdri': {'hdri_id': None, 'rotation_deg': 0.0, 'strength': 1.0},
            'env.set_grey_world': {'level': 0.35, 'rgb': [0.5, 0.5, 0.52]},
            'env.add_light': {'kind': None, 'azimuth_deg': 0.0, 'elevation_deg': 10.0, 'distance_m': 1.5,
                              'size_m': 0.5, 'power_w': None, 'colour_k': 'white', 'reference_k': 'scene',
                              'gel_rgb': 'none', 'colour_from': 'none', 'name': 'auto'}}
RANGES = {('env.set_hdri', 'rotation_deg'): (0.0, 360.0), ('env.set_hdri', 'strength'): (0.25, 4.0),
          ('env.set_grey_world', 'level'): (0.0, 1.0), ('env.set_grey_world', 'rgb'): (0.0, 1.0),
          ('env.add_light', 'azimuth_deg'): (-180.0, 180.0), ('env.add_light', 'elevation_deg'): (-60.0, 90.0),
          ('env.add_light', 'distance_m'): (0.35, 10.0), ('env.add_light', 'size_m'): (0.01, 2.5),
          ('env.add_light', 'power_w'): (0.1, 10000.0), ('env.add_light', 'colour_k'): (1800.0, 10000.0),
          ('env.add_light', 'reference_k'): (2000.0, 20000.0), ('env.add_light', 'gel_rgb'): (0.0, 2.0)}
KINDS = ('window', 'ceiling', 'pendant', 'lamp', 'screen', 'ring', 'flash', 'street_lamp', 'shop_window', 'fill',
         'softbox')
COLOUR_FROM = ('none', 'hdri_mean')
LIGHT_KEYS = ('name', 'kind', 'azimuth_deg', 'elevation_deg', 'distance_m', 'size_m', 'power_w', 'colour_k',
              'reference_k', 'rgb', 'colour_from', 'colour_model')

# Q6: env_draw.rig_calls('studio', 20.0) as api calls (test E-6 compares them with mh_env's, number for number)
START_AZ_OFFSET_DEG = 20.0
START_CALLS = (
    ('env.set_grey_world', {'level': 0.35, 'rgb': [0.5, 0.5, 0.52]}),
    ('env.add_light', {'kind': 'softbox', 'azimuth_deg': 60.0, 'elevation_deg': 35.0, 'distance_m': 0.9,
                       'size_m': 0.4, 'power_w': 17.1, 'gel_rgb': [1.0, 1.0, 1.0], 'name': 'rig_studio_key'}),
    ('env.add_light', {'kind': 'softbox', 'azimuth_deg': -35.0, 'elevation_deg': 15.0, 'distance_m': 0.9,
                       'size_m': 0.4, 'power_w': 5.985, 'gel_rgb': [1.0, 1.0, 1.0], 'name': 'rig_studio_fill'}),
    ('env.add_light', {'kind': 'softbox', 'azimuth_deg': -180.0, 'elevation_deg': 40.0, 'distance_m': 0.9,
                       'size_m': 0.4, 'power_w': 10.26, 'gel_rgb': [1.0, 1.0, 1.0], 'name': 'rig_studio_rim'}),
)


class EnvRefused(ValueError):
    """The document's env cannot be built as written (materialize is refused). agent_text: the words the agent may
    read (they name its own arguments and the allowed values only)."""

    def __init__(self, msg, agent_text=None):
        super().__init__(msg)
        self.agent_text = agent_text if agent_text is not None else msg


def start_calls():
    """Q6: the start env's api calls, fresh copies (P6's silent start transaction writes them in this order)."""
    return [(n, json.loads(json.dumps(kw))) for n, kw in START_CALLS]


def unknown_hdri_text(hdri_id, nearest_suffix=''):
    """The ONE text for an hdri_id that is not a manifest row, whatever the reason (an unknown id, a reserved one, a
    people-flagged one): the proto request layer's catalogue text (proto/server.py _prim), so the backend's and the
    worker's checks say what the request layer says. nearest_suffix: the proto's nearest() over the manifest's ids."""
    return (f'env.set_hdri: hdri_id={str(hdri_id)[:MAX_STR]!r} is not in the catalogue (find(kind="hdri") lists '
            f'names){nearest_suffix}')


def _real(v, name):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise EnvRefused(f'env: {name} is not a finite number', f'env: {name} is not a finite number')
    return float(v)


def _ranged(row, arg, v):
    x = _real(v, f'{row} {arg}')
    lo, hi = RANGES[(row, arg)]
    if not lo <= x <= hi:
        raise EnvRefused(f'env: {row} {arg}={x!r} is outside {lo:g}-{hi:g}')
    return x


def _rgb(row, arg, v):
    if not (isinstance(v, (list, tuple)) and len(v) == 3):
        raise EnvRefused(f'env: {row} {arg} is not exactly 3 numbers')
    return [_ranged(row, arg, x) for x in v]


def _args(name, kw):
    if not isinstance(kw, dict):
        raise EnvRefused(f"env: {name}'s slot is not a set of keyword arguments")
    extra = sorted(str(k) for k in kw if k not in ARGS[name])
    if extra:
        raise EnvRefused(f'env: {name} has an argument api.json does not define: {extra[0][:40]!r}')
    a = dict(DEFAULTS[name])
    a.update(kw)
    for k, v in a.items():
        if v is None:
            raise EnvRefused(f'env: {name} has no {k} (it has no default)')
    return a


def light_name(key, kw):
    """scene_doc._light_name: the call's own name, or light<seq> for 'auto' (the document's counter)."""
    nm = kw.get('name', 'auto')
    if nm in (None, 'auto'):
        sel = key[1]
        if not (len(sel) == 1 and sel[0][0] == 'n' and type(sel[0][1]) is int):
            raise EnvRefused('env: an env.add_light slot has no light counter')
        return f'light{sel[0][1]}'
    if not isinstance(nm, str) or not nm or len(nm) > MAX_STR:
        raise EnvRefused('env: an env.add_light name is not a short string')
    return nm


def world_of(slots, manifest):
    """The world spec from the document's one world slot."""
    got = [(k, kw) for k, kw in slots.items() if k[0] in WORLD_ROWS]
    if len(got) > 1:
        raise EnvRefused('env: the document holds two world slots (set_hdri and set_grey_world fill one slot)')
    if not got:
        raise EnvRefused('env: no world is set (no env.set_hdri or env.set_grey_world in the document; the start '
                         'document sets one)')
    (name, sel), kw = got[0]
    if sel != ():
        raise EnvRefused(f'env: {name} has a selector it does not take')
    a = _args(name, kw)
    if name == 'env.set_grey_world':
        return {'kind': 'grey', 'level': _ranged(name, 'level', a['level']), 'rgb': _rgb(name, 'rgb', a['rgb'])}
    row = manifest.row(a['hdri_id']) if manifest is not None else None
    if row is None:
        raise EnvRefused('env: the document names an hdri_id that is not a manifest row',
                         unknown_hdri_text(a['hdri_id']))
    wb = row['whitebalance_k']
    return {'kind': 'hdri', 'hdri_id': row['id'], 'md5': row['md5'],
            'rotation_deg': _ranged(name, 'rotation_deg', a['rotation_deg']),
            'strength': _ranged(name, 'strength', a['strength']),
            'whitebalance_k': None if wb is None else float(wb), 'class': row['class'],
            'files_hash': row['files_hash'], 'manifest_sha256': manifest.sha256,
            'subset_sha256': manifest.subset['sha256']}


def reference_of(world):
    """reference_k 'scene': the HDRI row's whitebalance_k, else 6500 K (a grey world, or an HDRI without one)."""
    if world['kind'] == 'hdri' and world.get('whitebalance_k') is not None:
        return float(world['whitebalance_k'])
    return NEUTRAL_K


def light_of(key, kw, world):
    """One add_light slot as mh_env's resolved light (LIGHT_KEYS)."""
    n = 'env.add_light'
    a = _args(n, kw)
    if a['kind'] not in KINDS:
        raise EnvRefused(f'env: env.add_light kind {str(a["kind"])[:40]!r} is not one of {", ".join(KINDS)}')
    if a['colour_from'] not in COLOUR_FROM:
        raise EnvRefused(f'env: env.add_light colour_from {str(a["colour_from"])[:40]!r} is not none or hdri_mean')
    ck = None if a['colour_k'] == 'white' else _ranged(n, 'colour_k', a['colour_k'])
    rgb = None if a['gel_rgb'] == 'none' else _rgb(n, 'gel_rgb', a['gel_rgb'])
    if rgb is not None and ck is not None:
        raise EnvRefused('env: env.add_light gel_rgb with colour_k (one colour: a gel or a blackbody)')
    ref = reference_of(world) if a['reference_k'] == 'scene' else _ranged(n, 'reference_k', a['reference_k'])
    return {'name': light_name(key, kw), 'kind': a['kind'], 'azimuth_deg': _ranged(n, 'azimuth_deg', a['azimuth_deg']),
            'elevation_deg': _ranged(n, 'elevation_deg', a['elevation_deg']),
            'distance_m': _ranged(n, 'distance_m', a['distance_m']), 'size_m': _ranged(n, 'size_m', a['size_m']),
            'power_w': _ranged(n, 'power_w', a['power_w']), 'colour_k': ck, 'reference_k': ref, 'rgb': rgb,
            'colour_from': None if a['colour_from'] == 'none' else a['colour_from'], 'colour_model': COLOUR_MODEL}


def _seq(key):
    sel = key[1]
    if not (len(sel) == 1 and sel[0][0] == 'n' and type(sel[0][1]) is int):
        raise EnvRefused('env: an env.add_light slot has no light counter')
    return sel[0][1]


def spec_of(slots, manifest):
    """The env spec (module docstring) from Document.slots and the drawable manifest (hdri_manifest.Manifest; None
    on a server without one: then only a grey world builds). Raises EnvRefused (materialize is refused)."""
    for (name, _sel) in slots:
        if name.startswith('env.') and name not in ('env.set_hdri', 'env.set_grey_world', 'env.add_light'):
            raise EnvRefused(f'env: the document has an env slot this server does not build: {name[:60]}')
    world = world_of(slots, manifest)
    keys = sorted((k for k in slots if k[0] == 'env.add_light'), key=_seq)
    if len(keys) > MAX_LIGHTS:
        raise EnvRefused(f'env: the document holds {len(keys)} lights, more than {MAX_LIGHTS}')
    lights = [light_of(k, slots[k], world) for k in keys]
    names = [x['name'] for x in lights]
    if len(set(names)) != len(names):
        raise EnvRefused('env: two lights of the document have one name')
    return {'version': VERSION, 'world': world, 'lights': lights}


def calls_of(spec):
    """The mh_env calls of a spec, in env_draw's record form ({'tool', 'args'}; env.lights_clear, the world, the
    lights in order): what the worker runs through EnvPrims.table(), and what the parity test compares with a
    record's env calls. env.hdri runs with EnvPrims' defaults for map_resolution (1024) and pack (True), as the
    pilot's replay did; an env.light names colour_from only when it is set (the records' form)."""
    w = spec['world']
    out = [{'tool': 'env.lights_clear', 'args': {}}]
    if w['kind'] == 'hdri':
        out.append({'tool': 'env.hdri', 'args': {'hdri_id': w['hdri_id'], 'md5': w['md5'],
                                                 'rotation_deg': w['rotation_deg'], 'strength': w['strength']}})
    else:
        out.append({'tool': 'env.world_grey', 'args': {'level': w['level'], 'rgb': list(w['rgb'])}})
    for x in spec['lights']:
        a = {k: x[k] for k in LIGHT_KEYS if k != 'colour_from'}
        a['rgb'] = None if x['rgb'] is None else list(x['rgb'])
        if x['colour_from'] is not None:
            a['colour_from'] = x['colour_from']
        out.append({'tool': 'env.light', 'args': a})
    return out


SPEC_META = ('part', 'up', 'key')      # what cache.with_keys adds to a part spec (never part of env_spec_sha256)


def canonical(spec):
    return json.dumps(spec, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def env_spec_sha256(spec):
    """The env spec's own sha256 (the P4 seam: the shot record's env_spec_sha256): canonical JSON of spec_of's dict,
    with the part key's 'part', 'up' and 'key' left out (so the same env on another face hashes the same; the part
    key, which holds the face key, does not)."""
    return hashlib.sha256(canonical({k: v for k, v in spec.items() if k not in SPEC_META})).hexdigest()


spec_sha256 = env_spec_sha256


def eps_of(shot_key):
    """eps for a shot (P4 owns the shot key): env_meter.draw_eps on random.Random(seed), the seed the first 8
    bytes of sha256(b'chargen p3 eps v1|' + canonical(shot_key)). A pure function of the shot key (S37)."""
    seed = int.from_bytes(hashlib.sha256(b'chargen p3 eps v1|' + canonical(shot_key)).digest()[:8], 'big')
    rng = random.Random(seed)
    return round(max(EPS_FLOOR_EV, min(EPS_CLIP_EV, rng.gauss(0.0, 0.3) * EPS_SIGMA_EV / 0.3)), 4)


def meter(prims, cam_yaw, cam_pitch, eps):
    """stage_meter's env half (draft 2 section 4.5): EnvPrims.camera_exposure('incident') at the card the camera
    faces (card_az = cam_yaw, card_el = cam_pitch, explicit), with eps; mh_env runs its light check first. Returns
    ev, ev_meter (mh_env's metered EV before eps and the clip), eps, face_box, ev_clipped (S72: ev_meter + eps beyond
    +-EV_CLIP, which mh_env clips), E, E_world, E_lights, metered and the call in the record form."""
    out = prims.camera_exposure(mode='incident', eps_ev=float(eps), face_box=FACE_BOX, card_az_deg=float(cam_yaw),
                                card_el_deg=float(cam_pitch))
    st = out['set']
    return {'ev': st['ev'], 'ev_meter': st['ev_meter'], 'eps': float(eps), 'face_box': list(FACE_BOX),
            'ev_clipped': abs(st['ev_meter'] + float(eps)) > EV_CLIP, 'E': st['E'], 'E_world': st['E_world'],
            'E_lights': list(st['E_lights']), 'metered': st['metered'], 'call': {'tool': out['tool'], 'args': out['args']}}


def replay(prims, ev, eps, cam_yaw, cam_pitch, ev_meter, ev_clipped):
    """Replay: camera_exposure with the recorded ev sets it and never meters (mh_env still runs its light check). The
    recorded ev_meter and ev_clipped pass through as recorded (stage C review SHOULD 1: a replayed shot keeps the
    metered shot's ev group)."""
    if not isinstance(ev_clipped, bool):
        raise TypeError('replay: ev_clipped is the recorded bool')
    out = prims.camera_exposure(mode='incident', ev=float(ev), eps_ev=float(eps), face_box=FACE_BOX,
                                card_az_deg=float(cam_yaw), card_el_deg=float(cam_pitch))
    return {'ev': out['set']['ev'], 'ev_meter': float(ev_meter), 'eps': float(eps), 'ev_clipped': ev_clipped,
            'metered': out['set']['metered'], 'call': {'tool': out['tool'], 'args': out['args']}}


# stage C review MUST 2 (the 08:51 ruling: "A grey world has level and rgb, and no hdri_* or stats keys"; rotation_deg
# and strength are an HDRI's only): the exact key sets of shot_fields, by world kind
SHOT_KEYS_COMMON = ('world_kind', 'reference_k', 'manifest_sha256', 'env_version', 'mh_env_commit', 'colour_model',
                    'env_spec_sha256', 'lights', 'ev', 'ev_meter', 'eps', 'face_box', 'ev_clipped', 'metered',
                    'n_lights_built')
SHOT_KEYS_HDRI = ('hdri_id', 'hdri_md5', 'hdri_files_hash', 'rotation_deg', 'strength', 'stats_sha256', 'stats_label',
                  'stats_subset_sha256')
SHOT_KEYS_GREY = ('level', 'rgb')


def shot_fields(body, state, metered, manifest, mh_env_commit):
    """The env fields of the shot record (draft 2 section 4.6; P4 writes the record): from the env spec (body), the
    EnvPrims state of its build, a meter or replay result and the manifest the worker holds. Exactly SHOT_KEYS_COMMON
    plus SHOT_KEYS_HDRI (an HDRI world) or SHOT_KEYS_GREY (a grey world). metered must hold ev, ev_meter, eps,
    ev_clipped (a bool) and metered: no defaults."""
    w = body['world']
    if not isinstance(metered['ev_clipped'], bool):
        raise TypeError('shot_fields: ev_clipped is not a bool')
    out = {'world_kind': w['kind'], 'reference_k': reference_of(w), 'manifest_sha256': manifest.sha256,
           'env_version': ENV_VERSION, 'mh_env_commit': mh_env_commit, 'colour_model': COLOUR_MODEL,
           'env_spec_sha256': env_spec_sha256(body),
           'lights': [{k: x[k] for k in ('name', 'kind', 'azimuth_deg', 'elevation_deg', 'distance_m', 'size_m',
                                         'power_w', 'colour_k', 'reference_k', 'rgb', 'colour_from',
                                         'colour_model')} for x in body['lights']],
           'ev': metered['ev'], 'ev_meter': metered['ev_meter'], 'eps': metered['eps'], 'face_box': list(FACE_BOX),
           'ev_clipped': metered['ev_clipped'], 'metered': metered['metered'], 'n_lights_built': len(state['lights'])}
    if w['kind'] == 'hdri':
        out.update({'hdri_id': w['hdri_id'], 'hdri_md5': w['md5'], 'hdri_files_hash': w['files_hash'],
                    'rotation_deg': w['rotation_deg'], 'strength': w['strength'],
                    'stats_sha256': manifest.sources['frozen_sha256'], 'stats_label': 'frozen',
                    'stats_subset_sha256': manifest.subset['sha256']})
    elif w['kind'] == 'grey':
        out.update({'level': w['level'], 'rgb': list(w['rgb'])})
    else:
        raise ValueError(f"shot_fields: world kind {w['kind']!r}")
    return out


def set_hdri_result(row, valid_kelvin):
    """env.set_hdri's reply (api.json returns {ok, class, whitebalance_k, valid_kelvin, files_hash}; S71) from the
    manifest row, without Blender. valid_kelvin: serverlib wb_rule.valid_kelvin (the caller passes the function, so
    this module imports no serverlib)."""
    wb = row['whitebalance_k']
    lo, hi = valid_kelvin(wb)
    return {'ok': True, 'class': row['class'], 'whitebalance_k': None if wb is None else float(wb),
            'valid_kelvin': [lo, hi], 'files_hash': row['files_hash']}


def find_norm(s):
    """find('hdri')'s matching form of a query, an id or a class: lower-cased (str.lower; not str.casefold) with '_'
    read as ' ' (coordinator ruling, 16 Nov 2026: 'park nature', 'PARK_Nature' and 'park_nature' find the same rows)."""
    return s.lower().replace('_', ' ')


def find_hdri(manifest, query):
    """find(kind='hdri'): [[id, '<class> HDRI (env.set_hdri)']] of the manifest rows whose id or class holds the
    query, all three in find_norm's form (case and '_' / ' ' ignored), in id order. Reads the manifest only: an id that
    is not a row is never listed. The proto caps one find at 8 results."""
    q = find_norm(query or '') if isinstance(query, str) else ''
    row = lambda i: [i, f'{manifest.rows[i]["class"]} HDRI (env.set_hdri)']          # noqa: E731
    # 22 Nov 2026 (R3b): the ids whose NAME holds the query first, then the ids only its class matches (the 8
    # shown were all class matches in id order: "beach" showed no id named beach)
    named = [i for i in manifest.ids if q and q in find_norm(i)]
    rest = [i for i in manifest.ids if i not in set(named) and q in find_norm(manifest.rows[i]['class'])]
    if not named and not rest and len(q.split()) > 1:
        # Round A: a class and a word of the name ("park nature path"): the rows that hold EVERY word of
        # the query, in the id or in the class. Only where the whole query matched nothing, so every earlier listing
        # is the one it was.
        words = q.split()
        rest = [i for i in manifest.ids
                if all(w in find_norm(i) or w in find_norm(manifest.rows[i]['class']) for w in words)]
    return [row(i) for i in named + rest]
