"""The camera part and the shot rules, authority side (P4; BUILD_PLAN M1 camera + shot; R2 rulings P4 Q1-Q10 (16 Nov
2026), the H3 code final check ("P4 must call view_zone, or pass the registered band explicitly, never a literal
band"), P4 Q4's camera_zone ruling and P3's draft 2 section 4.6 names). chargen scene_server/prim.

Pure: hashlib, json and math at import time. The band and white-balance functions import serverlib's hdri_rule and
wb_rule when they are called (the authority has serverlib on sys.path; the Blender worker imports this module for
view_dir, apply_floor, the keys and numpy_text only, and never calls them).

THE ROWS (api.json camera.*; scene_doc.Document slots, one per row, no selector; a partial call keeps the arguments
it leaves out; a missing slot is the row's default)
  set_view(yaw_deg +-95, pitch_deg +-30, roll_deg +-15)     the orbit of the FRONT view (0, 0 = straight in front;
                                    + yaw = the subject's left, the generator's sign)
  set_lens(focal_mm 24-200, 85)     set_aperture(fstop 1.4-22, 5.6; dof, True)
  set_framing(face_frac 0.15-0.7, 0.36; face_y 0.3-0.6, 0.45; offset_x +-0.3, 0)
  set_white_balance(kelvin 1800-50000 or 'scene'; tint_offset +-20, 0)    set_ev_offset(ev +-2, 0)
Replies are None ({ok}) for every row (as O17): mm_per_px, face_frac_applied and ev_total need Blender
and go in the shot record; set_white_balance gets a call-time note with the asked and the applied kelvin.

VIEWS: a render view's direction = the set_view slot composed with the named view's yaw:
  yaw = normalise(slot yaw + VIEW_YAW[view]) to (-180, 180]; pitch and roll = the slot's.
  close:<part> stays refused (P4 Q9); match:<ref id> renders a reference's recorded shot (MATCH_* below).

THE H3 BAND (G26, exit 9): every zone is hdri_rule.camera_zone(yaw, pitch) (the registered band and margin, read from
the sha-checked registration alone; P4 Q4), head turn the identity. 'band' is refused in every mode; 'margin' is
allowed and logged (the shot record's h3 block) only in MARGIN_MODES, the agent's own live choices and their rebuild
('agent', 'rebuild'), and refused in every other mode (builder-written views, mode 'generator'; review fix 6: an
unknown mode is refused too, never let through). A registration that cannot be checked makes every view 'band' (fail
closed); a zone answer that is not 'clear' or 'margin' is refused.

S56 (held framing): the backend holds the face frame (ctr, span, eyes) and the S62 floors that the worker resolved at
the first render after the camera slots or the world kind changed (held_key); the camera spec carries it, so a face
edit never moves the camera.

S62 (bust edge): FLOOR_POLICY 'report' (option c) for M1 and R3a: the floor, raised and edge_in_frame
go in every record and face_frac is untouched. 'clamp' (a: max(asked, floor x (1 + 2 / H_px)), Q10's inset) waits for
P7's bust cap (a separate, ruled change); 'clamp_capped' (b) caps that at 0.7. Grey-world shots are never clamped.
"""
import hashlib
import json
import math

VERSION = 'camera_v1'
RECORD_VERSION = 'shot_m1_v1'
ROWS = {
    'camera.set_view': ('yaw_deg', 'pitch_deg', 'roll_deg'),
    'camera.set_lens': ('focal_mm',),
    'camera.set_aperture': ('fstop', 'dof'),
    'camera.set_framing': ('face_frac', 'face_y', 'offset_x'),
    'camera.set_white_balance': ('kelvin', 'tint_offset'),
    'camera.set_ev_offset': ('ev',),
}
DEFAULTS = {'yaw_deg': 0.0, 'pitch_deg': 0.0, 'roll_deg': 0.0, 'focal_mm': 85.0, 'fstop': 5.6, 'dof': True,
            'face_frac': 0.36, 'face_y': 0.45, 'offset_x': 0.0, 'kelvin': 'scene', 'tint_offset': 0.0, 'ev': 0.0}
RANGES = {'yaw_deg': (-95.0, 95.0), 'pitch_deg': (-30.0, 30.0), 'roll_deg': (-15.0, 15.0), 'focal_mm': (24.0, 200.0),
          'fstop': (1.4, 22.0), 'face_frac': (0.15, 0.7), 'face_y': (0.3, 0.6), 'offset_x': (-0.3, 0.3),
          'kelvin': (1800.0, 50000.0), 'tint_offset': (-20.0, 20.0), 'ev': (-2.0, 2.0)}
SLOT_KEYS = tuple(DEFAULTS)
ASPECT = '3:4'                       # every M1 view (P0/P1 384x512, P2 768x1024: one frame)
VIEW_YAW = {'front': 0.0, 'left34': 35.0, 'right34': -35.0, 'left90': 90.0, 'right90': -90.0}   # = worker.VIEW_YAW
FLOOR_POLICIES = ('report', 'clamp', 'clamp_capped')
FLOOR_POLICY = 'report'              # ruling P4 Q1: option (c) until P7's bust cap lands (then (a), a ruled change)
FACE_FRAC_MAX = 0.7                  # api.json camera.set_framing's top (option (b)'s cap)
INSET_PX = 2.0                       # ruling P4 Q10: the clamp lands two pixels inside the floor
NEUTRAL_K = 6500.0                   # = wb_rule.NEUTRAL_K = mh_env env_draw.NEUTRAL_K
COLOUR_MODEL = 'bradford'            # S69
STATS_LABEL = 'frozen'               # mh_env resolve_stats: P3's strict frozen mode
EPS_SALT = b'chargen p3 eps v1|'     # P3 draft 2 section 4.5: the eps seed's prefix
WORLD_KINDS = ('rig', 'grey', 'hdri')
REPLAY_KEYS = ('world_kind', 'hdri_md5', 'env_version', 'mh_env_commit')     # a record replays only on its own env
DIR_TOL_DEG = 1e-4                   # the post-render direction check (float32 camera location)
MODES = ('agent', 'generator', 'rebuild')    # BlenderBackend refuses any other mode (review fix 6)
MARGIN_MODES = ('agent', 'rebuild')  # the modes whose views may sit in the H3 margin (logged); every other refuses
# match:<ref id> (ruled 16 Nov 09:16 and 09:20; P3's answer 09:2x). A match render is the current head under the
# reference's RECORDED shot: its camera (pose and intrinsics; the pixel size is the call's tier), its env rebuilt from
# the record's env_spec through the worker's one env build step, and its EV, white balance and meter values copied
# (never re-metered on the agent's head). Lights are placed relative to the face centre of the head being rendered
# (P3: same az, el and distance from the current face, not the reference's world positions): the same lighting
# relative to the face. MATCH_COPY is what the match record copies from the reference verbatim (S57 compares
# shot_key, camera, light and ev); MATCH_NEED is what a reference's record must hold.
MATCH_COPY = ('view_dir', 'camera', 'camera10', 'held', 'wb', 'ev', 'ev_meter', 'eps', 'ev_offset', 'ev_clipped',
              'face_box', 'light', 'shot_key', 'kelvin_applied', 'reference_k', 'colour_model',
              'blender_temperature_k', 'blender_tint', 'env_spec', 'env_spec_sha256', 'face_frac_asked',
              'face_frac_applied', 'n_lights_built')
# P3's rebase: keys copied and verified only when the reference holds them (P4-era references have none;
# a P3 worker writes n_lights_built on every P3 world, in P12's light group). Never in MATCH_NEED.
MATCH_IF_HELD = ('n_lights_built',)
MATCH_NEED = ('version', 'view_dir', 'camera', 'camera10', 'held', 'wb', 'ev', 'ev_meter', 'eps', 'ev_offset',
              'ev_clipped', 'light', 'shot_key', 'kelvin_applied', 'blender_temperature_k', 'blender_tint',
              'env_spec', 'env_spec_sha256', 'world_kind', 'reference_k', 'colour_model', 'env_version',
              'mh_env_commit')
# what the worker's match render must reproduce from the reference's record, checked after the render (review fix 3):
# every field the worker writes of S57's camera group and of P12's light and ev groups (shot_m1_v1 in P12's rules:
# blender_temperature_k and blender_tint included), and the shot key. The rest of the light group (the env block's
# section 4.6 fields) the backend copies from the record after the integrity check compared them with this
# server's own env build of the record's env_spec.
MATCH_VERIFY = ('view_dir', 'camera', 'camera10', 'held', 'shot_key', 'light', 'wb', 'kelvin_applied', 'reference_k',
                'colour_model', 'blender_temperature_k', 'blender_tint', 'env_spec', 'env_spec_sha256', 'ev',
                'ev_meter', 'eps', 'ev_offset', 'ev_clipped',
                'n_lights_built')       # P3's rebase: absent on both sides for a reference that does not hold it
ENV_KEYS = ('world_kind', 'reference_k', 'colour_model', 'env_version', 'mh_env_commit', 'lights', 'hdri_id',
            'hdri_md5', 'hdri_files_hash', 'stats_subset_sha256', 'stats_sha256', 'stats_label', 'manifest_sha256',
            'rotation_deg', 'strength', 'level', 'rgb')
# P3's cheap equality (09:2x): the record's env_spec world against the record's own section 4.6 fields
SPEC_RECORD_PAIRS = (('md5', 'hdri_md5'), ('files_hash', 'hdri_files_hash'), ('manifest_sha256', 'manifest_sha256'),
                     ('subset_sha256', 'stats_subset_sha256'), ('hdri_id', 'hdri_id'),
                     ('rotation_deg', 'rotation_deg'), ('strength', 'strength'))


class CameraRefused(ValueError):
    """A camera call, render view or record the server refuses; the text may reach the agent (its own values and the
    registered band only)."""


# ---------------------------------------------------------------------------------------------- slots
def _real(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def check_slots(cs):
    """None, or the first problem of a resolved slot dict (every key, the api ranges, kelvin 'scene' or a number)."""
    if not isinstance(cs, dict) or set(cs) != set(SLOT_KEYS):
        return 'camera: the slots are not the twelve camera arguments'
    for k in SLOT_KEYS:
        v = cs[k]
        if k == 'dof':
            if not isinstance(v, bool):
                return 'camera: dof is True or False'
            continue
        if k == 'kelvin' and v == 'scene':
            continue
        lo, hi = RANGES[k]
        if not _real(v) or not lo <= v <= hi:
            return f'camera: {k} {str(v)[:24]} is outside {lo:g} to {hi:g}'
    return None


def slots_of(doc_slots):
    """The resolved camera slots (DEFAULTS, then each camera row's slot) from Document.slots. Fail closed: a camera
    slot with a selector, an unknown row or argument, or a value outside the api range raises CameraRefused."""
    cs = dict(DEFAULTS)
    for (name, sel), kw in sorted(((k, v) for k, v in (doc_slots or {}).items() if k[0].startswith('camera.')),
                                  key=lambda kv: kv[0][0]):
        if name not in ROWS or sel != ():
            raise CameraRefused(f'camera: the document has a camera slot this server does not build: {name[:60]}')
        for a, v in kw.items():
            if a not in ROWS[name]:
                raise CameraRefused(f'camera: {name} has no argument {str(a)[:40]}')
            cs[a] = float(v) if _real(v) and a != 'dof' else v
    bad = check_slots(cs)
    if bad:
        raise CameraRefused(bad)
    return cs


def norm_yaw(y):
    y = math.fmod(float(y), 360.0)
    if y > 180.0:
        y -= 360.0
    elif y <= -180.0:
        y += 360.0
    return y


def view_dir(cs, view):
    """{'yaw', 'pitch', 'roll'} in degrees of a named view under the slots."""
    if view not in VIEW_YAW:
        raise CameraRefused(f'render: view {str(view)[:64]!r} is not one of {", ".join(VIEW_YAW)}')
    return {'yaw': norm_yaw(float(cs['yaw_deg']) + VIEW_YAW[view]), 'pitch': float(cs['pitch_deg']),
            'roll': float(cs['roll_deg'])}


def photostyle_spec(cs, d, face_frac=None):
    """The spec photostyle._camera takes (the generator's code path) for a direction d and the slots."""
    return {'kind': 'camera', 'focal_mm': float(cs['focal_mm']), 'fstop': float(cs['fstop']), 'aspect': ASPECT,
            'yaw': float(d['yaw']), 'pitch': float(d['pitch']), 'roll': float(d['roll']),
            'face_frac': float(cs['face_frac'] if face_frac is None else face_frac), 'offset_x': float(cs['offset_x']),
            'face_y': float(cs['face_y'])}


# ---------------------------------------------------------------------------------------------- the H3 band
def zone(yaw, pitch):
    """(zone, margin_deg, why) from hdri_rule.camera_zone: the registered band, read from the registration alone."""
    import hdri_rule
    return hdri_rule.camera_zone(yaw, pitch)


def band_text():
    """The band in words, from the registration (never a literal band)."""
    import hdri_rule
    st, _why = hdri_rule._h3_camera()
    if st is None:
        return ('the held-out view band cannot be checked on this server, so every view is refused (fail closed)')
    lo, hi, pm = st['band']
    return f'views with {lo:g}° <= |yaw| <= {hi:g}° at |pitch| <= {pm:g}° are refused (held out)'


def margin_deg_registered():
    import hdri_rule
    st, _why = hdri_rule._h3_camera()
    return None if st is None else st['min_margin']


def check_zone(yaw, pitch, mode, what):
    """(zone, margin) of a direction, or CameraRefused: 'band' always; 'margin' in every mode but MARGIN_MODES
    (builder-written views keep the margin, M4 exit 12; an unknown mode is refused, review fix 6). A zone function
    that raises, or answers anything but 'clear' or 'margin', is a refusal too (fail closed)."""
    try:
        z, m, _why = zone(yaw, pitch)
    except Exception as e:                      # fail closed: never answer 'clear' on an error
        raise CameraRefused(f'{what}: the held-out view band could not be checked ({type(e).__name__}); the call '
                            f'changed nothing')
    if z == 'band':
        raise CameraRefused(f'{what}: yaw {yaw:g}° and pitch {pitch:g}° are in the held-out view band: '
                            f'{band_text()}; the call changed nothing')
    if z == 'margin' and mode not in MARGIN_MODES:
        raise CameraRefused(f'{what}: yaw {yaw:g}° and pitch {pitch:g}° lie {m:.2f}° from the held-out view band, '
                            f'inside its {margin_deg_registered():g}° margin; builder-written views keep the margin; '
                            f'the call changed nothing')
    if z not in ('margin', 'clear'):
        raise CameraRefused(f'{what}: the held-out view band gave no zone; the call changed nothing')
    return z, m


def dir_of_location(location, ctr):
    """(yaw, pitch) in degrees of the camera at location looking at ctr (the inverse of photostyle's fwd)."""
    v = [float(a) - float(b) for a, b in zip(location, ctr)]
    n = math.sqrt(sum(x * x for x in v))
    if not n > 0.0:
        return None, None
    fx, fy, fz = (x / n for x in v)
    return math.degrees(math.atan2(fx, -fy)), math.degrees(math.asin(max(-1.0, min(1.0, fz))))


def same_dir(a, b, tol=DIR_TOL_DEG):
    if a[0] is None or b[0] is None:
        return False
    return abs(norm_yaw(a[0] - b[0])) <= tol and abs(a[1] - b[1]) <= tol


# ---------------------------------------------------------------------------------------------- white balance
def reference_k(env_spec):
    """S58: the scene's white. A P3 world: the HDRI row's whitebalance_k, else 6500 K (P3 reference_of); the M0
    studio rig: 6500 K."""
    w = (env_spec or {}).get('world')
    if isinstance(w, dict) and w.get('kind') == 'hdri' and w.get('whitebalance_k') is not None:
        return float(w['whitebalance_k'])
    return NEUTRAL_K


def wb_of(cs, ref):
    """{'kelvin_asked', 'kelvin_applied', 'kelvin_clamped', 'reference_k', 'valid_kelvin', 'tint_offset'}:
    kelvin_applied = wb_rule.clamp_kelvin(kelvin, reference_k) (S58), None for 'scene' (white balance off)."""
    import wb_rule
    lo, hi = wb_rule.valid_kelvin(ref)
    k = cs['kelvin']
    if k == 'scene':
        return {'kelvin_asked': 'scene', 'kelvin_applied': None, 'kelvin_clamped': False, 'reference_k': float(ref),
                'valid_kelvin': [lo, hi], 'tint_offset': float(cs['tint_offset'])}
    applied, clamped = wb_rule.clamp_kelvin(float(k), float(ref))
    return {'kelvin_asked': float(k), 'kelvin_applied': float(applied), 'kelvin_clamped': bool(clamped),
            'reference_k': float(ref), 'valid_kelvin': [lo, hi], 'tint_offset': float(cs['tint_offset'])}


def wb_note(cs, ref):
    """set_white_balance's call-time note: the asked and the applied kelvin at this scene."""
    w = wb_of(cs, ref)
    lo, hi = w['valid_kelvin']
    if w['kelvin_applied'] is None:
        return (f'camera.set_white_balance: kelvin scene: the view white balance is off (the scene white '
                f'{w["reference_k"]:g} K renders as published)')
    if w['kelvin_clamped']:
        return (f'camera.set_white_balance: kelvin {w["kelvin_asked"]:g} is outside this scene\'s valid range '
                f'{lo:g}-{hi:g} K (reference {w["reference_k"]:g} K); {w["kelvin_applied"]:.2f} K is applied, and the '
                f'document keeps {w["kelvin_asked"]:g}')
    return (f'camera.set_white_balance: kelvin {w["kelvin_applied"]:g} applied (valid {lo:g}-{hi:g} K at this '
            f'scene\'s reference {w["reference_k"]:g} K)')


# ---------------------------------------------------------------------------------------------- S62 floor
def apply_floor(asked, floor, hdri_shot, height_px, policy=None):
    """(face_frac_applied, raised). 'report' never changes face_frac; 'clamp' gives max(asked, floor x (1 + 2/H));
    'clamp_capped' caps that at 0.7. Grey-world and rig shots, and a floor that is None, are never clamped."""
    policy = FLOOR_POLICY if policy is None else policy
    if policy not in FLOOR_POLICIES:
        raise ValueError(f'floor policy {policy!r}')
    asked = float(asked)
    if policy == 'report' or not hdri_shot or floor is None:
        return asked, False
    target = float(floor) * (1.0 + INSET_PX / float(height_px))
    if policy == 'clamp_capped':
        target = min(target, FACE_FRAC_MAX)
    if target > asked:
        return target, True
    return asked, False


def floor_record(asked, fl, hdri_shot, height_px, policy=None):
    """(face_frac_applied, the S62 fields of the record's bust_edge block) for one view. fl: the held frame's
    {'floor', 'floor_cons'} for the view (None for a match or replayed view). Ruled 16 Nov (P4 open item 6): 'report'
    means recorded, not silent: the floors, the policy, raised, and would_clamp (whether option (a)'s clamp would
    have raised this face_frac) with clamp_target (floor x (1 + 2/H)) are recorded under every policy."""
    policy = FLOOR_POLICY if policy is None else policy
    floor = None if fl is None else fl['floor']
    applied, raised = apply_floor(asked, floor, hdri_shot, height_px, policy)
    would = apply_floor(asked, floor, hdri_shot, height_px, 'clamp')[1]
    target = None if floor is None else float(floor) * (1.0 + INSET_PX / float(height_px))
    return applied, {'floor': floor, 'floor_conservative': None if fl is None else fl['floor_cons'],
                     'hdri_shot': bool(hdri_shot), 'policy': policy, 'raised': raised, 'would_clamp': would,
                     'clamp_target': target}


def floor_note(view, asked, applied):
    return (f'face_frac raised from {asked:.2f} to {applied:.2f} in view {view}: a smaller face shows the bust\'s cut '
            f'edge')


# ---------------------------------------------------------------------------------------------- keys
def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False, ensure_ascii=False).encode('utf-8')


def env_body(env_spec):
    """The env spec without its cache fields (part, up, key): a face edit leaves it unchanged."""
    return {k: v for k, v in (env_spec or {}).items() if k not in ('part', 'up', 'key')}


def world_kind(env_spec):
    w = (env_spec or {}).get('world')
    return w.get('kind') if isinstance(w, dict) and w.get('kind') in ('grey', 'hdri') else 'rig'


def held_key(cs, env_spec):
    """S56: the framing re-resolves when this changes (the camera slots, or the world kind HDRI / not)."""
    return hashlib.sha256(canon({'slots': cs, 'world_kind': world_kind(env_spec)})).hexdigest()


def default_spec(env_spec=None):
    """The camera part's spec of a document with no camera call, no held frame and no replay: what BlenderBackend.
    _camera_spec(env) sends on an empty document (m1_camera_pure_test pins the two equal). For tests that send part
    specs to a worker without a backend (P5's and P6's worker tests). wb_of: serverlib's wb_rule on sys.path."""
    cs = dict(DEFAULTS)
    return {'version': VERSION, 'slots': cs, 'held': None, 'wb': wb_of(cs, reference_k(env_spec)),
            'hdri_shot': world_kind(env_spec) == 'hdri', 'policy': FLOOR_POLICY, 'replay': None}


def eps_seed(d, env_spec):
    """P3 Q9's seed: the first 8 bytes of sha256(salt + canonical(the eps key)), big-endian. The eps key is the
    view direction (yaw, pitch) and the env body: no face key, no env 'up' key, and no lens, framing,
    white balance or EV offset, so set_ev_offset(+0.5) moves the exposure by exactly 0.5."""
    key = {'yaw': float(d['yaw']), 'pitch': float(d['pitch']), 'env': env_body(env_spec)}
    return int.from_bytes(hashlib.sha256(EPS_SALT + canon(key)).digest()[:8], 'big')


def shot_key(d, camera, light, wb, ev):
    return hashlib.sha256(canon({'view_dir': d, 'camera': camera, 'light': light, 'wb': wb, 'ev': ev})).hexdigest()


# ---------------------------------------------------------------------------------------------- the record's env block
def env_block(env_spec, env_version=None, mh_env_commit=None, frozen_sha256=None, manifest_sha256=None):
    """The shot record's env fields (P3 draft 2 section 4.6, the coordinator's mapping of 16 Nov): from spec_of's
    world dict; a grey world has level and rgb and no hdri_* or stats keys; the M0 studio rig has neither (world_kind
    'rig'). env_version is mh_env's ENV_VERSION verbatim and mh_env_commit prim/env.MH_ENV_COMMIT (None until fix 8),
    for a P3 world; the M0 rig is not drawn by mh_env (both None). manifest_sha256 (P3's rebase): a grey
    world's is the server's drawable manifest's sha256 (the backend's hdri_manifest; None without one), as P3's
    worker writes it on every world; an HDRI world's is its spec's pin."""
    w = (env_spec or {}).get('world')
    out = {'world_kind': world_kind(env_spec), 'reference_k': reference_k(env_spec), 'colour_model': COLOUR_MODEL}
    if not isinstance(w, dict):
        out.update(env_version=None, mh_env_commit=None)
        return out
    out.update(env_version=env_version, mh_env_commit=mh_env_commit,
               lights=[dict(x) for x in (env_spec.get('lights') or [])])
    if w.get('kind') == 'hdri':
        out.update(hdri_id=w['hdri_id'], hdri_md5=w['md5'], hdri_files_hash=w['files_hash'],
                   stats_subset_sha256=w['subset_sha256'], stats_sha256=frozen_sha256, stats_label=STATS_LABEL,
                   manifest_sha256=w['manifest_sha256'], rotation_deg=w['rotation_deg'], strength=w['strength'])
    else:
        out.update(level=w['level'], rgb=list(w['rgb']), manifest_sha256=manifest_sha256)
    return out


def env_spec_sha256(spec):
    """P3's one canonical form (prim/env.spec_sha256: sort_keys, separators (',', ':'), allow_nan False, utf-8). P3's
    own function when prim/env is in the tree; until P3 lands, the same form written out here (a stand-in the P3
    commit replaces; m1_camera_pure_test checks the two agree whenever both exist)."""
    try:
        from prim import env as PE
        return PE.spec_sha256(spec)
    except (ImportError, AttributeError):
        return hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(',', ':'),
                                         allow_nan=False).encode('utf-8')).hexdigest()


def env_spec_problems(record):
    """A reference record's env_spec against itself (P3 09:2x): its sha256, and its world's md5, files_hash,
    manifest_sha256, subset_sha256, id, rotation and strength against the record's section 4.6 fields (a grey
    world: level and rgb). The names of the fields that disagree (none: [])."""
    spec = record.get('env_spec')
    if not isinstance(spec, dict):
        return ['env_spec']
    try:
        if env_spec_sha256(spec) != record.get('env_spec_sha256'):
            return ['env_spec_sha256']
    except (TypeError, ValueError):
        return ['env_spec']
    w = spec.get('world')
    if not isinstance(w, dict):                  # the M0 studio rig: no world fields in the record
        return [] if record.get('world_kind') == 'rig' else ['world_kind']
    if w.get('kind') != record.get('world_kind'):
        return ['world_kind']
    pairs = SPEC_RECORD_PAIRS if w.get('kind') == 'hdri' else (('level', 'level'), ('rgb', 'rgb'))
    bad = [r for s_, r in pairs if s_ not in w or r not in record or _plain(w[s_]) != _plain(record[r])]
    if [dict(x) for x in (spec.get('lights') or [])] != record.get('lights'):
        bad.append('lights')
    return bad


def _plain(v):
    return list(v) if isinstance(v, tuple) else v


def manifest_problems(manifest, world, record):
    """match:<ref>'s HDRI gate on the server (review MUST 1): P3's drawable manifest, the one source
    env.set_hdri trusts on the laptop and on a box alike (a box holds no catalogue or people file, so drawable()
    fails closed there; the manifest is frozen from drawable() when it is built, so the people rule holds through
    it). manifest: prim/hdri_manifest.Manifest (row(id) -> the row or None; sha256) or None (no env built). All three
    must hold: a row for the reference world's hdri_id; the row's md5 = the world's md5 = the record's hdri_md5; the
    manifest's sha256 = the record's manifest_sha256 (= the world's). The names of the failed checks ([]: passes)."""
    if manifest is None:
        return ['manifest']
    row = manifest.row(world.get('hdri_id'))
    if not isinstance(row, dict):
        return ['row']
    bad = []
    if row.get('md5') is None or row.get('md5') != world.get('md5') or row.get('md5') != record.get('hdri_md5'):
        bad.append('md5')
    sha = manifest.sha256
    if sha is None or sha != record.get('manifest_sha256') or sha != world.get('manifest_sha256'):
        bad.append('manifest_sha256')
    return bad


def env_keys(record):
    """The env-block keys (P3 section 4.6 names) a record holds."""
    return [k for k in ENV_KEYS if k in record]


def replay_problems(record, env_now):
    """shot.record replay (P4 Q5): the record's env keys that differ from the current env block. None is a value that
    has to match (mh_env_commit stays None until fix 8), never a wildcard; a key missing from a block counts as None."""
    return [k for k in REPLAY_KEYS if record.get(k) != env_now.get(k)]


# ---------------------------------------------------------------------------------------------- numpy (Y-3)
def numpy_text(np):
    """S39 Y-3: numpy's version and CPU dispatch (numpy.show_runtime's SIMD baseline and the extensions dispatched on
    this CPU) as one line; works on the authority's numpy and on Blender's bundled one."""
    try:
        from numpy._core._multiarray_umath import __cpu_baseline__, __cpu_dispatch__, __cpu_features__
    except ImportError:                          # numpy 1.x layout
        try:
            from numpy.core._multiarray_umath import __cpu_baseline__, __cpu_dispatch__, __cpu_features__
        except ImportError:
            return f'numpy {np.__version__}; cpu dispatch unknown'
    found = [f for f in __cpu_dispatch__ if __cpu_features__.get(f)]
    return f'numpy {np.__version__}; baseline {" ".join(__cpu_baseline__) or "-"}; dispatched {" ".join(found) or "-"}'
