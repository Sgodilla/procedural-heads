"""The ENVIRONMENT skill: environment_draw(class_name, rng) picks an HDRI of the class (or, for the studio class, one of
today's four light rigs), a rotation, a strength, 0-2 practical lights that fit the class, a camera white balance and
the exposure, and returns them as a list of primitive calls (env_prims) that replay exactly. chargen mh_env;
fix1 2026-11-11 (review 1: /data/chargen_data/env_2026-11-11/review1/REVIEW1.md); fix2 2026-11-11 (review 2: draws
read only the frozen HDRI stats file, pinned by its sha256); fix3 2026-11-11 (review 3: the frozen stats must belong
to the catalogue drawn from; the temperature checks the primitives share: check_reference_k, check_colour_k,
blender_wb_temperature, blender_wb_tint); fix4 2026-11-11 (the colour model of env.light, with no silent default:
COLOUR_MODELS, bradford_adapt, gamut_map; records v5 name it on every light; a v3 / v4 record's lights get the legacy
model from the record's env_version, never from a missing field: colour_model_problems, with_colour_models). Plain
Python: no bpy, no network.

A record:
  {'env_version', 'class', 'source': 'hdri' | 'rig', 'hdri_id', 'shot', 'camera': {'yaw', 'pitch', 'dist_m'},
   'camera_set': None | {'dof', 'fstop'}         (HDRI close-ups: f/11-f/16, merged into mhc's camera.set),
   'provenance': {'catalogue': {rules_version, listing_sha256}, 'hdri': {files_hash, img_version, vault, md5},
                  'pool': {n, sha256}, 'stats': {source: frozen | given | none, sha256 (the frozen file's), version,
                  md5, used, entry_sha256 (the entry the draw read)}},
   'calls': [{'tool': 'env.lights_clear'}, {'tool': 'env.hdri' | 'env.world_grey'}, {'tool': 'env.light'} x 0-3,
             {'tool': 'camera.white_balance'}, {'tool': 'camera.exposure'}],
   'resolved': False | True, 'why': {...the draws behind the numbers, for reading only...}}
   (v5: every env.light's args name colour_model; v3 / v4 records do not, and run / replay name 'rec709_div' for them)
Only 'calls' drive a render. run(record, prims) executes a drawn record ONCE and returns it resolved: every call's args
replaced by the args its primitive returned (the incident meter's EV, the HDRI file's md5, a fill's colour).
replay(record, prims) runs a RESOLVED record and refuses an unresolved one, so a replay sets the recorded EV and never
re-meters. Tool names in records are the API names of TOOLS (one table: a rename is one edit). Code that executes a
record's calls itself, not through run / replay, passes the record through with_colour_models first (fix4).

The studio class keeps today's four rigs (mhc_spec.light: studio, hard, window, top) with probability
1 - studio_hdri_p, written as primitives: env.world_grey (the rigs' grey world), one env.light 'softbox' per rig light
(KEY_E x rel x (d / 0.9)^2 watts, as mhc_tools.custom_lights), the white balance off, and the same incident exposure
as every other shot.

Angles follow mhc_spec.light and mhc_tools.custom_lights: azimuth 0 = in front of the face (the head looks down -Y),
+ = toward +X (the subject's left); elevation + = up; both about the light's target (the face centre).
"""
import copy
import hashlib
import json
import math
import numbers
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import env_catalogue as C  # noqa: E402
import env_meter as M  # noqa: E402
import env_stats as S  # noqa: E402

# v4 (fix3): the same records as v3 (only env_version differs); refused now: a reference_k below REFERENCE_K_MIN, a
# colour_k outside COLOUR_K_RANGE, a white balance or tint Blender would clamp, a draw with the frozen stats from
# another catalogue (or of an id the frozen set has no entry for), and (env_prims) foreign lights and emitters the
# old light check missed
# v5 (fix4): every env.light names its colour model: colour_model 'bradford' (COLOUR_MODEL) on every light a draw
# writes (coloured by temperature, fills, studio rigs); every other number of a draw is v4's. There is no silent
# default: env.light refuses a call that names no model, and a record's lights get 'rec709_div' (v3's and v4's model,
# to the bit) for a missing field only when the record's env_version is v3's or v4's (with_colour_models, run,
# replay); a record without a version, or with one this module does not run, is refused
ENV_VERSION = 'env_draw v5 (2026-11-11, fix4)'
ENV_VERSION_V3 = 'env_draw v3 (2026-11-11, fix2)'      # every pilot v2 trace and spec, review 3's stored records
ENV_VERSION_V4 = 'env_draw v4 (2026-11-11, fix3)'
# the record versions run and replay accept, by their exact env_version string -> number. v1 (2026-11-11) and v2 (fix1)
# coloured lights with fix1's models (a Blender temperature by the mired shift), which this module does not have
RECORD_VERSIONS = {ENV_VERSION_V3: 3, ENV_VERSION_V4: 4, ENV_VERSION: 5}
DEFAULT_CATALOGUE = os.environ.get('MH_ENV_CATALOGUE', '/data/chargen_data/env_2026-11-11/hdri_catalogue.json')

# ONE naming table: internal (EnvPrims method) -> API name (records, traces, the mhc_tools Session)
TOOLS = {
    'env_lights_clear': 'env.lights_clear',
    'env_hdri': 'env.hdri',
    'env_world_grey': 'env.world_grey',
    'env_light': 'env.light',
    'camera_white_balance': 'camera.white_balance',
    'camera_exposure': 'camera.exposure',
}
API = {v: k for k, v in TOOLS.items()}


def T(internal):
    return TOOLS[internal]


# the class mix of a character's pictures (design numbers, not measured: see the design note)
CLASS_WEIGHTS = {'studio': 0.15, 'office': 0.08, 'home': 0.17, 'cafe_shop': 0.10, 'public_indoor': 0.10,
                 'street': 0.15, 'park_nature': 0.12, 'beach_mountain': 0.06, 'night': 0.07}
STUDIO_RIGS = {'studio': 0.40, 'hard': 0.20, 'window': 0.25, 'top': 0.15}       # mhc_spec.light kinds
STUDIO_HDRI_P = 0.5
ALIGN_MIN_HORIZONTAL = 0.2   # window alignment: the horizontal part of the HDRI's first SH band, over its mean
STRENGTH_RANGE = (0.7, 1.4)         # log-uniform multiplier on the HDRI normalised to mean luminance 1
WB_SIGMA_MIRED, WB_CLIP_MIRED = 12.0, 35.0
WB_WARM_BIAS_MIRED = -8.0           # artificial or mixed light, and night: camera AWB leaves some warmth
NEUTRAL_K = 6500.0                  # Blender's neutral white balance (with its default tint)
BLACKBODY_K_RANGE = (800.0, 12000.0)   # Blender 5.2: light temperature 800-20000 K, colour constant above 12000 K
                                       # (measured 11 Nov, fix1 probe). fix2: env_light no longer switches on
                                       # it; one blackbody-ratio colour model for every temperature
# fix3 (review 3 t7c): the temperatures the colour and white balance models take (check_reference_k, check_colour_k,
# blender_wb_temperature, blender_wb_tint; env_prims refuses the same, before it changes the scene).
# REFERENCE_K_MIN: Blender 5.2's blackbody has NO blue below 1902 K (its fit clamps the negative blue at the Rec.709 gamut
# edge; no green below 965 K), so the ratio blackbody(colour_k) / blackbody(reference_k) divided by its 1e-6 floor there
# (a 2700 K lamp at a 1500 K reference: rgb [0, 0.0001, 13.85]). At 2000 K blue is 0.0204, 119 x the fit's own noise at
# that edge (1.7e-4, the step across 1902 K), so the ratio's blue is good to < 1 %; below it the colour moves fast with
# the reference: per 10 K, 9.25 x the largest step anywhere in the pooled range 2200-17000 K at 2000 K, 16.6 x at
# 1950 K, 52.6 x at 1905 K (the blue gain 50.7 x at 2000 K, 1795 x at 1905 K). Poly Haven's lowest whitebalance in the
# catalogue is 2200 K: no draw changes (fix3/probes/p1_blackbody_floor.json).
REFERENCE_K_MIN = 2000.0
COLOUR_K_RANGE = (800.0, 20000.0)          # Blender 5.2 Light.temperature hard limits: it clamps outside, keeps a NaN
WB_TEMPERATURE_RANGE = (1800.0, 100000.0)  # Blender 5.2 view white_balance_temperature hard limits: it clamps outside
WB_TINT_RANGE = (-500.0, 500.0)            # Blender 5.2 view white_balance_tint hard limits
WB_NEUTRAL_TINT = 10.0                     # Blender's neutral tint at 6500 K
# fix4 (review 3 item 6, decided by the coordinator): the colour model of a light coloured by its temperature, in an HDRI
# whose data are balanced at reference_k. 'rec709_div' (fix2-fix3, every record before v5): blackbody(colour_k) /
# blackbody(reference_k) x blackbody(6500) per Rec.709 channel (von Kries in the render's RGB). 'bradford': blackbody
# (colour_k) adapted from the white blackbody(reference_k) to the white blackbody(6500) by von Kries scaling in Bradford's
# cone space (bradford_adapt; Blender's own blackbody colours as the whites), which is what Blender's own view white
# balance does: its 3 x 3 matrix is Bradford's within 0.001, and over the 6,302 drawn lights of review 3's grid Bradford
# lands within 0.003 u'v' of it where 'rec709_div' is off by up to 0.057 (fix3/probes/p3_colour_models.json). Both at
# luminance 1, so the power and the incident EV do not depend on the model. Bradford can leave the Rec.709 gamut (a
# 7500 K screen at a 2200 K reference: red -0.24; Blender clamps a negative light colour to 0 silently, which would change
# the luminance), so env_prims moves such a colour toward the white at the same luminance (gamut_map).
# No silent default (the training reviewer's trap): if a call without the field meant 'rec709_div', a server or agent
# that forwards env.light args without it would get another colour than the v5 data at the same colour_k. So env.light
# and light_colour_k refuse a call that names no model (check_colour_model), and only a record's env_version decides
# that its lights are the legacy model (with_colour_models).
COLOUR_MODELS = ('bradford', 'rec709_div')
COLOUR_MODEL = 'bradford'                  # what environment_draw writes on every env.light (env_draw v5)
COLOUR_MODEL_LEGACY = 'rec709_div'         # fix2-fix3's model: the lights of a v3 / v4 record (LEGACY_VERSIONS)
LEGACY_VERSIONS = (3, 4)                   # record versions written before colour_model existed (RECORD_VERSIONS)
# fix5 (review 4 finding 5, the coordinator's limits): env.light's rgb, 3 finite channels in 0..RGB_MAX
# (check_light_args); a resolved fill's rgb (colour_from 'hdri_mean') has luminance 1 instead of the upper limit
RGB_MAX = 2.0
RESOLVED_FILL_LUM_TOL = 1e-3
COLOUR_FROM = (None, 'hdri_mean')
RGB709_TO_XYZ = ((0.4124564, 0.3575761, 0.1804375), (0.2126729, 0.7151522, 0.0721750),
                 (0.0193339, 0.1191920, 0.9503041))         # linear Rec.709 (D65) -> CIE XYZ (Blender's scene linear)
BRADFORD_CONE = ((0.8951, 0.2664, -0.1614), (-0.7502, 1.7135, 0.0367), (0.0389, -0.0685, 1.0296))
FACE_TARGET = M.FACE_TARGET         # the old face-priority target (0.146); the incident meter's G derives from it
FACE_BOX = (0.5, 0.45, 0.18)        # (x centre, y centre from the top, half size / shorter side): mh_render.meter's
                                    # box at CAMERA_BASE face_y; used by the 'greycard' check and 'auto_face' modes
EXPOSURE_MODE = 'incident'          # the default everywhere: draws, rigs, shots
# legacy 'auto_face' meter settings (a face-priority meter: it erases skin tone; never a default)
METER = {'preview_spp': 16, 'stat': 'median_blur3'}
HARD_LIGHT = {'contrast': 'high', 'sun_share_min': 0.3}    # shot s3: what counts as hard light
CLOSE_UP_FSTOP = (11.0, 16.0)       # HDRI close-ups: face sharp within +-10 cm (2.3-4.1 px), background 23-34 px blur
SUB_SEED_BITS = 64

# practical light kinds: Blender light, shape, default sizes, distances, colour range (K), and where they stand
# relative to the CAMERA axis (d_az: offset from the camera's azimuth, either side; el: elevation range)
KINDS = {
    'window':      {'light': 'AREA', 'shape': 'RECTANGLE', 'aspect': 1.4, 'size': (0.8, 1.8), 'dist': (1.2, 2.8),
                    'd_az': (35.0, 95.0), 'el': (0.0, 20.0), 'k': (5200.0, 7000.0), 'ratio': (1.5, 4.0)},
    'ceiling':     {'light': 'AREA', 'shape': 'SQUARE', 'aspect': 1.0, 'size': (0.4, 1.2), 'dist': (1.2, 2.0),
                    'd_az': (-60.0, 60.0), 'el': (55.0, 80.0), 'k': (3500.0, 5000.0), 'ratio': (0.5, 1.5)},
    'pendant':     {'light': 'AREA', 'shape': 'DISK', 'aspect': 1.0, 'size': (0.2, 0.45), 'dist': (0.9, 1.6),
                    'd_az': (-50.0, 50.0), 'el': (45.0, 75.0), 'k': (2400.0, 3000.0), 'ratio': (0.5, 1.5)},
    'lamp':        {'light': 'POINT', 'shape': None, 'aspect': 1.0, 'size': (0.2, 0.45), 'dist': (0.8, 2.0),
                    'd_az': (30.0, 100.0), 'el': (-5.0, 25.0), 'k': (2600.0, 3200.0), 'ratio': (0.4, 1.5)},
    'screen':      {'light': 'AREA', 'shape': 'RECTANGLE', 'aspect': 0.62, 'size': (0.28, 0.38), 'dist': (0.35, 0.6),
                    'd_az': (-20.0, 20.0), 'el': (-25.0, -8.0), 'k': (6000.0, 7500.0), 'ratio': (0.1, 0.35)},
    'ring':        {'light': 'AREA', 'shape': 'DISK', 'aspect': 1.0, 'size': (0.3, 0.46), 'dist': None,
                    'd_az': (0.0, 0.0), 'el': (0.0, 0.0), 'k': (5000.0, 5800.0), 'ratio': (0.8, 2.0)},
    'flash':       {'light': 'POINT', 'shape': None, 'aspect': 1.0, 'size': (0.01, 0.03), 'dist': None,
                    'd_az': (0.0, 0.0), 'el': (2.0, 4.0), 'k': (5300.0, 5800.0), 'ratio': (1.0, 3.0)},
    'street_lamp': {'light': 'POINT', 'shape': None, 'aspect': 1.0, 'size': (0.15, 0.4), 'dist': (2.5, 6.0),
                    'd_az': (-120.0, 120.0), 'el': (35.0, 70.0), 'k': (2000.0, 4200.0), 'ratio': (1.5, 5.0)},
    'shop_window': {'light': 'AREA', 'shape': 'RECTANGLE', 'aspect': 0.7, 'size': (1.2, 2.5), 'dist': (1.5, 3.0),
                    'd_az': (40.0, 110.0), 'el': (-5.0, 15.0), 'k': (3000.0, 4500.0), 'ratio': (1.0, 3.0)},
    # a bounce: takes the HDRI's own mean colour (stats mean_rgb), not a blackbody
    'fill':        {'light': 'AREA', 'shape': 'RECTANGLE', 'aspect': 1.0, 'size': (0.8, 1.5), 'dist': (1.0, 2.0),
                    'd_az': (-40.0, 40.0), 'el': (-15.0, 10.0), 'k': None, 'ratio': (0.2, 0.6)},
    # a studio softbox: the studio rigs are written with it; no class draws it
    'softbox':     {'light': 'AREA', 'shape': 'SQUARE', 'aspect': 1.0, 'size': (0.4, 1.2), 'dist': (0.8, 2.0),
                    'd_az': (20.0, 70.0), 'el': (10.0, 45.0), 'k': (5000.0, 6000.0), 'ratio': (1.5, 4.0)},
}
CAMERA_KINDS = ('ring', 'flash')            # stand at the camera (their distance is the camera's)

# per class: how many practicals (0, 1, 2) and which kinds
PRACTICALS = {
    'studio_hdri':    {'n': (0.8, 0.2, 0.0), 'kinds': {'fill': 1.0}},
    'office':         {'n': (0.25, 0.45, 0.30), 'kinds': {'ceiling': 0.45, 'window': 0.35, 'screen': 0.20}},
    'home':           {'n': (0.30, 0.45, 0.25), 'kinds': {'window': 0.40, 'lamp': 0.40, 'ceiling': 0.20}},
    'cafe_shop':      {'n': (0.30, 0.45, 0.25), 'kinds': {'pendant': 0.45, 'window': 0.35, 'ceiling': 0.20}},
    'public_indoor':  {'n': (0.40, 0.40, 0.20), 'kinds': {'ceiling': 0.50, 'window': 0.35, 'lamp': 0.15}},
    'street':         {'n': (0.70, 0.30, 0.0), 'kinds': {'fill': 0.75, 'flash': 0.25},
                       'ratio': {'flash': (0.3, 1.0)}},             # daylight fill flash: below the ambient
    'park_nature':    {'n': (0.70, 0.30, 0.0), 'kinds': {'fill': 0.75, 'flash': 0.25},
                       'ratio': {'flash': (0.3, 1.0)}},             # daylight fill flash: below the ambient
    'beach_mountain': {'n': (0.70, 0.30, 0.0), 'kinds': {'fill': 0.75, 'flash': 0.25},
                       'ratio': {'flash': (0.3, 1.0)}},             # daylight fill flash: below the ambient
    # night, by the HDRI's place (catalogue place_class): street lights and shop windows only in a street
    'night_street':   {'n': (0.0, 0.70, 0.30), 'kinds': {'street_lamp': 0.45, 'shop_window': 0.30, 'flash': 0.25}},
    'night_other':    {'n': (0.0, 1.0, 0.0), 'kinds': {'flash': 1.0}},  # fields, parks, mountains, coast, desert
}
ARTIFICIAL_ONLY = {'window': 'lamp'}       # an indoor HDRI shot at night: no daylight window key

# today's studio rigs (mhc_spec.light, copied: tests compare them with mhc_spec.light when it imports) and the power
# law of mhc_tools.custom_lights / envrender._lights: watts = KEY_E x rel x (d / 0.9)^2
KEY_E = 190.0 * (0.9 / 3.0) ** 2            # mh_render.KEY_E = envrender.ENERGY 190 W at 3 m, at 0.9 m: 17.1 W
RIG_WORLD_RGB = (0.5, 0.5, 0.52)            # envrender._lights world colour (x the rig's level)


# ------------------------------------------------------------------------------------------------ small helpers
def as_rng(rng):
    if isinstance(rng, random.Random):
        return rng
    return random.Random(int(rng))


def choose(rng, table):
    keys = list(table)
    w = [float(table[k]) for k in keys]
    x = rng.random() * sum(w)
    acc = 0.0
    for k, wk in zip(keys, w):
        acc += wk
        if x < acc:
            return k
    return keys[-1]


def uni(rng, lo_hi, nd=3):
    return round(rng.uniform(float(lo_hi[0]), float(lo_hi[1])), nd)


def log_uni(rng, lo_hi, nd=4):
    return round(math.exp(rng.uniform(math.log(lo_hi[0]), math.log(lo_hi[1]))), nd)


def wrap180(a):
    return (float(a) + 180.0) % 360.0 - 180.0


def mired(k):
    return 1e6 / float(k)


def _kelvin(v, name):
    """v as a float when it is a finite real number (not a bool), else ValueError naming the argument."""
    if isinstance(v, bool) or not isinstance(v, numbers.Real):
        raise ValueError(f'{name} must be a number (K), not {v!r}')
    x = float(v)
    if not math.isfinite(x):
        raise ValueError(f'{name} must be a finite number (K), not {v!r}')
    return x


def check_reference_k(reference_k):
    """reference_k (the data's white balance, K: a Poly Haven HDRI's 'whitebalance') as a float, or None (neutral as
    published, 6500 K). fix3 (review 3 t7c): refuses (ValueError) anything that is not a finite number and anything
    below REFERENCE_K_MIN (2000 K), where Blender's blackbody has too little blue (none below 1902 K) for the colour
    ratio and the white balance: see REFERENCE_K_MIN. env.light, camera.white_balance, env_prims.light_colour_k,
    blender_light_k, blender_wb_temperature and draw_practical (the drawn whitebalance) all call it."""
    if reference_k is None:
        return None
    x = _kelvin(reference_k, 'reference_k')
    if x < REFERENCE_K_MIN:
        raise ValueError(f"reference_k {x:g} K is below {REFERENCE_K_MIN:g} K: Blender's blackbody has (almost) no blue "
                         f'there (none below 1902 K), so the colour ratio and the white balance would divide by ~0 '
                         f"(review 3 t7c). Poly Haven's whitebalances in the catalogue start at 2200 K")
    return x


def check_colour_k(colour_k):
    """A light's colour temperature (K) as a float. fix3: refuses (ValueError) anything that is not a finite number
    and anything outside COLOUR_K_RANGE, Blender 5.2's light temperature range (800-20000 K): Blender clamps a value
    outside it silently and keeps a NaN. Every drawn kind lies inside (2000-7500 K)."""
    x = _kelvin(colour_k, 'colour_k')
    lo, hi = COLOUR_K_RANGE
    if not lo <= x <= hi:
        raise ValueError(f"colour_k {x:g} K is outside {lo:g}-{hi:g} K, Blender 5.2's light temperature range (it "
                         f'clamps there silently)')
    return x


def blender_wb_temperature(camera_k, reference_k=None):
    """Blender's white_balance_temperature for a camera white balance of camera_k on a scene whose data are balanced
    at reference_k (a Poly Haven HDRI's own 'whitebalance'; None = the data are neutral as published, 6500 K): the
    camera's change of white balance, reference_k -> camera_k, as a shift along the mired scale (von Kries changes
    along the Planckian locus are close to additive in mireds). camera_k = reference_k gives 6500 (no change); a camera
    setting below the light's temperature renders bluer, above it warmer (as on a camera). fix3: refuses (ValueError)
    a camera_k that is not a positive finite number, a reference_k check_reference_k refuses, and a shift Blender would
    clamp: a temperature outside WB_TEMPERATURE_RANGE (1800-100000 K), or none at all (the mired sum <= 0; fix2 held
    that at 1e6 K and Blender set 100000 K)."""
    k = _kelvin(camera_k, 'white balance kelvin')
    if k <= 0.0:
        raise ValueError(f'white balance kelvin must be above 0 K, not {k:g}')
    check_reference_k(reference_k)
    ref = float(reference_k or NEUTRAL_K)
    inv = mired(NEUTRAL_K) + mired(k) - mired(ref)
    lo, hi = WB_TEMPERATURE_RANGE
    if inv <= 0.0:
        raise ValueError(f'white balance {k:g} K on data balanced at {ref:g} K: the shift leaves the temperature scale '
                         f'(mired sum {inv:.1f} <= 0); Blender would clamp it to {hi:g} K')
    t = round(1e6 / inv, 1)
    if not lo <= t <= hi:
        raise ValueError(f'white balance {k:g} K on data balanced at {ref:g} K needs Blender temperature {t:g} K, '
                         f'outside its {lo:g}-{hi:g} K (it would clamp silently)')
    return t


def blender_wb_tint(tint_offset=0.0):
    """Blender's white_balance_tint for a tint offset from its neutral WB_NEUTRAL_TINT (10, at 6500 K). fix3: refuses
    (ValueError) an offset that is not a finite number or that puts the tint outside WB_TINT_RANGE (Blender clamps)."""
    x = _kelvin(tint_offset, 'tint_offset')
    t = WB_NEUTRAL_TINT + x
    lo, hi = WB_TINT_RANGE
    if not lo <= t <= hi:
        raise ValueError(f'tint_offset {x:g} gives tint {t:g}, outside Blender\'s {lo:g}..{hi:g} (it would clamp)')
    return t


def blender_light_k(colour_k, reference_k=None):
    """The Blender blackbody temperature of a real light of colour_k in an HDRI whose data are balanced at reference_k
    (Poly Haven's whitebalance: the setting at which the HDRI's own light looks neutral; None = 6500 K):
    K = 1e6 / (1e6 / colour_k - 1e6 / reference_k + 1e6 / 6500). A light of the HDRI's own colour maps to 6500, the
    module's white (the 6500 K blackbody, itself 0.0039 u'v' from D65; fix5: it does NOT render neutral under Blender's
    view white balance at that reference, review 4 finding 3: 0.025 u'v' off at 2200 K, 0.008 at 3000 K); a 2700 K
    lamp in a 3000 K night HDRI maps to 5240 K. Returns None when the shift
    leaves the blackbody scale (mired <= 0). fix2: for reading only; env_light's colour is the blackbody ratio
    for every temperature. fix3: refuses a reference_k check_reference_k refuses. fix4 (review 3's open gap): checks
    colour_k itself (check_colour_k) instead of relying on its callers."""
    check_colour_k(colour_k)
    check_reference_k(reference_k)
    inv = mired(colour_k) - mired(reference_k or NEUTRAL_K) + mired(NEUTRAL_K)
    return None if inv <= 0.0 else round(1e6 / inv, 1)


def check_colour_model(colour_model):
    """colour_model as given when it is one of COLOUR_MODELS (exactly: 'bradford', 'rec709_div'), else ValueError
    naming the field. fix4, no silent default: None (a call that names no model, e.g. one forwarded without the field)
    is refused like an unknown model; env.light and env_prims.light_colour_k check every call with it. A v3 / v4
    record's lights get COLOUR_MODEL_LEGACY from the record's env_version (with_colour_models), never here."""
    if colour_model is None:
        raise ValueError(f'colour_model is missing: every env.light call names its colour model, one of '
                         f'{COLOUR_MODELS} (env_draw v5 draws write {COLOUR_MODEL!r}); there is no default. A v3 / v4 '
                         f'record gets {COLOUR_MODEL_LEGACY!r} from its env_version through env_draw.with_colour_models '
                         f'(run, replay)')
    if not isinstance(colour_model, str) or colour_model not in COLOUR_MODELS:
        raise ValueError(f'colour_model {colour_model!r} is not one of {COLOUR_MODELS}')
    return colour_model


def _finite(v, name, what='a finite number'):
    """v as a float when it is a finite real number (not a bool), else ValueError naming the argument."""
    if isinstance(v, bool) or not isinstance(v, numbers.Real):
        raise ValueError(f'{name} must be {what}, not {v!r}')
    x = float(v)
    if not math.isfinite(x):
        raise ValueError(f'{name} must be {what}, not {v!r}')
    return x


def check_light_args(kind, azimuth_deg, elevation_deg, distance_m, size_m, power_w, rgb=None, size_y_m=None,
                     colour_from=None):
    """fix5 (review 4 finding 5): the numbers of an env.light call, checked before the scene changes (env_prims calls
    it first, as for colour_k). Returns them as floats ({'azimuth_deg', 'elevation_deg', 'distance_m', 'size_m',
    'power_w', 'rgb', 'size_y_m'}); refuses, with ValueError naming the argument (KeyError for an unknown kind, as
    before), what Blender would store differently from what the meter counts, or what is not a light:
      * azimuth_deg, elevation_deg: finite numbers (not bool, str or NaN);
      * distance_m: finite, > 0; power_w: finite, > 0 (Blender keeps a negative energy; the meter's inverse square
        needs a distance);
      * size_m: finite, >= 0, and > 0 for an area kind (an area light of size 0 has no area); size_y_m: finite, > 0;
      * rgb: exactly 3 finite numbers (a 4th value was dropped silently before), none below 0 (Blender clamps a
        negative channel to 0 silently: the render got more light than metered, review 4's 0.18 EV), none above
        RGB_MAX (2). One exception to the upper limit: a resolved fill (colour_from 'hdri_mean' with its rgb, what run
        writes and replay reads back) carries the HDRI's own mean colour at luminance 1, and 3 pooled HDRIs have a
        channel above 2 there (place_640 2.04, a street HDRI the fill draws use; place_347 2.87; place_415
        2.12): such an rgb must have luminance 1 (within RESOLVED_FILL_LUM_TOL) instead;
      * colour_from: None or 'hdri_mean' (another value was ignored silently: the light came out white or by colour_k).
    """
    if kind not in KINDS:
        raise KeyError(f'light kind {kind!r}: {sorted(KINDS)}')
    out = {'azimuth_deg': _finite(azimuth_deg, 'azimuth_deg'), 'elevation_deg': _finite(elevation_deg, 'elevation_deg')}
    for name, v in (('distance_m', distance_m), ('power_w', power_w)):
        x = _finite(v, name, 'a finite number above 0')
        if x <= 0.0:
            raise ValueError(f'{name} must be a finite number above 0, not {v!r}')
        out[name] = x
    area = KINDS[kind]['light'] == 'AREA'
    s = _finite(size_m, 'size_m', 'a finite number above 0' if area else 'a finite number >= 0')
    if s < 0.0 or (area and s == 0.0):
        raise ValueError(f"size_m must be a finite number {'above 0 (an area light)' if area else '>= 0'}, not {size_m!r}")
    out['size_m'] = s
    out['size_y_m'] = None
    if size_y_m is not None:
        sy = _finite(size_y_m, 'size_y_m', 'a finite number above 0')
        if sy <= 0.0:
            raise ValueError(f'size_y_m must be a finite number above 0, not {size_y_m!r}')
        out['size_y_m'] = sy
    if colour_from not in COLOUR_FROM:
        raise ValueError(f'colour_from {colour_from!r} is not one of {COLOUR_FROM}')
    out['rgb'] = None
    if rgb is not None:
        if isinstance(rgb, (str, bytes, dict)) or not hasattr(rgb, '__len__') or len(rgb) != 3:
            raise ValueError(f'rgb must be exactly 3 numbers (linear Rec.709), not {rgb!r}')
        col = [_finite(x, 'rgb', 'exactly 3 finite numbers') for x in rgb]
        if min(col) < 0.0:
            raise ValueError(f'rgb {col} has a channel below 0: Blender would store it as 0 and the render would get '
                             f'another luminance than the meter counts')
        if colour_from == 'hdri_mean':
            lum = sum(a * b for a, b in zip(col, M.LUM))
            if abs(lum - 1.0) > RESOLVED_FILL_LUM_TOL:
                raise ValueError(f"rgb {col} with colour_from 'hdri_mean' (a resolved fill) must have luminance 1, "
                                 f'not {lum:.6f}')
        elif max(col) > RGB_MAX:
            raise ValueError(f'rgb {col} has a channel above {RGB_MAX:g} (env.light colours are linear Rec.709 at '
                             f'about luminance 1; the power carries the intensity)')
        out['rgb'] = col
    return out


def _mat3_vec(A, v):
    return [A[i][0] * v[0] + A[i][1] * v[1] + A[i][2] * v[2] for i in range(3)]


def _mat3_mul(A, B):
    return tuple(tuple(sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)) for i in range(3))


def _mat3_inv(A):
    (a, b, c), (d, e, f), (g, h, i) = A
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    adj = ((e * i - f * h, c * h - b * i, b * f - c * e),
           (f * g - d * i, a * i - c * g, c * d - a * f),
           (d * h - e * g, b * g - a * h, a * e - b * d))
    return tuple(tuple(x / det for x in row) for row in adj)


_CONE = _mat3_mul(BRADFORD_CONE, RGB709_TO_XYZ)      # linear Rec.709 -> Bradford cone responses
_CONE_INV = _mat3_inv(_CONE)


def bradford_adapt(rgb, src_white, dst_white):
    """fix4: the linear Rec.709 colour rgb, seen under the white src_white, as it looks under dst_white: von Kries
    scaling of its Bradford cone responses by dst / src (both whites as linear Rec.709 colours; any luminance). The
    source white maps to the destination white; equal whites return rgb unchanged."""
    c, s, d = [float(x) for x in rgb], [float(x) for x in src_white], [float(x) for x in dst_white]
    if s == d:
        return c
    cs, cd, cc = _mat3_vec(_CONE, s), _mat3_vec(_CONE, d), _mat3_vec(_CONE, c)
    return _mat3_vec(_CONE_INV, [x * b / a for x, a, b in zip(cc, cs, cd)])


def gamut_map(rgb, white):
    """fix4: rgb with no negative channel. A colour inside the gamut comes back unchanged, with t = 1.0; one with a
    negative channel moves along the straight line toward `white` (a colour with every channel above 0) just far
    enough that its lowest channel is 0: rgb' = white + t (rgb - white), 0 < t < 1. When white has rgb's luminance (both
    at 1 in env_prims) the luminance does not change: the light keeps its power and its share of the incident EV;
    only its saturation drops. Returns (rgb', t)."""
    c = [float(x) for x in rgb]
    if min(c) >= 0.0:
        return c, 1.0
    w = [float(x) for x in white]
    t = min(wi / (wi - ci) for wi, ci in zip(w, c) if ci < 0.0)
    return [max(wi + t * (ci - wi), 0.0) for wi, ci in zip(w, c)], t


def irradiance_at(light, power_w, dist_m, area_m2=0.0):
    return M.irradiance_at(light, power_w, dist_m, area_m2)


irradiance_at.__doc__ = M.irradiance_at.__doc__


def kind_area_m2(kind, size_m, size_y_m=None):
    """The emitting area of a practical of `kind` (the disk's pi/4 included): what env_light builds."""
    K = KINDS[kind]
    if K['light'] != 'AREA':
        return 0.0
    sy = size_y_m if size_y_m is not None else (float(size_m) * K['aspect']
                                                if K['shape'] in ('RECTANGLE', 'ELLIPSE') else None)
    return M.light_area_m2(K['shape'], size_m, sy)


def irradiance_ratio_to_power(light, ratio, dist_m, strength_ref=1.0, area_m2=0.0):
    """Blender watts that give `ratio` x the ambient irradiance of an HDRI normalised to mean luminance 1 (times
    strength_ref) at dist_m: ambient E ~ pi * mean radiance (a uniform world); the light's irradiance is
    irradiance_at()."""
    e_amb = math.pi * float(strength_ref)
    return round(float(ratio) * e_amb / irradiance_at(light, 1.0, dist_m, area_m2), 3)


def shot_kind(shot):
    """'hard' for shot s3 (the hard-light three-quarter), 'close' for s5 (the close-up), else None. Takes the
    SHOT_CLASSES keys and mhc_spec's shot names ('s3_threequarter_angry_hard', 's5_close_neutral_soft')."""
    s = str(shot or '')
    if s.startswith('s3_') and s.endswith('_hard'):
        return 'hard'
    if s.startswith('s5_close'):
        return 'close'
    return None


# ------------------------------------------------------------------------------------------------ catalogue
_CAT = {}


def load_catalogue(path=None):
    """The catalogue file (default DEFAULT_CATALOGUE), read once per path. fix5: its info flags under today's names
    (env_catalogue.upgrade_flags: a file written before the rename names 'people_tagged' 'people_visible'); the file
    itself is not changed, and its rules_version and listing_sha256 (what records and the frozen set name) are kept."""
    p = path or DEFAULT_CATALOGUE
    if p not in _CAT:
        with open(p) as f:
            _CAT[p] = C.upgrade_flags(json.load(f))
    return _CAT[p]


def load_stats(path=None, sha256='pinned'):
    """{hdri id: stats} of the FROZEN set (env_stats.load_frozen: the read-only file pinned by env_stats.FROZEN_SHA256;
    fix2, review 2 B2). Raises env_stats.FrozenStatsError when the file is missing or is not the pinned one. The
    caches env_prims writes play no part in a draw."""
    return S.load_frozen(path, sha256)['by_id']


def resolve_stats(stats):
    """What environment_draw reads: (stats by id, source, frozen file sha256). stats None (the default) = the frozen
    set, which must be the pinned file (FrozenStatsError otherwise); a load_frozen() result = that set (source
    'frozen' when it is the pinned file, else 'frozen_unpinned', with its own sha256 either way); False = no
    stats, explicitly (Poly Haven's contrast alone picks the hard-light pool, no window alignment, the fill's colour
    resolved by env_light at run time); a plain {hdri id: stats} dict = given (tests)."""
    if stats is None:
        fz = S.load_frozen()
        return fz['by_id'], 'frozen', fz['sha256']
    if stats is False:
        return {}, 'none', None
    if isinstance(stats, dict) and 'by_id' in stats and 'sha256' in stats and 'stats' in stats:
        return stats['by_id'], ('frozen' if stats['sha256'] == S.FROZEN_SHA256 else 'frozen_unpinned'), stats['sha256']
    if not isinstance(stats, dict):
        raise TypeError(f'stats: None (the frozen set), False (none) or a dict, not {type(stats).__name__}')
    return stats, 'given', None


def entry_sha(st):
    """A short hash of one stats entry (the numbers a draw read), for the record's provenance."""
    return hashlib.sha256(json.dumps(st, sort_keys=True).encode()).hexdigest()[:16] if st else None


def is_hard_light(entry, st):
    """Shot s3's filter: Poly Haven's contrast 'high', or a measured sun share (the brightest 0.1 % of the sphere)
    of at least 0.3."""
    if entry.get('contrast') == HARD_LIGHT['contrast']:
        return True
    return bool(st) and float(st.get(M.SUN_SHARE_KEY, 0.0)) >= HARD_LIGHT['sun_share_min']


def pool(cat, class_name, allow_flags=(), hard_light=False, stats=None):
    """The ids the draw picks from: the class's pool in the WHOLE catalogue (files on disk play no part), plus
    soft-flagged ids whose flags are all allowed; with hard_light, only is_hard_light ids. Sorted."""
    out = []
    for k, e in cat['entries'].items():
        if e['class'] != class_name or e['excluded']:
            continue
        if e['soft_flags'] and not set(e['soft_flags']) <= set(allow_flags):
            continue
        if hard_light and not is_hard_light(e, (stats or {}).get(k)):
            continue
        out.append(k)
    return sorted(out)


def pick(ids, token):
    """Rendezvous (highest random weight) pick: the id whose sha256(token|id) is smallest. Uniform over ids, and a
    change to the listing only moves the draws that picked (or now pick) the changed id."""
    return min(ids, key=lambda k: hashlib.sha256(f'{int(token)}|{k}'.encode()).digest())


def pool_hash(ids):
    return hashlib.sha256('\n'.join(ids).encode()).hexdigest()[:16]


# ------------------------------------------------------------------------------------------------ studio rigs
def rig_lights(kind, cam_yaw=0.0, side=1.0):
    """mhc_spec.light(kind, cam_yaw, side) as explicit numbers: (world level, [(name, az, el, dist_m, size_m, rel,
    rgb or None)]). 'studio' is envrender._lights' three-light rig (0.4 m boxes at 0.9 m, grey world 0.35) turned
    with the camera."""
    y, s = float(cam_yaw), float(side)
    if kind == 'studio':
        return 0.35, [('key', round(y + 40.0, 2), 35.0, 0.9, 0.4, 1.0, None),
                      ('fill', round(y - 55.0, 2), 15.0, 0.9, 0.4, 0.35, None),
                      ('rim', round(y + 160.0, 2), 40.0, 0.9, 0.4, 0.6, None)]
    if kind == 'hard':
        return 0.08, [('key', round(y + 50.0 * s, 2), 32.0, 1.3, 0.09, 1.4, None),
                      ('fill', round(y - 60.0 * s, 2), 5.0, 1.3, 0.6, 0.14, None)]
    if kind == 'window':
        return 0.14, [('window', round(y - 65.0 * s, 2), 12.0, 1.2, 0.9, 1.6, (1.0, 0.95, 0.88)),
                      ('bounce', round(y + 100.0 * s, 2), 0.0, 1.2, 0.9, 0.2, None)]
    if kind == 'top':
        return 0.18, [('top', round(0.5 * y, 2), 58.0, 1.1, 0.5, 1.8, None),
                      ('under', round(y, 2), -30.0, 1.1, 0.6, 0.25, None)]
    raise KeyError(f'light rig {kind!r}: studio, hard, window, top')


def rig_calls(kind, cam_yaw=0.0, side=1.0):
    """A studio rig as primitive calls: env.world_grey, then one env.light 'softbox' per rig light. fix4: each light
    names colour_model COLOUR_MODEL (its colour is rgb, which no model changes; env.light refuses a call without it)."""
    level, lights = rig_lights(kind, cam_yaw, side)
    calls = [{'tool': T('env_world_grey'), 'args': {'level': float(level), 'rgb': [float(x) for x in RIG_WORLD_RGB]}}]
    for nm, az, el, d, size, rel, rgb in lights:
        calls.append({'tool': T('env_light'), 'args': {
            'kind': 'softbox', 'azimuth_deg': round(wrap180(az), 2), 'elevation_deg': float(el), 'distance_m': float(d),
            'size_m': float(size), 'power_w': round(KEY_E * float(rel) * (float(d) / 0.9) ** 2, 4), 'colour_k': None,
            'reference_k': None, 'rgb': [float(x) for x in (rgb or (1.0, 1.0, 1.0))], 'name': f'rig_{kind}_{nm}',
            'colour_model': COLOUR_MODEL}})
    return calls


def exposure_args(eps_ev, cam_yaw, cam_pitch, face_box=None, mode=EXPOSURE_MODE):
    return {'mode': mode, 'eps_ev': float(eps_ev), 'card_az_deg': round(wrap180(cam_yaw), 2),
            'card_el_deg': float(cam_pitch), 'face_box': [float(x) for x in (face_box or FACE_BOX)]}


# ------------------------------------------------------------------------------------------------ the skill
def draw_practical(rng, kind, cam_yaw, cam_pitch, cam_dist, ref_k, name, ratio_range=None, align_az=None,
                   hdri_rgb=None):
    """One practical light of `kind` placed relative to the camera axis. ratio_range overrides the kind's ratio to
    the ambient; align_az (degrees, after the HDRI's rotation) puts a window key within 15 degrees of the HDRI's own
    dominant light instead of a random side. A coloured kind gets colour_k with reference_k = the HDRI's whitebalance;
    the fill gets the HDRI's mean colour (hdri_rgb, luminance 1; None = resolved by env_light from the loaded HDRI).
    Returns (env.light args, why). fix3: ref_k is checked like every reference_k (check_reference_k), so a catalogue
    whitebalance below REFERENCE_K_MIN fails when drawn, not later in env.light. fix4: every light's args name
    colour_model COLOUR_MODEL, the fill's too (it draws no random number, so it moves nothing else); no parameter
    changes it."""
    check_reference_k(ref_k)
    K = KINDS[kind]
    side = 1.0 if rng.random() < 0.5 else -1.0
    lo, hi = K['d_az']
    if lo >= 0.0 and kind not in CAMERA_KINDS:                 # one side of the camera or the other
        d_az = side * uni(rng, (lo, hi), 1)
    else:
        d_az = uni(rng, (lo, hi), 1)
    az = round(wrap180(cam_yaw + d_az), 1)
    aligned = False
    if kind == 'window':                       # drawn either way: aligning moves this window's azimuth only
        jitter = uni(rng, (-15.0, 15.0), 1)
        if align_az is not None:
            az = round(wrap180(float(align_az) + jitter), 1)
            d_az, aligned = round(wrap180(az - cam_yaw), 1), True
    el = round(cam_pitch + uni(rng, K['el'], 1), 1) if kind in CAMERA_KINDS else uni(rng, K['el'], 1)
    dist = round(float(cam_dist), 3) if kind in CAMERA_KINDS else uni(rng, K['dist'], 2)
    size = uni(rng, K['size'], 3)
    ratio = log_uni(rng, ratio_range or K['ratio'], 3)
    args = {'kind': kind, 'azimuth_deg': az, 'elevation_deg': el, 'distance_m': dist, 'size_m': size,
            'power_w': irradiance_ratio_to_power(K['light'], ratio, dist, area_m2=kind_area_m2(kind, size)),
            'colour_k': None, 'reference_k': None, 'rgb': None, 'name': name, 'colour_model': COLOUR_MODEL}
    if K['k'] is None:                                         # a bounce takes the ambient light's own colour
        args['rgb'] = None if hdri_rgb is None else [round(float(x), 6) for x in hdri_rgb]
        args['colour_from'] = 'hdri_mean'
    else:
        args['colour_k'] = round(uni(rng, K['k'], 0), 0)
        args['reference_k'] = None if ref_k is None else float(ref_k)
    return args, {'kind': kind, 'd_az_from_camera': d_az, 'ratio_to_ambient_at_strength_1': ratio,
                  'aligned_with_hdri_light': aligned}


class HDRIMissing(FileNotFoundError):
    pass


def environment_draw(class_name, rng, catalogue=None, cam_yaw=0.0, cam_pitch=0.0, cam_dist=1.5, available=None,
                     on_missing='raise', allow_flags=(), studio_hdri_p=STUDIO_HDRI_P, stats=None, shot=None,
                     face_box=None):
    """One environment of `class_name` for one picture, from rng (a random.Random or an int seed: the shot's own
    stream). cam_yaw/cam_pitch (degrees, the shot's camera about the face, as in mhc_spec CAMERA_BASE) and cam_dist (m)
    place camera-relative lights and the meter's card. The HDRI comes from the WHOLE catalogue; available = ids with a
    file at hand (None = do not check): a drawn id without a file raises HDRIMissing (on_missing='raise', default) or
    is redrawn among the available ids with a sub-seed drawn for every record (on_missing='redraw': recorded in
    'why'; no later pick moves). stats: None (default) = the FROZEN stats file only (env_stats.load_frozen, pinned by
    its sha256; the draw refuses to run without it: FrozenStatsError), False = none, explicitly; see resolve_stats.
    fix3: a frozen set (the pinned file or a load_frozen() result) draws only from the catalogue it was made for
    (env_stats.check_frozen_catalogue: rules_version and listing_sha256), and an HDRI it has no entry for is refused
    (FrozenStatsError either way).
    The stats change four things (fix2, review 2 B4): shot s3's hard-light pool counts a measured sun share (so the
    HDRI picked can differ), env.hdri pins the file's md5, an indoor window key stands where the HDRI's own light comes
    from (its azimuth only), and a fill takes the HDRI's mean colour; every other number is the same, because every
    random number is drawn either way. shot: a SHOT_CLASSES key or mhc_spec shot name (s3 = hard light only, s5 =
    close-up aperture). Deterministic per seed, catalogue and stats file. fix4: every env.light it writes (practicals
    coloured by temperature, fills, studio rig lights) names colour_model COLOUR_MODEL ('bradford'), always: no
    parameter asks for another model, and every other key of the record is v4's for the same arguments."""
    rng = as_rng(rng)
    cat = catalogue if isinstance(catalogue, dict) else load_catalogue(catalogue)
    if class_name not in CLASS_WEIGHTS:
        raise KeyError(f'environment class {class_name!r}: {sorted(CLASS_WEIGHTS)}')
    if on_missing not in ('raise', 'redraw'):
        raise KeyError(f"on_missing {on_missing!r}: 'raise', 'redraw'")
    frozen_in = stats
    stats, stats_source, stats_sha = resolve_stats(stats)
    if stats_source in ('frozen', 'frozen_unpinned'):
        # fix3 (review 3 item 4): the frozen set only with the catalogue it was made for (every draw, rigs too)
        S.check_frozen_catalogue(frozen_in if isinstance(frozen_in, dict) else S.load_frozen(), cat)
    sk = shot_kind(shot)
    rec = {'env_version': ENV_VERSION, 'class': class_name, 'source': None, 'hdri_id': None, 'shot': shot,
           'camera': {'yaw': float(cam_yaw), 'pitch': float(cam_pitch), 'dist_m': float(cam_dist)}, 'camera_set': None,
           'provenance': {'catalogue': {'rules_version': cat.get('rules_version'),
                                        'listing_sha256': cat.get('listing_sha256')},
                          'stats': {'source': stats_source, 'sha256': stats_sha, 'version': M.STATS_VERSION,
                                    'md5': None, 'used': False, 'entry_sha256': None}},
           'calls': [{'tool': T('env_lights_clear'), 'args': {}}], 'resolved': False, 'why': {}}
    if class_name == 'studio' and rng.random() >= float(studio_hdri_p):
        kind = choose(rng, STUDIO_RIGS)
        side = 1.0 if rng.random() < 0.5 else -1.0
        eps = M.draw_eps(rng)
        rec.update(source='rig', hdri_id=None)
        rec['calls'] += rig_calls(kind, cam_yaw, side)
        rec['calls'].append({'tool': T('camera_white_balance'), 'args': {'kelvin': None, 'reference_k': None,
                                                                          'tint_offset': 0.0}})   # off, as today
        rec['calls'].append({'tool': T('camera_exposure'), 'args': exposure_args(eps, cam_yaw, cam_pitch, face_box)})
        rec['why'] = {'rig': kind, 'side': side, 'from': 'mhc_spec.light(kind, cam_yaw, side), KEY_E x rel x (d/0.9)^2',
                      'eps_ev': eps}
        return rec
    hard = sk == 'hard'
    ids = pool(cat, class_name, allow_flags, hard_light=hard, stats=stats)
    if not ids:
        raise LookupError(f'no HDRI of class {class_name!r} in the catalogue'
                          + (' with hard light' if hard else ''))
    token, sub = rng.getrandbits(SUB_SEED_BITS), rng.getrandbits(SUB_SEED_BITS)    # both drawn for every record
    hid = pick(ids, token)
    why_missing = None
    if available is not None and hid not in available:
        if on_missing == 'raise':
            raise HDRIMissing(f'drawn HDRI {hid!r} (class {class_name}) has no file at hand; fetch it or draw with '
                              f"on_missing='redraw'")
        have = [k for k in ids if k in available]
        if not have:
            raise HDRIMissing(f'no HDRI of class {class_name!r} has a file at hand (drawn {hid!r})')
        why_missing = {'missing_hdri': hid, 'redraw_sub_seed': sub, 'redrawn_among': len(have)}
        hid = pick(have, sub)
    if stats_source in ('frozen', 'frozen_unpinned') and hid not in stats:
        # fix3: a catalogue that names the frozen set's catalogue but lists an id the set has no entry for (edited by
        # hand): the draws that pick that id are refused, the others are as before
        raise S.FrozenStatsError(f'the frozen HDRI stats have no entry for {hid!r} (class {class_name}), drawn from a '
                                 f'catalogue that names the frozen set\'s own: an id added after the freeze?')
    e = cat['entries'][hid]
    st = (stats or {}).get(hid)
    rot = uni(rng, (0.0, 360.0), 1)
    strength = log_uni(rng, STRENGTH_RANGE)
    ref_k = e.get('whitebalance_k')
    rec.update(source='hdri', hdri_id=hid)
    hargs = {'hdri_id': hid, 'rotation_deg': rot, 'strength': strength}
    if st and st.get('md5'):
        hargs['md5'] = st['md5']                    # the draw used this file's numbers: pin it
    calls = [{'tool': T('env_hdri'), 'args': hargs}]
    night_place = None
    if class_name == 'night':
        night_place = 'street' if e.get('place_class') == 'street' else 'other'
        pk = 'night_street' if night_place == 'street' else 'night_other'
    else:
        pk = 'studio_hdri' if class_name == 'studio' else class_name
    rule = PRACTICALS[pk]
    n = _pick_index(rng, rule['n'])                            # 0, 1 or 2 practical lights
    kinds_table = dict(rule['kinds'])
    night_indoor = 'night_indoor' in (e.get('info_flags') or [])
    if night_indoor:
        for a, b in ARTIFICIAL_ONLY.items():
            if a in kinds_table:
                kinds_table[b] = kinds_table.get(b, 0.0) + kinds_table.pop(a)
    lights, why_l, used = [], [], set()
    align = None
    if st and e.get('environment') == 'indoor':
        horiz = float(st.get('dominance', 0.0)) * math.cos(math.radians(float(st.get('dominant_el_deg', 90.0))))
        if horiz >= ALIGN_MIN_HORIZONTAL:
            align = round(wrap180(float(st['dominant_az_deg']) + rot), 1)
    hdri_rgb = None
    if st and st.get('mean_rgb'):
        lum = float(sum(a * b for a, b in zip(st['mean_rgb'], M.LUM)))
        hdri_rgb = [float(x) / max(lum, 1e-9) for x in st['mean_rgb']] if lum > 0 else None
    for i in range(n):
        k = choose(rng, {kk: w for kk, w in kinds_table.items() if not (kk in used and kk in ('screen', 'flash', 'ring'))}
                   or kinds_table)
        used.add(k)
        args, why = draw_practical(rng, k, float(cam_yaw), float(cam_pitch), float(cam_dist), ref_k, f'p{i}_{k}',
                                   ratio_range=(rule.get('ratio') or {}).get(k), align_az=align, hdri_rgb=hdri_rgb)
        lights.append({'tool': T('env_light'), 'args': args})
        why_l.append(why)
    calls += lights
    # white balance: a camera setting around the HDRI's own whitebalance (None: around 'as published')
    warm = (e.get('light_type') in ('artificial', 'mixed')) or class_name == 'night' or night_indoor
    shift = max(-WB_CLIP_MIRED, min(WB_CLIP_MIRED, rng.gauss(WB_WARM_BIAS_MIRED if warm else 0.0, WB_SIGMA_MIRED)))
    ref = float(ref_k or NEUTRAL_K)
    camera_k = round(1e6 / (mired(ref) + shift), 0)
    calls.append({'tool': T('camera_white_balance'), 'args': {'kelvin': camera_k, 'reference_k': ref_k,
                                                              'tint_offset': 0.0}})
    u_fstop = rng.random()                          # drawn for every record: the shot never moves later draws
    eps = M.draw_eps(rng)
    calls.append({'tool': T('camera_exposure'), 'args': exposure_args(eps, cam_yaw, cam_pitch, face_box)})
    if sk == 'close':
        lo, hi = CLOSE_UP_FSTOP
        rec['camera_set'] = {'dof': True, 'fstop': round(math.exp(math.log(lo) + u_fstop * (math.log(hi) - math.log(lo))), 1)}
    rec['calls'] += calls
    rec['provenance'].update(
        hdri={'files_hash': e.get('files_hash'), 'img_version': e.get('img_version'), 'vault': e.get('vault'),
              'md5': hargs.get('md5')},
        pool={'n': len(ids), 'sha256': pool_hash(ids), 'hard_light_only': hard})
    rec['provenance']['stats'].update(md5=(st or {}).get('md5'), used=bool(st), entry_sha256=entry_sha(st))
    rec['why'] = {'pool_size': len(ids), 'hdri_whitebalance_k': ref_k, 'wb_shift_mired': round(shift, 2),
                  'wb_warm_bias': bool(warm), 'n_practicals': n, 'practicals': why_l, 'night_indoor': night_indoor,
                  'night_place': night_place, 'hdri_light_az_after_rotation': align, 'eps_ev': eps,
                  'hdri_meta': {k: e.get(k) for k in ('category', 'place_class', 'environment', 'time_of_day',
                                                      'light_type', 'contrast', 'weather', 'max_resolution')}}
    if why_missing:
        rec['why']['redraw'] = why_missing
    return rec


def _pick_index(rng, probs):
    x = rng.random() * sum(probs)
    acc = 0.0
    for i, p in enumerate(probs):
        acc += p
        if x < acc:
            return i
    return len(probs) - 1


# per-shot class weights for one character's five shots (mhc_spec shot order); see the design note for the reasons
SHOT_CLASSES = {
    's1_front_neutral_soft':      {'studio': 0.55, 'home': 0.15, 'public_indoor': 0.15, 'park_nature': 0.10, 'office': 0.05},
    's2_threequarter_smile_soft': {'home': 0.25, 'cafe_shop': 0.20, 'public_indoor': 0.20, 'studio': 0.15,
                                   'park_nature': 0.15, 'office': 0.05},
    's3_threequarter_hard':       {'street': 0.40, 'park_nature': 0.30, 'beach_mountain': 0.30},
    's4_angle_neutral':           {'night': 0.30, 'public_indoor': 0.20, 'studio': 0.20, 'cafe_shop': 0.15, 'street': 0.15},
    's5_close':                   {'studio': 0.45, 'home': 0.20, 'public_indoor': 0.20, 'cafe_shop': 0.10, 'office': 0.05},
}


def shot_classes_draw(rng, shots=None, table=None):
    """The environment class of each of one character's shots, drawn in shot order without replacement: a shot draws
    from its own weights minus the classes earlier shots took, and from all its weights again when none is left."""
    rng = as_rng(rng)
    table = table or SHOT_CLASSES
    used, out = set(), {}
    for sh in (shots or list(table)):
        w = {k: v for k, v in table[sh].items() if k not in used} or dict(table[sh])
        out[sh] = choose(rng, w)
        used.add(out[sh])
    return out


def class_draw(rng, weights=None, exclude=()):
    """A class name from the class mix (CLASS_WEIGHTS unless given), skipping `exclude`."""
    rng = as_rng(rng)
    w = {k: v for k, v in (weights or CLASS_WEIGHTS).items() if k not in exclude}
    return choose(rng, w)


# ------------------------------------------------------------------------------------------------ run and replay
def _call(prims, c):
    if c['tool'] not in prims:
        raise KeyError(f"no primitive {c['tool']!r} (have {sorted(prims)})")
    return prims[c['tool']](**json.loads(json.dumps(c.get('args') or {})))


def record_version(record):
    """fix4: the env_draw version number a record's env_version names ('env_draw v5 (...)' -> 5), or None when it names
    none (for messages; what a record may run is RECORD_VERSIONS, by the exact string)."""
    m = re.match(r'env_draw v(\d+)\b', str(record.get('env_version') or ''))
    return int(m.group(1)) if m else None


def run_version(record):
    """fix4: the version this module runs a record as, 3, 4 or 5, from its env_version's EXACT string
    (RECORD_VERSIONS); None for a record without one, with an edited one, or with a version not run here."""
    ev = record.get('env_version')
    return RECORD_VERSIONS.get(ev) if isinstance(ev, str) else None


def colour_model_problems(record):
    """fix4, no silent default: [(index of the call, or None for the whole record, why)]; [] = the record's lights have
    one colour model each, decided by the record's env_version, never by a missing field alone:
      * env_version must be one of RECORD_VERSIONS, exactly (v3 fix2, v4 fix3, v5 this module). A record without one
        (built by hand: forged, not legacy), with an unreadable one, or with another (v1, v2: fix1's models, which this
        module does not have; a later version this module does not know) is refused as a whole.
      * v3 / v4 (LEGACY_VERSIONS): an env.light may name no colour_model (None counts as none) or 'rec709_div', and
        runs as COLOUR_MODEL_LEGACY (with_colour_models); one naming 'bradford' was edited (v3 / v4 never wrote the
        field) and would not render as it did: refused.
      * v5: every env.light names colour_model (whatever its colour comes from: env.light refuses a call without it).
      * any version: a colour_model that is not one of COLOUR_MODELS.
    run and replay refuse a record with problems before any call (with_colour_models)."""
    ev = record.get('env_version')
    v = run_version(record)
    if v is None:
        n = record_version(record)
        if ev is None or ev == '':
            why = 'it names no env_version: a record without a version is refused (forged), never treated as legacy'
        else:
            why = (f'env_version {ev!r} is not one this module runs ({sorted(RECORD_VERSIONS)}): '
                   + ('not a version string' if n is None else
                      'v1 and v2 coloured lights with fix1 models this module does not have' if n < 3 else
                      'a later version, unknown here' if n > 5 else 'not the exact string its version wrote'))
        return [(None, why)]
    out = []
    for i, c in enumerate(record.get('calls') or []):
        if c.get('tool') != T('env_light'):
            continue
        cm = (c.get('args') or {}).get('colour_model')
        if cm is None:
            if v not in LEGACY_VERSIONS:
                out.append((i, f'it names no colour_model: a v{v} record names it on every env.light, one of '
                               f'{COLOUR_MODELS}'))
        elif not (isinstance(cm, str) and cm in COLOUR_MODELS):
            out.append((i, f'colour_model {cm!r} is not one of {COLOUR_MODELS}'))
        elif v in LEGACY_VERSIONS and cm != COLOUR_MODEL_LEGACY:
            out.append((i, f'a v{v} record predates colour_model: its lights are {COLOUR_MODEL_LEGACY!r}, not {cm!r}'))
    return out


def with_colour_models(record):
    """fix4: the record as this module runs it, a copy in which every env.light names its colour model: a v3 / v4
    record's lights that name none (or None) get COLOUR_MODEL_LEGACY ('rec709_div', the model those records were drawn
    and rendered with: they replay to the bit); a v5 record comes back as it is. ValueError, naming each problem, for
    any colour_model_problems (no or unknown env_version, a v5 light without the field, a v3 / v4 light naming
    'bradford', an unknown model). run and replay call it before any primitive; a caller that executes a record's calls
    itself (mh_trial's pv2_character.plan does) must pass the record through it first, or env.light refuses the
    lights of a v3 / v4 record."""
    bad = colour_model_problems(record)
    if bad:
        raise ValueError(f"record {record.get('env_version')!r}: its lights' colour models cannot be decided (fix4: no "
                         f"silent default), nothing run: "
                         + '; '.join(why if i is None else f'call {i}: {why}' for i, why in bad[:4])
                         + (f' (+{len(bad) - 4})' if len(bad) > 4 else ''))
    rec = json.loads(json.dumps(record))
    if run_version(rec) in LEGACY_VERSIONS:
        for c in rec.get('calls') or []:
            if c.get('tool') == T('env_light'):
                if c.get('args') is None:
                    c['args'] = {}
                if c['args'].get('colour_model') is None:
                    c['args']['colour_model'] = COLOUR_MODEL_LEGACY
    return rec


def calls_with_colour_models(calls, env_version):
    """fix5 (review 4 finding 2): with_colour_models for a FLAT call list, which carries no env_version of its own
    (mh_trial pilot v2: pv2_character --replay re-runs a trace's 'calls'; e12a_calls.json). env_version is what the
    CALLER declares from the trace's recorded provenance (pilot v2: every record in trace['environments'] names
    ENV_VERSION_V3, and trace['env']['code']['mh_env_commit'] is 0f51567, the commit that wrote v3); this function
    cannot check that declaration, only apply it. Returns a copy of calls (every other call and key as given) in which
    each env.light names its colour model exactly as with_colour_models names it in a record of that version: v3 / v4
    lights without the field (or None) get COLOUR_MODEL_LEGACY, v5 calls come back as they are. ValueError, naming
    each problem by its index in calls, for what with_colour_models refuses: no env_version, an unknown or inexact one,
    a v5 light without the field, a v3 / v4 light naming 'bradford', an unknown model. One declared version covers
    the whole list: a caller whose list mixes records of several versions splits it first."""
    calls = list(calls or [])
    idx = [i for i, c in enumerate(calls) if isinstance(c, dict) and c.get('tool') == T('env_light')]
    bad = colour_model_problems({'env_version': env_version, 'calls': [calls[i] for i in idx]})
    if bad:
        raise ValueError(f'calls declared {env_version!r}: their lights\' colour models cannot be decided (fix4: no '
                         f'silent default), nothing run: '
                         + '; '.join(why if j is None else f'call {idx[j]}: {why}' for j, why in bad[:4])
                         + (f' (+{len(bad) - 4})' if len(bad) > 4 else ''))
    out = copy.deepcopy(calls)
    if RECORD_VERSIONS[env_version] in LEGACY_VERSIONS:
        for i in idx:
            if out[i].get('args') is None:
                out[i]['args'] = {}
            if out[i]['args'].get('colour_model') is None:
                out[i]['args']['colour_model'] = COLOUR_MODEL_LEGACY
    return out


def run(record, prims, stop_at=None):
    """Execute a drawn record ONCE through prims ({API tool name: callable(**args)} returning {'tool', 'args', 'set'}).
    Returns (resolved record, [(tool, result)]): the record with every call's args replaced by the args its primitive
    returned (the metered EV, the HDRI's md5, a fill's colour) and 'resolved': True. Store the resolved record.
    fix4: runs with_colour_models(record) (ValueError before any call when the record's colour models cannot be
    decided); a v3 / v4 record's lights run as 'rec709_div' and come back naming it, its env_version kept."""
    record = with_colour_models(record)
    out, calls = [], []
    for c in record['calls']:
        if stop_at and c['tool'] == stop_at:
            break
        res = _call(prims, c)
        calls.append({'tool': c['tool'], 'args': res.get('args', c.get('args'))})
        out.append((c['tool'], res))
    rec = json.loads(json.dumps(record))
    rec['calls'] = calls + json.loads(json.dumps(record['calls'][len(calls):]))
    rec['resolved'] = len(calls) == len(record['calls'])
    for c in calls:
        if c['tool'] == T('env_hdri') and rec.get('provenance', {}).get('hdri') is not None:
            rec['provenance']['hdri']['md5'] = c['args'].get('md5')
    return rec, out


def unresolved_calls(record):
    """The calls a replay could not repeat exactly: an exposure without a recorded EV, an HDRI without its file's
    md5, a fill without its colour."""
    bad = []
    for i, c in enumerate(record.get('calls') or []):
        a = c.get('args') or {}
        if c['tool'] == T('camera_exposure') and a.get('ev') is None:
            bad.append((i, c['tool'], 'no recorded ev'))
        if c['tool'] == T('env_hdri') and not a.get('md5') and not a.get('path'):
            bad.append((i, c['tool'], 'no md5'))
        if c['tool'] == T('env_light') and a.get('rgb') is None and a.get('colour_k') is None and a.get('colour_from'):
            bad.append((i, c['tool'], 'colour not resolved'))
    return bad


def replay(record, prims, stop_at=None):
    """Run a RESOLVED record's calls in order through prims; returns [(tool, result)]. Refuses a record that is not
    resolved (run() it first), so a replay sets the recorded EV and never re-meters. A tool missing from prims
    raises, so a replay never skips a step silently. fix4: replays with_colour_models(record), like run (a v3 / v4
    record's lights as 'rec709_div'; refused before any call when its colour models cannot be decided)."""
    record = with_colour_models(record)
    bad = unresolved_calls(record)
    if not record.get('resolved') or bad:
        raise ValueError(f'replay needs a resolved record (env_draw.run() it once and store that): {bad[:3]}')
    out = []
    for c in record['calls']:
        if stop_at and c['tool'] == stop_at:
            break
        out.append((c['tool'], _call(prims, c)))
    return out


def record_key(record):
    """A stable hash of what drives the render (the calls only)."""
    return hashlib.sha256(json.dumps(record['calls'], sort_keys=True).encode()).hexdigest()[:16]
