"""MetaHuman eyes in Cycles: iris colour, lid contact shadow, limbal ring, wet highlight, cornea depth. chargen mh_look.

Every function takes a head built by mh_trial/blender/mh_head.py and explicit parameters (the future agent tool
arguments). Nothing here runs unless it is called: the trial's default eye (mh_parts.eye_material) stays as it is.

  cat, params = sample_iris('mh13', 'T4_deep')        # deterministic per id; prior by skin tone group (IRIS_PRIOR)
  apply_iris(head, maps, params)                      # step A1: recolour the exported iris, keep its fibre pattern
  apply_iris(head, maps, dict(params, pattern_map=p)) #          the same with another Eyes_Color map as the structure
  apply_occlusion(head, {...})                        # step A2: the eye-occlusion shell as a lid contact shadow
  apply_wet(head, {...})                              # step A3: limbal ring (in apply_iris) + surface / highlight
  apply_cornea(head, {...})                           # step A4: recessed iris + refracting cornea shell (geometry)

IRIS COLOUR MODEL (documented, not a hue shift). The exported Eyes_Color.png is one golden-brown iris for every
character (checked: mh01 and mh13 are the same file). Its luminance, divided by its own radial mean, is kept as the
fibre pattern d (crypts d < 1, fibres d > 1). The colour comes from a three-layer picture of the iris (Lam and
Baranoski 2006, "A predictive light transport model for the human iris", Computer Graphics Forum 25(3): pigment
epithelium at the back, stroma, anterior border layer) reduced to three RGB bands (610 / 550 / 465 nm):

    tau(l)   = melanin x ((1 - pheo_share) x (l/550)^-3.33 + pheo_share x (l/550)^-4.75)
               pigment optical depth of the anterior layers; the two power laws are the eumelanin and pheomelanin
               absorption fits of Jacques 1998 as used by Donner and Jensen 2006 ("A spectral BSSRDF for shading
               human skin")
    Rstr(l)  = KM(a0 / (scatter x (l/550)^-scatter_power))      KM(x) = 1 + x - sqrt(x^2 + 2x)  (Kubelka-Munk)
               back-scatter of the unpigmented stroma over the dark pigment epithelium: Rayleigh-type (power 4) for
               blue eyes, flatter for grey
    R(l)     = Rstr x exp(-2 tau)  +  rho x (1 - exp(-2 tau))^2 / (2 tau)
               light that crosses the pigment twice and returns from the stroma, plus light scattered inside the
               pigmented layer (depth-averaged double pass; rho = its scattering albedo)

melanin near 0 gives blue or grey (structural colour), about 0.5-1 with a high pheomelanin share gives green and
amber, 2-5 gives brown and dark brown. The fibre pattern modulates the layers: melanin x d^-0.5c, scatter x d^c
(c = fibre_contrast), so fibres are lighter and less pigmented than crypts. 'ring_melanin' adds pigment around the
pupil (central heterochromia: the brown ring of hazel eyes). The constants a0 = 1 and rho = 0.16 and the seven presets
were fitted by me to typical iris colours (IRIS_PRESETS); the model is NOT validated against measured iris spectra.

STRUCTURE INPUT AND CALIBRATION (after the Unreal side exported Epic's own eye maps). The fibre pattern
can come from ANY Eyes_Color map: params['pattern_map'] = path (sample_iris(..., patterns=[...]) draws one per id).
The masks (pupil, limbus, sclera) stay this eye's own; only the luminance structure is read from the other map, divided
by that map's own radial mean. analyse_map finds the iris edge on any colour (golden maps: fall of the warm ratio;
others: the limbal ring's luminance minimum x a ratio; that ratio, the radii and the windows are in the anchor file).
The recolour was compared with Epic's default map, Epic's colour-only change of it (a blue-grey iris on the same
structure) and Epic's Iris008 pattern: zone colours (inner, mid and outer ring of the iris) by CIEDE2000, the fine
contrast of the fibre pattern and the correlation of the fine structure. The statistics measured on Epic's maps are
not in this repository. Findings: Epic's blue-grey keeps the default's structure at a lower contrast; this module's
'blue' and 'grey' from the default structure come out lighter and more violet than Epic's blue-grey; the model
fitted to Epic's map (the 'blue_grey' preset) comes much closer, and the rest is saturation this three-band model
does not reach (scatter_power at the fit's upper bound); with Iris008 as pattern_map the recolour follows Iris008's
structure, not the default's.
  Epic's Iris008 export mixes two colours along the structure (yellow streaks on blue-grey); this model has one pigment
  family plus the pupil ring, so that look is not reproduced.

PRIOR (IRIS_PRIOR). Published numbers used:
  * United States, 2014 survey of over 2,000 adults quoted by the American Academy of Ophthalmology and Healthline:
    brown 45 %, blue 27 %, hazel 18 %, green 9 %, other 1 %. World (popular summaries, weak sourcing): brown up to
    about 80 %, blue 8-10 %, hazel 5 %, amber 5 %, green 2 %.
  * Edwards et al. 2016 (Pigment Cell and Melanoma Research 29(2), "Iris pigmentation as a quantitative trait"):
    East Asian and South Asian samples are almost all brown (no blue in the East Asian sample), Europeans span blue
    to dark brown; central heterochromia is common in light European eyes.
  The table is my reading of those: the light-skin row is the US split with the brown share lowered for the lighter
  half of the population, the deep row is 97 % brown / dark brown with a small non-zero rest. Rows are parameters.
"""
import hashlib
import math
import os

LAM = (610.0, 550.0, 465.0)
A0 = 1.0
RHO = 0.16
CATEGORIES = ('dark_brown', 'brown', 'hazel', 'amber', 'green', 'blue', 'grey')
# melanin = pigment optical depth at 550 nm; pheo_share of it pheomelanin; scatter / scatter_power = stroma back-scatter
IRIS_PRESETS = {
    'dark_brown': {'melanin': 4.2, 'pheo_share': 0.75, 'scatter': 1.5, 'scatter_power': 1.0, 'ring_melanin': 0.0},
    'brown': {'melanin': 1.9, 'pheo_share': 0.8, 'scatter': 2.0, 'scatter_power': 1.0, 'ring_melanin': 0.6},
    'hazel': {'melanin': 0.75, 'pheo_share': 0.95, 'scatter': 2.2, 'scatter_power': 3.5, 'ring_melanin': 1.6},
    'amber': {'melanin': 0.95, 'pheo_share': 1.0, 'scatter': 3.0, 'scatter_power': 0.3, 'ring_melanin': 0.3},
    'green': {'melanin': 0.45, 'pheo_share': 1.0, 'scatter': 0.75, 'scatter_power': 4.0, 'ring_melanin': 0.7},
    'blue': {'melanin': 0.02, 'pheo_share': 0.5, 'scatter': 0.65, 'scatter_power': 4.0, 'ring_melanin': 0.25},
    'grey': {'melanin': 0.10, 'pheo_share': 0.9, 'scatter': 1.05, 'scatter_power': 3.6, 'ring_melanin': 0.15},
    # not a sampled class (no prior mass): the colour model FITTED to Epic's own colour-only export of the eye (zone
    # colours by CIEDE2000 and the fine contrast). scatter_power sits at the fit's upper bound (steeper than Rayleigh):
    # Epic's blue-grey is more saturated than this model reaches.
    'blue_grey': {'melanin': 0.195, 'pheo_share': 1.0, 'scatter': 0.316, 'scatter_power': 4.5, 'ring_melanin': 0.0,
                  'fibre_contrast': 1.32, 'radial_keep': 0.89},
}
# probability of each category given the skin tone group (rows sum to 1; see the module docstring for the sources)
IRIS_PRIOR = {
    'T1_light': {'dark_brown': 0.10, 'brown': 0.28, 'hazel': 0.17, 'amber': 0.03, 'green': 0.10, 'blue': 0.26, 'grey': 0.06},
    'T2_medium': {'dark_brown': 0.30, 'brown': 0.42, 'hazel': 0.13, 'amber': 0.04, 'green': 0.05, 'blue': 0.05, 'grey': 0.01},
    'T3_tan': {'dark_brown': 0.48, 'brown': 0.42, 'hazel': 0.05, 'amber': 0.03, 'green': 0.01, 'blue': 0.01, 'grey': 0.00},
    'T4_deep': {'dark_brown': 0.70, 'brown': 0.27, 'hazel': 0.015, 'amber': 0.010, 'green': 0.002, 'blue': 0.003, 'grey': 0.00},
}
IRIS_DEFAULTS = {
    'category': 'brown', 'melanin': 1.9, 'pheo_share': 0.8, 'scatter': 2.0, 'scatter_power': 1.0,   # the colour model
    'ring_melanin': 0.6,          # extra pigment optical depth around the pupil (0-3)
    'ring_radius': 0.45,          # where the ring ends, as a share of the iris radius (0.3-0.7)
    'ring_soft': 0.12,            # width of the ring's outer edge (share of the iris radius)
    'fibre_contrast': 1.0,        # 0 = flat colour, 1 = the exported pattern, up to 2
    'radial_keep': 0.5,           # how much of the exported iris's own radial shading stays (0-1)
    'limbal_width': 0.14,         # limbal ring: starts this share of the iris radius inside the edge (0.05-0.3)
    'limbal_strength': 0.6,       # 0 = none, 1 = black at the very edge
    'edge_soft': 0.05,            # softness of the iris / sclera transition (share of the iris radius)
    'pupil_soft': 0.04,           # softness of the pupil edge
    'sclera_gain': 1.0,           # multiplies the sclera colour (0.7-1.1)
    'pattern_rotation_deg': 0.0,  # turns the fibre pattern about the pupil (0 = as exported; pupil, sclera, veins stay)
    'pattern_map': None,          # path of ANY Eyes_Color map used as the fibre structure (None = this head's own map)
    'iris_radius_uv': None,       # measured from the map when None
    'pupil_radius_uv': None,
}
# IRIS_RADIUS_UV, PUPIL_RADIUS_UV (Epic's eye UV layout) and LIMBAL_MIN_TO_EDGE (iris edge = radius of the limbal ring's
# luminance minimum x this) are measured on Epic's eye maps: the anchor file's EYE_UV set (_eye_uv(), end of this file)
OCC_DEFAULTS = {
    'top_mm': 4.2,                # reach of the upper-lid shadow from the lid margin over the eye
    'bottom_mm': 1.4,             # reach of the lower-lid shadow
    'top_strength': 0.80,         # darkening at the upper lid margin (0-1)
    'bottom_strength': 0.25,
    'hardness': 1.0,              # exponent on the falloff (1 = smooth step, larger = tighter to the lid)
    'tint': (0.20, 0.09, 0.07),   # colour the eye is multiplied towards (Epic's ShadowTint is a parameter too)
    'offset_mm': 0.25,            # the shell is pushed out along its normals so it is in front of the eyeball
    'camera_only': True,          # True = Epic's behaviour (multiplies what the camera sees); False also dims the light
}
WET_DEFAULTS = {
    'sclera_roughness': 0.22,     # base lobe under the tear film (the trial's default is 0.06: mirror-like)
    'coat_roughness': 0.02,       # tear film
    'coat_ior': 1.376,
    'specular_level': 0.35,       # base lobe Specular IOR Level (the film carries the highlight)
}
CORNEA_DEFAULTS = {
    'iris_depth_mm': 0.35,        # extra depth of the iris plane behind the limbus plane
    'iris_cone_mm': 0.0,          # the pupil edge sits this much further back than the iris edge (0 = flat)
    'shell_uv': 1.10,             # the cornea shell ends at this multiple of the iris radius (in UV): just past the limbus
    'shell_offset_mm': 0.03,      # the shell floats this far above the eye surface
    'ior': 1.376,                 # cornea
    'roughness': 0.0,
    'iris_specular': 0.0,         # share of the eye's base specular kept on the iris under the shell (it is in fluid)
    'wall_dark': 0.35,            # darkening of the limbus band, where the recess leaves a wall (0 = off, 0-0.8).
                                  # 0.75 on the first 20-head sheets (ring too heavy on light irises), 0.35 after a 4-head test
}


# ------------------------------------------------------------------------------------------------ colour model
def _km(x):
    return 1.0 + x - math.sqrt(x * x + 2.0 * x)


def iris_rgb(melanin, pheo_share, scatter, scatter_power, a0=A0, rho=RHO):
    """Linear RGB reflectance of the iris for the model in the module docstring."""
    out = []
    for lam in LAM:
        tau = max(float(melanin), 0.0) * ((1.0 - pheo_share) * (lam / 550.0) ** -3.33 + pheo_share * (lam / 550.0) ** -4.75) + 1e-6
        rs = _km(a0 / max(float(scatter) * (lam / 550.0) ** -float(scatter_power), 1e-6))
        e = math.exp(-2.0 * tau)
        out.append(rs * e + rho * (1.0 - e) ** 2 / (2.0 * tau))
    return tuple(out)


def fibre_rgb(p, d, extra_melanin=0.0):
    """Colour at fibre-pattern level d (1 = the radial mean): fibres less pigmented and more scattering than crypts."""
    c = float(p.get('fibre_contrast', 1.0))
    return iris_rgb((p['melanin'] + extra_melanin) * d ** (-0.5 * c), p['pheo_share'], p['scatter'] * d ** c, p['scatter_power'])


def _unit(key):
    """Deterministic number in [0, 1) from a string."""
    return int(hashlib.sha256(key.encode()).hexdigest()[:12], 16) / float(16 ** 12)


def tone_group(tone_bin=None, albedo_lum=None):
    """Skin tone group for the prior: the generation spec's tone bin when known, else from the face albedo luminance."""
    if tone_bin in IRIS_PRIOR:
        return tone_bin
    if albedo_lum is None:
        return 'T2_medium'
    return 'T1_light' if albedo_lum > 0.27 else 'T2_medium' if albedo_lum > 0.16 else 'T3_tan' if albedo_lum > 0.08 else 'T4_deep'


def sample_iris(cid, tone_bin=None, albedo_lum=None, salt='iris_v1', prior=None, category=None, rotate_pattern=False,
                patterns=None):
    """(category, parameters) for a character id: same id and salt -> same eyes. `category` forces the colour class.
    `patterns`: paths of Eyes_Color maps to draw the fibre structure from (one per id; None = the head's own map)."""
    group = tone_group(tone_bin, albedo_lum)
    pr = (prior or IRIS_PRIOR)[group]
    if category is None:
        u, acc = _unit(f'{salt}|{cid}|category'), 0.0
        category = CATEGORIES[0]
        for k in CATEGORIES:
            acc += pr.get(k, 0.0)
            if u < acc / max(sum(pr.values()), 1e-9):
                category = k
                break
    base = IRIS_PRESETS[category]
    p = dict(IRIS_DEFAULTS, category=category, **base)

    def jit(name, spread):                                     # log-uniform jitter in [1/spread, spread]
        return math.exp((2.0 * _unit(f'{salt}|{cid}|{name}') - 1.0) * math.log(spread))
    p['melanin'] = round(base['melanin'] * jit('melanin', 1.25), 4)
    p['scatter'] = round(base['scatter'] * jit('scatter', 1.15), 4)
    p['ring_melanin'] = round(base['ring_melanin'] * jit('ring', 1.5), 4)
    p['ring_radius'] = round(0.36 + 0.2 * _unit(f'{salt}|{cid}|ring_radius'), 3)
    p['limbal_strength'] = round(0.45 + 0.3 * _unit(f'{salt}|{cid}|limbal'), 3)
    if rotate_pattern:                                         # optional: every id gets its own turn of the fibre pattern
        p['pattern_rotation_deg'] = round(360.0 * _unit(f'{salt}|{cid}|pattern_rotation'), 1)
    if patterns:                                               # optional: every id draws one structure map
        pl = sorted(patterns)
        p['pattern_map'] = pl[min(int(_unit(f'{salt}|{cid}|pattern') * len(pl)), len(pl) - 1)]
    p['prior_group'] = group
    return category, p


# ------------------------------------------------------------------------------------------------ the exported map
def analyse_map(px):
    """px: Eyes_Color, H x W x 3 linear RGB (row 0 = bottom) -> iris and pupil radius in UV, iris luminance profile."""
    import numpy as np
    E = _eye_uv()                                              # radii, ratio and search windows of Epic's eye layout
    h, w = px.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot((xx + 0.5) / w - 0.5, (yy + 0.5) / h - 0.5)
    lum = px @ np.array([0.2126, 0.7152, 0.0722])
    warm = (px[..., 0] - px[..., 2]) / np.maximum(px[..., 0] + px[..., 2], 1e-4)       # iris: golden, sclera: near white
    edges = np.linspace(0.0, 0.30, 121)
    k = np.clip(np.digitize(r, edges) - 1, 0, 119)
    m = r < 0.30
    cnt = np.maximum(np.bincount(k[m], minlength=120), 1)
    lr = np.bincount(k[m], lum[m], minlength=120) / cnt
    wr = np.bincount(k[m], warm[m], minlength=120) / cnt
    rc = 0.5 * (edges[:-1] + edges[1:])
    dark = np.where(lr < 0.012)[0]
    pupil = float(rc[dark.max()]) if len(dark) and dark.min() <= 3 else E['pupil_fallback']
    lo = int(np.searchsorted(rc, pupil + 0.03))
    warm_in = float(np.mean(wr[(rc > pupil * 1.25) & (rc < E['inner_zone_max'])]))
    if warm_in > 0.15:
        # golden iris (the default export): the steepest fall of the warm ratio outside the pupil
        g = np.gradient(wr)
        edge, method = float(rc[lo + int(np.argmin(g[lo:110]))]), 'warm_fall'
    else:
        # any other iris colour: the limbal ring's luminance minimum (the warm ratio has no fall on blue or grey maps)
        sm = np.convolve(lr, np.ones(3) / 3.0, mode='same')
        sel = np.where((rc > E['limbal_search'][0]) & (rc < E['limbal_search'][1]))[0]
        edge, method = float(rc[sel[int(np.argmin(sm[sel]))]]) * E['limbal_min_to_edge'], 'limbal_min'
    if not E['iris_window'][0] <= edge <= E['iris_window'][1]:     # the eye mesh fixes the layout: fall back to it
        edge, method = E['iris_radius'], 'layout_default'
    inside = (rc > pupil * 1.25) & (rc < edge * 0.92)
    ref = float(np.median(lr[inside]))
    return {'pupil_radius_uv': round(pupil, 4), 'iris_radius_uv': round(edge, 4), 'lum_ref': round(ref, 5),
            'edge_method': method, 'warm_inside': round(warm_in, 3),
            'profile_r': [round(float(x), 4) for x in rc], 'profile_lum': [round(float(x), 5) for x in lr]}


def _smooth(v, lo, hi, out_lo=0.0, out_hi=1.0):
    import numpy as np
    t = np.clip((v - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
    return out_lo + t * t * (3.0 - 2.0 * t) * (out_hi - out_lo)


def recolour_px(px, params=None, pattern_px=None):
    """numpy mirror of apply_iris's node chain (calibration and tests; the float curve is read linearly here).
    px: this eye's Eyes_Color (linear RGB, row 0 = bottom); pattern_px: the structure map (None = px itself)."""
    import numpy as np
    P = dict(IRIS_DEFAULTS, **(params or {}))
    an = analyse_map(px)
    pp = px if pattern_px is None else pattern_px
    an_p = an if pattern_px is None else analyse_map(pp)
    r_iris = float(P['iris_radius_uv'] or an['iris_radius_uv'])
    r_pupil = float(P['pupil_radius_uv'] or an['pupil_radius_uv'])
    r_pat = float(an_p['iris_radius_uv']) if pattern_px is not None else r_iris
    if abs(r_pat / r_iris - 1.0) < 0.04:
        r_pat = r_iris
    h, w = px.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    u, v = (xx + 0.5) / w - 0.5, (yy + 0.5) / h - 0.5
    rn = np.hypot(u, v) / r_iris
    s, a = r_pat / r_iris, math.radians(float(P.get('pattern_rotation_deg') or 0.0))
    hp, wp = pp.shape[:2]
    us, vs = s * (u * math.cos(a) - v * math.sin(a)), s * (u * math.sin(a) + v * math.cos(a))
    ix, iy = np.clip(((us + 0.5) * wp).astype(int), 0, wp - 1), np.clip(((vs + 0.5) * hp).astype(int), 0, hp - 1)
    lum = pp[iy, ix] @ np.array([0.2126, 0.7152, 0.0722])
    xs = np.arange(25) / 24.0
    prof = np.clip(np.interp(xs * 1.25 * r_pat, an_p['profile_r'], an_p['profile_lum']), 0.0, 1.0)
    lref = np.interp(np.clip(rn / 1.25, 0.0, 1.0), xs, prof)
    d = lum / np.maximum(lref, 0.004)
    d_lo, d_hi = 0.45, 1.9
    fac = np.clip((d - d_lo) / (d_hi - d_lo), 0.0, 1.0)
    levels = (d_lo, 0.75, 1.0, 1.35, d_hi)
    pos = [(x - d_lo) / (d_hi - d_lo) for x in levels]

    def ramp(extra):
        cols = np.array([fibre_rgb(P, x, extra) for x in levels])
        return np.stack([np.interp(fac, pos, cols[:, c]) for c in range(3)], -1)
    ring = _smooth(rn, P['ring_radius'] - P['ring_soft'], P['ring_radius'] + P['ring_soft'], 1.0, 0.0)[..., None]
    col = ramp(0.0) * (1.0 - ring) + ramp(float(P['ring_melanin'])) * ring
    trend = np.minimum((lref / max(an_p['lum_ref'], 1e-4)) ** float(P['radial_keep']), 1.6)
    lim = _smooth(rn, 1.0 - P['limbal_width'], 1.0, 1.0, 1.0 - P['limbal_strength'])
    col = col * (trend * lim)[..., None]
    mask = (_smooth(rn, r_pupil / r_iris, r_pupil / r_iris + P['pupil_soft'])
            * _smooth(rn, 1.0 - P['edge_soft'], 1.0 + P['edge_soft'], 1.0, 0.0))[..., None]
    return px * float(P['sclera_gain']) * (1.0 - mask) + col * mask


def iris_stats(px, r_iris=None):
    """What two Eyes_Color maps are compared on: zone means (linear RGB) and the fine contrast of the fibre
    pattern (spread of log(luminance / ring mean) between 0.45 and 0.85 of the iris radius)."""
    import numpy as np
    r_iris = float(r_iris or _eye_uv()['iris_radius'])
    h, w = px.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    rn = np.hypot((xx + 0.5) / w - 0.5, (yy + 0.5) / h - 0.5) / r_iris
    lum = px @ np.array([0.2126, 0.7152, 0.0722])
    out = {}
    for k, (a0, a1) in (('all', (0.35, 0.90)), ('inner', (0.30, 0.50)), ('mid', (0.50, 0.75)), ('outer', (0.75, 0.92))):
        out[k] = [float(x) for x in px[(rn > a0) & (rn < a1)].mean(0)]
    m = (rn > 0.45) & (rn < 0.85)
    k = np.clip(((rn[m] - 0.45) / 0.01).astype(int), 0, 39)
    mean = np.bincount(k, lum[m], minlength=40) / np.maximum(np.bincount(k, minlength=40), 1)
    lg = np.log(np.maximum(lum[m], 1e-5) / np.maximum(mean[k], 1e-5))
    out['fine_contrast'] = float(lg.std())
    out['fine_p05_p95'] = [float(x) for x in np.exp(np.percentile(lg, [5, 95]))]
    out['fine_log'] = lg
    return out


def _image_px(path):
    import bpy
    import numpy as np
    im = bpy.data.images.load(path, check_existing=False)
    sm = im.copy()
    sm.scale(512, 512)
    px = np.empty(512 * 512 * 4, np.float32)
    sm.pixels.foreach_get(px)
    bpy.data.images.remove(sm)
    bpy.data.images.remove(im)
    px = px.reshape(512, 512, 4)[..., :3].astype(np.float64)
    return np.where(px <= 0.04045, px / 12.92, ((px + 0.055) / 1.055) ** 2.4)


# ------------------------------------------------------------------------------------------------ node helpers
class _N:
    def __init__(self, nt, tag, x0=-1500, y0=-500):
        self.nt, self.tag, self.k, self.x0, self.y0 = nt, tag, 0, x0, y0

    def new(self, kind, label, **props):
        n = self.nt.nodes.new(kind)
        n.name = n.label = f'{self.tag}{label}'
        n.location = (self.x0 + 190 * (self.k % 8), self.y0 - 170 * (self.k // 8))
        self.k += 1
        for a, v in props.items():
            setattr(n, a, v)
        return n

    def math(self, op, a, b=None, label=None, clamp=False):
        m = self.new('ShaderNodeMath', label or op.lower(), operation=op)
        m.use_clamp = clamp
        for i, x in enumerate((a, b)):
            if x is None:
                continue
            if isinstance(x, (int, float)):
                m.inputs[i].default_value = float(x)
            else:
                self.nt.links.new(x, m.inputs[i])
        return m.outputs[0]

    def smooth(self, value, lo, hi, label, out_lo=0.0, out_hi=1.0):
        m = self.new('ShaderNodeMapRange', label)
        m.interpolation_type = 'SMOOTHSTEP'
        m.clamp = True
        self.nt.links.new(value, m.inputs['Value'])
        m.inputs['From Min'].default_value, m.inputs['From Max'].default_value = float(lo), float(hi)
        m.inputs['To Min'].default_value, m.inputs['To Max'].default_value = float(out_lo), float(out_hi)
        return m.outputs['Result']

    def mix(self, fac, a, b, label, blend='MIX'):
        m = self.new('ShaderNodeMix', label, data_type='RGBA', blend_type=blend)
        m.clamp_factor = True
        for sock, x in ((m.inputs[0], fac), (m.inputs[6], a), (m.inputs[7], b)):
            if isinstance(x, (int, float)):
                sock.default_value = float(x)
            elif isinstance(x, (tuple, list)):
                sock.default_value = (*[float(v) for v in x][:3], 1.0)
            else:
                self.nt.links.new(x, sock)
        return m.outputs[2]

    def scale(self, colour, k, label):
        m = self.new('ShaderNodeVectorMath', label, operation='SCALE')
        self.nt.links.new(colour, m.inputs[0])
        if isinstance(k, (int, float)):
            m.inputs['Scale'].default_value = float(k)
        else:
            self.nt.links.new(k, m.inputs['Scale'])
        return m.outputs['Vector']

    def ramp(self, fac, stops, label):
        n = self.new('ShaderNodeValToRGB', label)
        cr = n.color_ramp
        cr.interpolation = 'LINEAR'
        while len(cr.elements) < len(stops):
            cr.elements.new(0.5)
        for e, (pos, rgb) in zip(cr.elements, stops):
            e.position = float(pos)
            e.color = (*[float(v) for v in rgb], 1.0)
        self.nt.links.new(fac, n.inputs['Fac'])
        return n.outputs['Color']

    def curve(self, value, pts, label):
        fc = self.new('ShaderNodeFloatCurve', label)
        cm = fc.mapping
        cm.use_clip = True
        cm.clip_min_x, cm.clip_max_x, cm.clip_min_y, cm.clip_max_y = 0.0, 1.0, 0.0, 1.0
        cv = cm.curves[0]
        while len(cv.points) > 2:
            cv.points.remove(cv.points[-1])
        cv.points[0].location, cv.points[1].location = pts[0], pts[-1]
        for x, y in pts[1:-1]:
            cv.points.new(x, y)
        for p in cv.points:
            p.handle_type = 'AUTO'
        cm.update()
        self.nt.links.new(value, fc.inputs['Value'])
        fc.inputs['Factor'].default_value = 1.0
        return fc.outputs['Value']


def _eye_material(head):
    o = head.meshes.get('eyeLeft_lod0_mesh')
    return o.data.materials[0] if o is not None and o.data.materials else None


def _remove_tagged(nt, tag):
    for n in [n for n in nt.nodes if n.name.startswith(tag)]:
        nt.nodes.remove(n)


def _radius_nodes(N, nt, r_iris):
    """rn = distance from the map centre / iris radius, from the material's UV node."""
    uvn = next((n for n in nt.nodes if n.bl_idname == 'ShaderNodeUVMap'), None)
    if uvn is None:
        uvn = N.new('ShaderNodeUVMap', 'uv')
    d = N.new('ShaderNodeVectorMath', 'uv_minus_centre', operation='SUBTRACT')
    nt.links.new(uvn.outputs['UV'], d.inputs[0])
    d.inputs[1].default_value = (0.5, 0.5, 0.0)
    ln = N.new('ShaderNodeVectorMath', 'uv_radius', operation='LENGTH')
    nt.links.new(d.outputs['Vector'], ln.inputs[0])
    return N.math('DIVIDE', ln.outputs['Value'], float(r_iris), label='rn')


# ------------------------------------------------------------------------------------------------ A1: iris colour
def apply_iris(head, maps, params=None, tag='mh_iris_'):
    """Recolour the iris of the head's eye material from the exported map's fibre pattern. Pupil, sclera and veins
    stay the map's. Calling it again replaces the previous recolour. Returns a record (parameters, measured radii,
    the three colours of the outer iris and of the pupil ring)."""
    import bpy
    P = dict(IRIS_DEFAULTS, **(params or {}))
    mat = _eye_material(head)
    if mat is None:
        return {'ok': False, 'why': 'no eye material'}
    nt = mat.node_tree
    tex = nt.nodes.get('tex_eyes_color')
    bsdf = next((n for n in nt.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled'), None)
    m = (maps or {}).get('eyes_color')
    if tex is None or bsdf is None or not m or not os.path.exists(m['path']):
        return {'ok': False, 'why': 'the eye material has no eyes_color texture'}
    pm = P.get('pattern_map')
    if pm and not os.path.exists(pm):
        return {'ok': False, 'why': f'pattern_map not found: {pm}'}
    _remove_tagged(nt, tag)
    an = analyse_map(_image_px(m['path']))                     # this eye's own map: where the iris and the pupil are
    an_p = analyse_map(_image_px(pm)) if pm else an            # the structure map: its radial mean and its iris radius
    r_iris = float(P['iris_radius_uv'] or an['iris_radius_uv'])
    r_pupil = float(P['pupil_radius_uv'] or an['pupil_radius_uv'])
    r_pat = float(an_p['iris_radius_uv']) if pm else r_iris
    if abs(r_pat / r_iris - 1.0) < 0.04:                       # Epic's maps share one layout; the edge estimate is good to about 2 %
        r_pat = r_iris
    N = _N(nt, tag)
    rn = _radius_nodes(N, nt, r_iris)
    # fibre pattern: map luminance / its radial mean
    bw = N.new('ShaderNodeRGBToBW', 'lum')
    pat = tex
    rot = float(P.get('pattern_rotation_deg') or 0.0)
    fit = r_pat / r_iris
    if pm or abs(rot) > 1e-6:                                   # a second texture node: another map and / or turned UVs
        if tex.inputs['Vector'].links:
            vec = tex.inputs['Vector'].links[0].from_socket
        else:
            uvn = next((n for n in nt.nodes if n.bl_idname == 'ShaderNodeUVMap'), None) or N.new('ShaderNodeUVMap', 'uv_pattern')
            vec = uvn.outputs['UV']
        if abs(fit - 1.0) > 1e-4:                               # the structure map's iris onto this eye's iris
            ms = N.new('ShaderNodeVectorMath', 'pattern_fit', operation='MULTIPLY_ADD')
            nt.links.new(vec, ms.inputs[0])
            ms.inputs[1].default_value = (fit, fit, 1.0)
            ms.inputs[2].default_value = (0.5 * (1.0 - fit), 0.5 * (1.0 - fit), 0.0)
            vec = ms.outputs['Vector']
        if abs(rot) > 1e-6:
            vr = N.new('ShaderNodeVectorRotate', 'pattern_rot', rotation_type='Z_AXIS')
            vr.inputs['Center'].default_value = (0.5, 0.5, 0.0)
            vr.inputs['Angle'].default_value = math.radians(rot)
            nt.links.new(vec, vr.inputs['Vector'])
            vec = vr.outputs['Vector']
        pat = N.new('ShaderNodeTexImage', 'tex_pattern')
        if pm:
            img = bpy.data.images.load(pm, check_existing=True)
            img.colorspace_settings.name = tex.image.colorspace_settings.name
            pat.image = img
        else:
            pat.image = tex.image
        pat.interpolation, pat.extension = tex.interpolation, tex.extension
        nt.links.new(vec, pat.inputs['Vector'])
    nt.links.new(pat.outputs['Color'], bw.inputs['Color'])
    xs = [i / 24.0 for i in range(25)]                        # curve input = rn / 1.25
    import numpy as np
    prof = np.interp([x * 1.25 * r_pat for x in xs], an_p['profile_r'], an_p['profile_lum'])
    pts = [(x, float(min(max(v, 0.0), 1.0))) for x, v in zip(xs, prof)]
    lref = N.curve(N.math('DIVIDE', rn, 1.25, label='rn_curve_x', clamp=True), pts, 'radial_lum')
    d = N.math('DIVIDE', bw.outputs['Val'], N.math('MAXIMUM', lref, 0.004, label='lref_floor'), label='fibre_d')
    d_lo, d_hi = 0.45, 1.9
    fac = N.math('DIVIDE', N.math('SUBTRACT', d, d_lo, label='d_minus_lo'), d_hi - d_lo, label='d_fac', clamp=True)
    levels = (d_lo, 0.75, 1.0, 1.35, d_hi)
    stops_o = [((x - d_lo) / (d_hi - d_lo), fibre_rgb(P, x)) for x in levels]
    stops_r = [((x - d_lo) / (d_hi - d_lo), fibre_rgb(P, x, float(P['ring_melanin']))) for x in levels]
    col_o = N.ramp(fac, stops_o, 'ramp_outer')
    col_r = N.ramp(fac, stops_r, 'ramp_ring')
    ring = N.smooth(rn, float(P['ring_radius']) - float(P['ring_soft']), float(P['ring_radius']) + float(P['ring_soft']), 'ring_mask', 1.0, 0.0)
    col = N.mix(ring, col_o, col_r, 'ring_mix')
    # the exported iris's own radial shading, partly kept
    trend = N.math('POWER', N.math('DIVIDE', lref, float(max(an_p['lum_ref'], 1e-4)), label='radial_trend', clamp=False),
                   float(P['radial_keep']), label='radial_trend_pow')
    col = N.scale(col, N.math('MINIMUM', trend, 1.6, label='trend_cap'), 'x_radial')
    # limbal ring
    lim = N.smooth(rn, 1.0 - float(P['limbal_width']), 1.0, 'limbal_mask', 1.0, 1.0 - float(P['limbal_strength']))
    col = N.scale(col, lim, 'x_limbal')
    # iris mask: outside the pupil, inside the limbus
    m_in = N.smooth(rn, r_pupil / r_iris, r_pupil / r_iris + float(P['pupil_soft']), 'pupil_mask')
    m_out = N.smooth(rn, 1.0 - float(P['edge_soft']), 1.0 + float(P['edge_soft']), 'edge_mask', 1.0, 0.0)
    mask = N.math('MULTIPLY', m_in, m_out, label='iris_mask')
    base = tex.outputs['Color']
    if abs(float(P['sclera_gain']) - 1.0) > 1e-6:
        base = N.scale(base, float(P['sclera_gain']), 'sclera_gain')
    out = N.mix(mask, base, col, 'iris_over_map')
    for lk in list(bsdf.inputs['Base Color'].links):
        nt.links.remove(lk)
    nt.links.new(out, bsdf.inputs['Base Color'])
    rec = {'ok': True, 'params': {k: (list(v) if isinstance(v, tuple) else v) for k, v in P.items()},
           'iris_radius_uv': r_iris, 'pupil_radius_uv': r_pupil, 'map_lum_ref': an_p['lum_ref'],
           'edge_method': an.get('edge_method'), 'pattern_iris_radius_uv': r_pat, 'pattern_edge_method': an_p.get('edge_method'),
           'rgb_outer_crypt_mean_fibre': [[round(c, 4) for c in fibre_rgb(P, x)] for x in (0.75, 1.0, 1.35)],
           'rgb_ring_mean': [round(c, 4) for c in fibre_rgb(P, 1.0, float(P['ring_melanin']))], 'nodes_added': N.k}
    mat['mh_iris'] = str(rec['params'])[:4000]
    return rec


def remove_iris(head, tag='mh_iris_'):
    mat = _eye_material(head)
    if mat is None:
        return
    nt = mat.node_tree
    tex = nt.nodes.get('tex_eyes_color')
    bsdf = next((n for n in nt.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled'), None)
    _remove_tagged(nt, tag)
    if tex is not None and bsdf is not None:
        nt.links.new(tex.outputs['Color'], bsdf.inputs['Base Color'])


# ------------------------------------------------------------------------------------------------ A2: lid shadow
def _boundary_vertices(me):
    import numpy as np
    n = len(me.loops)
    vi = np.empty(n, np.int32)
    me.loops.foreach_get('vertex_index', vi)
    ls = np.empty(len(me.polygons), np.int32)
    lt = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get('loop_start', ls)
    me.polygons.foreach_get('loop_total', lt)
    cnt = {}
    for s, t in zip(ls.tolist(), lt.tolist()):
        for j in range(t):
            a, b = int(vi[s + j]), int(vi[s + (j + 1) % t])
            k = (a, b) if a < b else (b, a)
            cnt[k] = cnt.get(k, 0) + 1
    out = set()
    for (a, b), c in cnt.items():
        if c == 1:
            out.add(a)
            out.add(b)
    return np.array(sorted(out), np.int64)


def occlusion_distances(V, boundary, eye_centres):
    """Per vertex of the occlusion shell: distance (mm) to the upper-lid part and to the lower-lid part of the
    shell's border on its own eye. V in metres (world), boundary = border vertex indices."""
    import numpy as np
    d_top = np.full(len(V), 99.0)
    d_bot = np.full(len(V), 99.0)
    cs = [np.asarray(c, np.float64) for c in eye_centres]
    side = np.argmin(np.stack([np.linalg.norm(V - c, axis=1) for c in cs], 1), 1)
    for s in range(len(cs)):
        vs = np.where(side == s)[0]
        bs = boundary[side[boundary] == s]
        if not len(vs) or len(bs) < 4:
            continue
        zc = np.median(V[bs, 2])
        # corners belong to both lids: split by height against the border's own middle
        up, lo = bs[V[bs, 2] >= zc], bs[V[bs, 2] < zc]
        for arr, dst in ((up, d_top), (lo, d_bot)):
            if len(arr):
                dd = np.linalg.norm(V[vs][:, None, :] - V[arr][None, :, :], axis=2).min(1) * 1000.0
                dst[vs] = dd
    return d_top, d_bot


def apply_occlusion(head, params=None, name=None):
    """The eye-occlusion shell ('eyeshell') as a lid contact shadow. Epic's M_eye_occlusion_unified is an unlit
    translucent material that multiplies the picture behind it by a ShadowTint inside masks along the upper, lower,
    inner and outer edge of the shell (and blurs that border). The Cycles equivalent here: a Transparent BSDF whose
    colour goes from white to the tint as a function of the distance to the lid margins, stored on the shell's
    vertices at the neutral face. The blur is not reproduced."""
    import bpy
    import numpy as np
    import mh_head
    P = dict(OCC_DEFAULTS, **(params or {}))
    obj = head.meshes.get('eyeshell_lod0_mesh')
    if obj is None:
        return {'ok': False, 'why': 'no eyeshell_lod0_mesh in this head'}
    V = mh_head.eval_world_verts(obj)
    bnd = _boundary_vertices(obj.data)
    d_top, d_bot = occlusion_distances(V, bnd, head.frame[2])
    me = obj.data
    for nm, arr in (('mh_occ_top', d_top), ('mh_occ_bot', d_bot)):
        at = me.attributes.get(nm) or me.attributes.new(nm, 'FLOAT', 'POINT')
        at.data.foreach_set('value', arr.astype(np.float32))
    mat = bpy.data.materials.get(name or f'MH_eye_occlusion_{head.cid}') or bpy.data.materials.new(name or f'MH_eye_occlusion_{head.cid}')
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    N = _N(nt, 'occ_', x0=-1200, y0=300)
    out = N.new('ShaderNodeOutputMaterial', 'output')
    tr = N.new('ShaderNodeBsdfTransparent', 'transparent')
    nt.links.new(tr.outputs[0], out.inputs['Surface'])
    ws = []
    for nm, reach, strength in (('mh_occ_top', P['top_mm'], P['top_strength']), ('mh_occ_bot', P['bottom_mm'], P['bottom_strength'])):
        a = N.new('ShaderNodeAttribute', f'attr_{nm}')
        a.attribute_name = nm
        f = N.smooth(a.outputs['Fac'], 0.0, float(reach), f'fall_{nm}', 1.0, 0.0)
        f = N.math('POWER', f, float(P['hardness']), label=f'hard_{nm}')
        ws.append(N.math('MULTIPLY', f, float(strength), label=f'w_{nm}'))
    w = N.math('MAXIMUM', ws[0], ws[1], label='w', clamp=True)
    if P['camera_only']:
        lp = N.new('ShaderNodeLightPath', 'light_path')
        w = N.math('MULTIPLY', w, lp.outputs['Is Camera Ray'], label='w_camera_only')
    col = N.mix(w, (1.0, 1.0, 1.0), tuple(P['tint']), 'tint_mix')
    nt.links.new(col, tr.inputs['Color'])
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    obj.hide_render = False
    obj.visible_shadow = not P['camera_only']
    # in front of the eyeball: a displace modifier along the normals, after the rig's deformation
    md = obj.modifiers.get('mh_occ_offset') or obj.modifiers.new('mh_occ_offset', 'DISPLACE')
    sc = max(abs(float(obj.matrix_world.to_scale()[0])), 1e-9)
    md.mid_level, md.strength, md.direction = 0.0, float(P['offset_mm']) * 1e-3 / sc, 'NORMAL'
    # is the shell's normal pointing away from the eye? (flip the offset if not)
    me.calc_loop_triangles() if hasattr(me, 'calc_loop_triangles') else None
    nrm = np.empty(len(me.vertices) * 3, np.float64)
    me.vertices.foreach_get('normal', nrm)
    nrm = nrm.reshape(-1, 3) @ np.array(obj.matrix_world.to_3x3()).T
    cs = [np.asarray(c, np.float64) for c in head.frame[2]]
    near = np.stack([np.linalg.norm(V - c, axis=1) for c in cs], 1).argmin(1)
    outward = np.einsum('ij,ij->i', nrm, V - np.stack(cs)[near])
    if np.median(outward) < 0:
        md.strength = -md.strength
    return {'ok': True, 'params': {k: (list(v) if isinstance(v, tuple) else v) for k, v in P.items()}, 'border_vertices': int(len(bnd)),
            'vertices': int(len(V)), 'd_top_mm_median': round(float(np.median(d_top[d_top < 90])), 2),
            'd_bot_mm_median': round(float(np.median(d_bot[d_bot < 90])), 2), 'normals_outward_share': round(float((outward > 0).mean()), 3),
            'material': mat.name}


def remove_occlusion(head, hidden_material=None):
    obj = head.meshes.get('eyeshell_lod0_mesh')
    if obj is None:
        return
    md = obj.modifiers.get('mh_occ_offset')
    if md is not None:
        obj.modifiers.remove(md)
    if hidden_material is not None:
        obj.data.materials.clear()
        obj.data.materials.append(hidden_material)


# ------------------------------------------------------------------------------------------------ A3: surface
def apply_wet(head, params=None):
    """Tear film over a rougher base: the trial's eye has a 0.06-rough base lobe under the coat, so the whole eye
    mirrors the studio. Here the base lobe is as rough as wet tissue and only the film (coat) carries the highlight."""
    P = dict(WET_DEFAULTS, **(params or {}))
    mat = _eye_material(head)
    if mat is None:
        return {'ok': False, 'why': 'no eye material'}
    b = next((n for n in mat.node_tree.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled'), None)
    old = {k: float(b.inputs[k].default_value) for k in ('Roughness', 'Coat Roughness', 'Coat IOR', 'Specular IOR Level')}
    b.inputs['Roughness'].default_value = float(P['sclera_roughness'])
    b.inputs['Coat Roughness'].default_value = float(P['coat_roughness'])
    b.inputs['Coat IOR'].default_value = float(P['coat_ior'])
    b.inputs['Specular IOR Level'].default_value = float(P['specular_level'])
    return {'ok': True, 'params': P, 'before': old}


# ------------------------------------------------------------------------------------------------ A4: cornea depth
def fit_sphere(X):
    """Least-squares sphere through points X (n x 3): (centre, radius)."""
    import numpy as np
    A = np.c_[2.0 * X, np.ones(len(X))]
    sol, *_ = np.linalg.lstsq(A, (X ** 2).sum(1), rcond=None)
    c = sol[:3]
    return c, float(np.sqrt(sol[3] + c @ c))


def cornea_geometry(co, uv_r, r_iris_uv, P, unit_mm):
    """New local coordinates of one eyeball with the iris recessed, the shell's vertex mask, and the numbers.
    co: n x 3 local coordinates, uv_r: per-vertex distance from the map centre, unit_mm: millimetres per local unit."""
    import numpy as np
    back = uv_r > 2.2 * r_iris_uv
    c, R = fit_sphere(co[back])
    ax = co[uv_r < 0.25 * r_iris_uv].mean(0) - c
    ax /= np.linalg.norm(ax)
    h = (co - c) @ ax
    front = h > 0.5 * R                                       # the map folds at the back of the eyeball: front cap only
    ring = front & (uv_r > 0.95 * r_iris_uv) & (uv_r < 1.30 * r_iris_uv)
    h_l = float(h[ring].min())                                # limbus plane: the lowest point of the first ring outside
    t = np.clip(uv_r / r_iris_uv, 0.0, 1.5)
    w = 1.0 - np.clip((t - 0.93) / (1.10 - 0.93), 0.0, 1.0) ** 2 * (3 - 2 * np.clip((t - 0.93) / (1.10 - 0.93), 0.0, 1.0))
    w = np.where(front, w, 0.0)
    h_flat = h_l - float(P['iris_depth_mm']) / unit_mm - float(P['iris_cone_mm']) / unit_mm * (1.0 - np.clip(t, 0, 1))
    new = co + (np.minimum(h_flat - h, 0.0) * w)[:, None] * ax[None, :]
    shell = front & (uv_r <= float(P['shell_uv']) * r_iris_uv)
    return new, shell, {'sphere_radius_mm': round(R * unit_mm, 3), 'apex_height_mm': round(float(h.max() - h_l) * unit_mm, 3),
                        'iris_plane_below_apex_mm': round(float(h.max() - (h_l - float(P['iris_depth_mm']) / unit_mm)) * unit_mm, 3),
                        'recessed_vertices': int((w > 0.5).sum()), 'shell_vertices': int(shell.sum())}, c, ax


def cornea_material(P, name='MH_cornea'):
    import bpy
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    gl = nt.nodes.new('ShaderNodeBsdfGlass')
    gl.inputs['IOR'].default_value = float(P['ior'])
    gl.inputs['Roughness'].default_value = float(P['roughness'])
    tr = nt.nodes.new('ShaderNodeBsdfTransparent')
    lp = nt.nodes.new('ShaderNodeLightPath')
    mx = nt.nodes.new('ShaderNodeMixShader')
    nt.links.new(lp.outputs['Is Shadow Ray'], mx.inputs[0])       # lights reach the iris unrefracted (no caustics)
    nt.links.new(gl.outputs[0], mx.inputs[1])
    nt.links.new(tr.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], out.inputs['Surface'])
    return m


def apply_cornea(head, maps=None, params=None, iris_radius_uv=None, scene=None):
    """Real depth between cornea and iris, built from the exported eyeball (one surface with a cornea bulge):
    the vertices inside the limbus move back to a slightly coned iris plane, and a copy of the original bulge becomes
    a refracting shell (glass, IOR 1.376) that also carries the wet highlight. The eye material's coat is switched
    off under the shell. Returns a record; the shell objects are added to head.extra (link them to the scene)."""
    import bmesh
    import bpy
    import numpy as np
    P = dict(CORNEA_DEFAULTS, **(params or {}))
    if iris_radius_uv is None:
        m = (maps or {}).get('eyes_color')
        iris_radius_uv = analyse_map(_image_px(m['path']))['iris_radius_uv'] if m and os.path.exists(m['path']) else _eye_uv()['cornea_iris_radius']
    rec = {'ok': True, 'params': P, 'iris_radius_uv': iris_radius_uv, 'eyes': {}}
    if scene is not None:
        # The shell lets shadow rays through unrefracted, so the light must not ALSO arrive along sampled paths through
        # the glass (it would be counted twice and the iris comes out pale): refractive caustics off for this scene.
        rec['caustics_refractive_before'] = bool(scene.cycles.caustics_refractive)
        scene.cycles.caustics_refractive = False
    cm = cornea_material(P, f'MH_cornea_{head.cid}')
    for key in ('eyeLeft_lod0_mesh', 'eyeRight_lod0_mesh'):
        obj = head.meshes.get(key)
        if obj is None or obj.get('mh_cornea_done'):
            continue
        me = obj.data
        nv = len(me.vertices)
        co = np.empty(nv * 3, np.float64)
        me.vertices.foreach_get('co', co)
        co = co.reshape(-1, 3)
        uvl = me.uv_layers.active
        uv = np.empty(len(me.loops) * 2, np.float64)
        uvl.data.foreach_get('uv', uv)
        vi = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get('vertex_index', vi)
        acc, cnt = np.zeros(nv), np.zeros(nv)                 # mean of the loops' own radii (a mean UV is wrong on seams)
        np.add.at(acc, vi, np.linalg.norm(uv.reshape(-1, 2) - 0.5, axis=1))
        np.add.at(cnt, vi, 1)
        uv_r = acc / np.maximum(cnt, 1)
        unit_mm = abs(float(obj.matrix_world.to_scale()[0])) * 1000.0
        new, shell, info, c, ax = cornea_geometry(co, uv_r, iris_radius_uv, P, unit_mm)
        # the shell: a copy of the eyeball before the iris moves, cut down to the cornea zone
        sh = obj.copy()
        sh.data = me.copy()
        sh.name = f'{obj.name}_cornea'
        sh.data.materials.clear()
        sh.data.materials.append(cm)
        bm = bmesh.new()
        bm.from_mesh(sh.data)
        bm.verts.ensure_lookup_table()
        off = float(P['shell_offset_mm']) / unit_mm
        for v in bm.verts:
            d = np.array(v.co) - c
            v.co = np.array(v.co) + off * d / max(np.linalg.norm(d), 1e-12)
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not shell[v.index]], context='VERTS')
        bm.to_mesh(sh.data)
        bm.free()
        for col in obj.users_collection:
            col.objects.link(sh)
        sh.visible_shadow = False
        head.extra.append(sh)
        # the eyeball: recess the iris (every shape key too, if there are any)
        d = (new - co).ravel()
        if me.shape_keys:
            for kb in me.shape_keys.key_blocks:
                k = np.empty(nv * 3, np.float64)
                kb.data.foreach_get('co', k)
                kb.data.foreach_set('co', k + d)
        me.vertices.foreach_set('co', new.ravel())
        me.update()
        obj['mh_cornea_done'] = True
        info['shell_object'] = sh.name
        rec['eyes'][key] = info
    # under the shell: no tear-film coat, no air-side specular on the iris, and a dark limbus (the wall of the recess)
    mat = _eye_material(head)
    if mat is not None:
        nt = mat.node_tree
        b = next((n for n in nt.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled'), None)
        wn = nt.nodes.get('mh_cornea_wall_dark')
        if wn is not None and wn.inputs[0].links:               # applied before: put the colour link back first
            nt.links.new(wn.inputs[0].links[0].from_socket, b.inputs['Base Color'])
        _remove_tagged(nt, 'mh_cornea_')
        N = _N(nt, 'mh_cornea_', y0=-1100)
        rn = _radius_nodes(N, nt, iris_radius_uv)
        outside = N.smooth(rn, float(P['shell_uv']) - 0.1, float(P['shell_uv']), 'outside_shell')
        cw = float(b.inputs['Coat Weight'].default_value)
        nt.links.new(N.math('MULTIPLY', outside, cw, label='coat_outside_shell'), b.inputs['Coat Weight'])
        sl = float(b.inputs['Specular IOR Level'].default_value)
        keep = N.math('MAXIMUM', outside, float(P['iris_specular']), label='spec_keep')
        nt.links.new(N.math('MULTIPLY', keep, sl, label='spec_under_shell'), b.inputs['Specular IOR Level'])
        if float(P['wall_dark']) > 0 and b.inputs['Base Color'].links:
            up = N.smooth(rn, 0.90, 1.0, 'wall_in')
            dn = N.smooth(rn, 1.03, 1.10, 'wall_out', 1.0, 0.0)
            band = N.math('MULTIPLY', up, dn, label='wall_band')
            k = N.math('SUBTRACT', 1.0, N.math('MULTIPLY', band, float(P['wall_dark']), label='wall_k0'), label='wall_k')
            src = b.inputs['Base Color'].links[0].from_socket
            nt.links.new(N.scale(src, k, 'wall_dark'), b.inputs['Base Color'])
    return rec


# ------------------------------------------------------------------------------------------------ eye-layout values
# The radii, the ratio and the search windows of Epic's eye UV layout are measured or set on Epic's eye maps, so they
# are not in this repository: they come from the anchor file's EYE_UV set (mh_hair/build_mh_anchors.py --drawn), read
# through mh_topology.anchor_set(). Without the file every use refuses with its "not built" message.
EYE_UV_NAMES = {'IRIS_RADIUS_UV': 'iris_radius', 'PUPIL_RADIUS_UV': 'pupil_radius',
                'LIMBAL_MIN_TO_EDGE': 'limbal_min_to_edge'}


def _topology():
    try:
        import mh_topology
    except ImportError:                                  # mh_hair is not on sys.path: it sits beside this folder
        import sys
        sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'mh_hair'))
        import mh_topology
    return mh_topology


def _eye_uv():
    """The anchor file's EYE_UV set: numbers as floats, ranges as (low, high) tuples."""
    return {k: tuple(float(x) for x in v) if isinstance(v, list) else float(v)
            for k, v in _topology().anchor_set('EYE_UV').items()}


def __getattr__(name):
    if name in EYE_UV_NAMES:
        return _eye_uv()[EYE_UV_NAMES[name]]
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
