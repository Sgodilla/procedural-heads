"""Hair pigment per strand (chargen P16, hairlib core; numpy only).

MOVED unchanged (tests/moved_sources.py): from h1/groom.py DEFAULTS, C_MAX, conc, EU_RATIO, PHEO_RATIO, colour_map,
strand_pigment, hair_model; from mh_hair/mh_strands.py fibre_rgb (its body names this module 'groom').
strand_pigment draws n values in a row, so its draws depend on the kept count (C5: one dropped strand shifts every later
strand's pigment). Under 'stable_v1' strand_pigment_ids indexes the values by strand id (D1), below the marker.
"""
import json
import math
import os
import sys

import numpy as np

groom = sys.modules[__name__]           # fibre_rgb's body reads groom.DEFAULTS and groom.colour_map

DEFAULTS = {'mirror': False, 'length_scale': 1.0, 'max_length_m': None, 'long_policy': 'drape', 'curl': None,
            'density': 1.0, 'hairline': {'target_thirds': 0.85, 'temple_thirds': 0.0, 'peak_thirds': 0.0}, 'seed': 0,
            'colour': {'melanin': 0.85, 'redness': 0.3, 'colour_map': 'note_v1', 'model': 'CHIANG', 'roughness': 0.28,
                       'radial_roughness': 0.3, 'coat': 0.0, 'ior': 1.55, 'offset_deg': 2.0, 'random_color': 0.0,
                       'random_roughness': 0.15, 'aspect_ratio': 0.85, 'conc_sigma': 0.2, 'grey_frac': 0.0,
                       'tip_bleach': 0.0, 'tip_roughness_add': 0.0, 'gradient': [0.3, 1.0]},
            'volume': None, 'clump': None, 'frizz': None, 'flyaways': None, 'baby_hairs': None,
            'thickness': {'root_radius_um': None, 'tip_ratio': 0.4, 'taper_start': 0.85, 'cut_tip': 0.9,
                          'density_comp': 'width'},
            'edge': None, 'part_fill': None, 'collision_offset_mm': 1.0, 'extend': None, 'relax': None}


C_MAX = 9.21                   # Cycles caps melanin concentration at -ln(1e-4) (svm/closure.h)


def conc(m):
    return float(-math.log(max(1.0 - float(m), 1e-4)))


EU_RATIO = 0.506 / 0.419        # Cycles / pbrt eumelanin absorption coefficients (all three channels: 1.2066-1.2076)


PHEO_RATIO = 0.343 / 0.187      # Cycles / pbrt pheomelanin (1.8325-1.8342)


def colour_map(c):
    """The person's v6 hair colour (melanin m, redness r) -> pigment concentration c and redness for the H1 material.
    'v6' keeps m (c = -ln(1 - m)) and r. 'note_v1' (research note 2.2, [I]): v6 draws dark hair up to m 0.995
    (c 5.3, a dark brown under Cycles' mapping) with redness 0.1-0.3, while the note puts black at c 6-9 and redness
    0-0.1; so c' = c up to c = 2 (brown and lighter unchanged), above it stretched linearly so that m 0.995 -> c 8
    (m 0.9997), and the redness is scaled by 1 at c' <= 1.5 down to 0.3 at c' >= 6. Rank order of colours is kept.
    'note_v2' (coordinator review 2026-11-09: blonde rendered ginger, grey orange, dark hair ashy; one rule for every
    person, parameters in the look's colour block):
      dark end   the note_v1 stretch, but it starts at dark_start_c (default 2.0) and reaches dark_c_0995 (default 8)
                 at m 0.995
      light end  blonde is eumelanin with little pheomelanin: redness x (light_red_lo + (1 - light_red_lo) x
                 clip((c' - light_c_lo) / (light_c_hi - light_c_lo))) (defaults 0.3, 0.4, 1.2: dev856's m 0.26 / r 0.3
                 -> r 0.09), and c' x light_conc_scale below light_c_hi (default 1.0, blended to 1 at light_c_hi)
      grey       (grey_frac > 0) handled in strand_pigment: white strands c grey_white_c (0.005), the pigmented
                 strands at least grey_dark_c (4.0, m 0.98) and the redness at most grey_red_max (0.05), so the
                 pigmented strands are dark and neutral, not a brown that tints the white hair orange
    'note_v3' (coordinator 2026-11-09: blonde from physics / published data, not from V6L; README 12f): Cycles'
    Chiang hair takes c = eumelanin + pheomelanin with absorption c_eu (0.506, 0.841, 1.653) + c_ph (0.343, 0.733,
    1.924) per hair diameter (kernel/closure/bsdf_util.h), i.e. pbrt's coefficients (0.419, 0.697, 1.37) / (0.187,
    0.4, 1.05) x EU_RATIO 1.2076 / PHEO_RATIO 1.8342, so pbrt's anchors (pbrt-v4 9.9: eumelanin roughly 8 black, 1.3
    brown, 0.3 blonde) are 6.62 / 1.08 / 0.25 here. The draw's eumelanin c x (1 - r) is kept (v6 draws are in these
    units already), with the note_v1 stretch above dark_start_c; pheomelanin is a constant trace pheo_pbrt (0.068 pbrt
    = 0.037 here: Ito et al. 2011, pheomelanin roughly constant from black to blond hair, about equal to eumelanin
    only in red hair; 0.068 makes brown 5 % pheomelanin as Borges et al. 2002 report for brown and blond hair, so
    blonde gets ~18 %, black ~1 %), unless the draw's redness >= red_min (0.5: red hair, the draw's own share).
    Chiang shading for every colour (no Huang switch).
    'note_v4' (coordinator 2026-11-09, after the ladder: pbrt's 0.3 reads golden-ginger in our back view, so the
    shade NAMES move one step lighter; a naming-map choice, not a change of the physics): note_v3, except that the
    draw's eumelanin below light brown (light_anchor_pbrt 0.62 pbrt) is stretched in log eumelanin so that the draw
    v6 meant as blonde (pbrt 0.3, dev856's m 0.26) lands on the new blonde 0.15 and pbrt 0.43 on the new dark blonde
    0.30: eu' = 0.62 x (eu / 0.62)^k, k = ln(0.15 / 0.62) / ln(0.3 / 0.62) = 1.955 (blonde_from_pbrt 0.3,
    blonde_to_pbrt 0.15); light brown and darker are unchanged; floor eu_floor_pbrt 0.02. New names: dark blonde
    0.30, blonde 0.15, light blonde ~0.08 (pbrt units).
    Returns (c, redness, record)."""
    m, r = float(c['melanin']), float(c['redness'])
    c0 = conc(m)
    cmap = c.get('colour_map', 'note_v1')
    if cmap == 'v6':
        return c0, r, {'map': 'v6', 'c': round(c0, 3), 'redness': r}
    if cmap in ('note_v3', 'note_v4'):
        s0, cend = float(c.get('dark_start_c', 2.0)), float(c.get('dark_c_0995', 8.0))
        k = (cend - s0) / (conc(0.995) - s0)
        eu0 = c0 * (1.0 - r)
        eu1 = eu0 if eu0 <= s0 else min(s0 + (eu0 - s0) * k, C_MAX)
        name_rec = {}
        if cmap == 'note_v4':
            a0 = float(c.get('light_anchor_pbrt', 0.62))
            bf, bt = float(c.get('blonde_from_pbrt', 0.3)), float(c.get('blonde_to_pbrt', 0.15))
            kn = math.log(bt / a0) / math.log(bf / a0)
            e_p = eu1 * EU_RATIO
            if e_p < a0:
                e_new = max(a0 * (e_p / a0) ** kn, float(c.get('eu_floor_pbrt', 0.02)))
                eu1 = e_new / EU_RATIO
            name_rec = {'naming_map': {'anchor_pbrt': a0, 'from_pbrt': bf, 'to_pbrt': bt, 'k': round(kn, 4),
                                       'eu_pbrt_draw': round(e_p, 4)}}
        if r >= float(c.get('red_min', 0.5)):
            ph, why = c0 * r, 'red draw: its own pheomelanin'
        else:
            ph, why = float(c.get('pheo_pbrt', 0.068)) / PHEO_RATIO, 'constant trace (Ito 2011)'
        c1 = min(eu1 + ph, C_MAX)
        r1 = ph / max(c1, 1e-9)
        return c1, r1, {'map': cmap, 'm_in': m, 'r_in': r, 'eu_in': round(eu0, 4), 'eu': round(eu1, 4),
                        'pheo': round(ph, 4), 'eu_pbrt': round(eu1 * EU_RATIO, 3), 'pheo_pbrt': round(ph * PHEO_RATIO, 3),
                        'pheo_rule': why, 'c': round(c1, 3), 'm': round(1 - math.exp(-c1), 5), 'redness': round(r1, 4),
                        **name_rec}
    if cmap == 'note_v2':
        s0, cend = float(c.get('dark_start_c', 2.0)), float(c.get('dark_c_0995', 8.0))
    else:
        s0, cend = 2.0, 8.0
    k = (cend - s0) / (conc(0.995) - s0)
    c1 = c0 if c0 <= s0 else min(s0 + (c0 - s0) * k, C_MAX)
    w = 1.0 - 0.7 * float(np.clip((c1 - 1.5) / 4.5, 0, 1))
    r1 = r * w
    rec = {'map': cmap, 'm_in': m, 'r_in': r}
    if cmap == 'note_v2':
        lo, hi = float(c.get('light_c_lo', 0.4)), float(c.get('light_c_hi', 1.2))
        u = float(np.clip((c1 - lo) / max(hi - lo, 1e-6), 0, 1))
        rl = float(c.get('light_red_lo', 0.3))
        r1 *= rl + (1.0 - rl) * u
        cs = float(c.get('light_conc_scale', 1.0))
        v = float(np.clip(c1 / hi, 0, 1))                       # 0 at c 0 .. 1 at light_c_hi: scale cs -> 1
        c1 *= cs + (1.0 - cs) * v
        rec.update(dark_start_c=s0, dark_c_0995=cend, light_red_factor=round(rl + (1.0 - rl) * u, 4),
                   light_conc_factor=round(cs + (1.0 - cs) * v, 4))
    rec.update(c=round(c1, 3), m=round(1 - math.exp(-c1), 5), redness=round(r1, 4))
    return c1, r1, rec


def strand_pigment(n, colour, seed):
    """Per-strand pigment concentration (note 2.2): c_i = c x exp(sigma N(0, 1)) (sigma 0.2), capped at 9.21; a
    grey_frac share of strands is white (c 0.02, or grey_white_c under note_v2: grey hair is a mix of white and
    pigmented strands; note_v2 also makes the pigmented strands dark and neutral, see colour_map). The node's Random
    Color stays 0. Returns {'c': (n,) float32, 'redness': float, 'record': {...}}."""
    cc = dict(DEFAULTS['colour'], **(colour or {}))
    c, red, rec = colour_map(cc)
    rng = np.random.default_rng([seed, 4242])
    sig = float(cc.get('conc_sigma', 0.2))
    g = float(cc.get('grey_frac', 0.0))
    white = 0.02
    if g > 0 and cc.get('colour_map') in ('note_v2', 'note_v3', 'note_v4'):
        # 22 Nov 2026: the pigmented strands keep the row's melanin and redness (they were forced near black, so a
        # blond or red head with some grey rendered black and white); the grey share only sets the white strands.
        white = float(cc.get('grey_white_c', 0.005))
        rec.update(grey_rule={'pigmented_c': round(c, 3), 'redness': round(red, 4), 'white_c': white})
    ci = np.minimum(c * np.exp(sig * rng.standard_normal(n)), C_MAX)
    if g > 0:
        ci = np.where(rng.random(n) < g, white, ci)
    rec.update(conc_sigma=sig, grey_frac=g, c_p10_50_90=[round(float(x), 3) for x in np.percentile(ci, [10, 50, 90])],
               model=hair_model(cc))
    return {'c': ci.astype(np.float32), 'redness': float(red), 'record': rec}


def hair_model(c):
    """'CHIANG' (research note 2.2: the pigment-based model; DiffLocks and Face Synthetics use it) unless 'HUANG' or
    'auto' (= what photostyle's S0 switch H3 gives the library hair). Rev. 5 (box colour probe, README_plan 12c):
    with colour_map note_v2 and light_model set, light hair (mapped c < light_c_hi, i.e. m < 0.70; not grey) uses
    light_model: no Chiang variant met the blonde criterion (body C* <= 1.2 x V6L), Huang did."""
    m = str(c.get('model', 'CHIANG')).upper()
    lm = c.get('light_model')
    if lm and c.get('colour_map') == 'note_v2' and 'melanin' in c and 'redness' in c \
            and not float(c.get('grey_frac', 0) or 0) > 0:
        c1 = colour_map(c)[0]
        if c1 < float(c.get('light_c_hi', 1.2)):
            m = str(lm).upper()
    if m == 'AUTO':
        return 'HUANG' if 'H3' in os.environ.get('CHARGEN_S0', '').split(',') else 'CHIANG'
    return m


def fibre_rgb(colour):
    """A flat colour for things tinted toward the hair (scalp under the hair): H1's formula (hair/render_p1.py) at
    the mapped median concentration."""
    import math
    cc = dict(groom.DEFAULTS['colour'], **(colour or {}))
    c, _red, _rec = groom.colour_map(cc)
    v = math.exp(-float(c))
    return [0.08 + 0.6 * v, 0.06 + 0.5 * v, 0.05 + 0.35 * v]


# ---- stable_v1 (new code; not moved) -------------------------------------------------------------------------------
def strand_pigment_ids(ids, n_full, colour, seed, group):
    """strand_pigment by strand id (D1): the same rule (c_i = c x exp(sigma N(0, 1)), capped at C_MAX; a grey_frac
    share white), with every strand's normal and uniform draw taken from row id of a full-count draw of n_full rows
    from rng.stream(seed, 'pigment', group). A strand keeps its pigment whichever other strands a head keeps.
    ids: increasing strand ids (< n_full). Returns {'c': (len(ids),) float32, 'redness', 'record'} as strand_pigment."""
    from . import rng as _rng
    ids = np.asarray(ids, np.int64)
    if len(ids) and (ids.min() < 0 or ids.max() >= int(n_full) or (np.diff(ids) <= 0).any()):
        raise ValueError('strand ids must be increasing and inside the full count')
    cc = dict(DEFAULTS['colour'], **(colour or {}))
    c, red, rec = colour_map(cc)
    sig = float(cc.get('conc_sigma', 0.2))
    g = float(cc.get('grey_frac', 0.0))
    white = 0.02
    if g > 0 and cc.get('colour_map') in ('note_v2', 'note_v3', 'note_v4'):
        # 22 Nov 2026 (the coordinator: a render fault): the pigmented strands KEEP the row's melanin and redness;
        # the grey share only sets how many strands are white. Before, any grey share forced them near black
        # (grey_dark_c 4.0, redness at most 0.05), so a blond or red head with 10 % grey rendered black and white.
        # The looks' grey_dark_c and grey_red_max keys are no longer read.
        white = float(cc.get('grey_white_c', 0.005))
        rec.update(grey_rule={'pigmented_c': round(c, 3), 'redness': round(red, 4), 'white_c': white})
    d = _rng.full_draws(seed, 'pigment', group, int(n_full), [('normal', 'normal', 1), ('grey', 'uniform', 1)])
    ci = np.minimum(c * np.exp(sig * d['normal'][ids]), C_MAX)
    if g > 0:
        ci = np.where(d['grey'][ids] < g, white, ci)
    rec.update(conc_sigma=sig, grey_frac=g, c_p10_50_90=[round(float(x), 3) for x in np.percentile(ci, [10, 50, 90])]
               if len(ci) else None, model=hair_model(cc), rule='stable_v1 per-id', n_full=int(n_full))
    return {'c': ci.astype(np.float32), 'redness': float(red), 'record': rec}
