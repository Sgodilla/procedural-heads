"""Dark skin in Cycles: SSS length, sheen and exposure rules for MetaHuman heads. chargen mh_look.

Rules are functions of the face albedo luminance (median linear base colour under the front of the face,
mh_render.face_albedo; it falls from the T1 heads to the T4 heads), continuous across the
tones. Each one is a separate parameter, tested one at a time (mh_look_render.py --plan steps, sheet C_dark_steps).
They are applied AFTER mh_skin.build_skin_material by setting the inputs of its labelled nodes, so mh_skin.py and its
defaults are unchanged; restore() puts the inputs back.

  ld rule      Radius = ld / k(albedo) keeps the diffusion length ld the same on every tone (mh_skin, sss_calib).
               The default ld is Weyrich et al. 2006's population mean, 1.82 / 1.02 / 0.65 mm (149 subjects, mostly
               light). The same paper's least translucent subject measured 1.09 / 0.64 / 0.60 mm and it reports that
               "subjects with skin type V and VI have higher absorption and lower scattering coefficients". Rule: ld
               goes from the mean (albedo luminance >= lum_light) to the least translucent subject (<= lum_dark),
               linear in log luminance. In a thin part (ear, 4 mm) red transmission falls from exp(-4/1.82) = 11 % to
               exp(-4/1.09) = 2.5 %: melanin sits in the epidermis and filters light on the way in and out, which a
               one-layer random walk with a fixed ld leaves out. MEASURED: no effect on the face colour
               (C*/L* 0.358 -> 0.352 on mh13), a large one on the back-lit ear (orange glow -> dull red).
  sheen rule   Epic's fuzz channel becomes a white sheen lobe (weight F x 0.2). White light over an albedo of
               0.02-0.05 is a grey veil. Rule: sheen weight x clip((lum / lum_light) ^ sheen_gamma, sheen_min, 1)
               and the sheen tint mixed towards the hue of the base colour (peach fuzz and the horny layer are
               pigmented too). No measurement of this was found: it is judged by the published dark-skin colour below.
               MEASURED: the largest single cause of the grey among the shader settings that have a physical reason to
               change with tone (face C*/L* at L* 45: 0.358 -> 0.397 on mh13, 0.350 -> 0.385 on mh15).
  exposure     photostyle meters every face to the same median luminance (0.146): the T4 heads are exposed 1.4-2.0 EV
               above the T1 heads (metered EV +0.51..+0.70 against -1.30..-0.90). Rule (LD1's rim rule, now with parameters): target x
               clip((lum / lum_ref) ^ gamma, lo, 1). With gamma 0.5 and lo 0.4 a deep face sits 1.3 stops under the
               lightest one; the Zone System places dark skin in zone IV-V and light skin in zone VI (Adams, The
               Negative; from memory, not re-read), 1-2 stops apart. NOT applied by apply(): the render script uses
               exposure_shift_ev() when asked to.
  view         TESTED, not a cause: on the T4 heads the same render saved through AgX Base Contrast and through Standard
               gives the same face chroma within 0.02 (C*/L* 0.373 against 0.357; AgX is the greyer one only on light skin). Khronos PBR Neutral looks richer (+0.15) only because that transform
               subtracts a 4 % reflection offset by design. spec_mult and rough_mult are diagnostic knobs: specular x 0.7
               gives +0.05 C*/L*, roughness x 1.15 gives +0.01; neither is backed by a measurement, both stay at 1.

PUBLISHED TARGET for "not ashy" (already used by skin3, out/skin3/README.md): dark skin measured by spectrophotometer
has hue about 53-54 degrees (Wang, Xiao, Wuerger, Cheung and Luo 2015, "Measuring human skin colour", CIC 23, African
subjects) and C*/L* 0.47-0.49 at hue 55-62 degrees (Cooksey, Allen and Tsai 2017, J. Res. NIST 122:26, the darkest
subjects, ITA -21 to -2, which is L* 43-49). mh_look_sheets.py scales a render's face colour to L* 45 before it
compares. After the rules the T4 heads reach 0.37-0.39 at hue 42-45: still greyer and redder than the published range.
"""
import math

LD_MEAN_MM = (1.82, 1.02, 0.65)       # Weyrich et al. 2006, population mean (as mh_skin's default)
LD_MIN_MM = (1.09, 0.64, 0.60)        # Weyrich et al. 2006, least translucent subject
DEFAULTS = {
    'lum_light': 0.27,            # albedo luminance at and above which the light-skin values hold
    'lum_dark': 0.035,            # albedo luminance at and below which the dark-end values hold
    'ld_rule': True, 'ld_light_mm': LD_MEAN_MM, 'ld_dark_mm': LD_MIN_MM,
    'sheen_rule': True, 'sheen_gamma': 0.5, 'sheen_min': 0.25, 'sheen_tint_mix': 0.5,
    'spec_mult': 1.0,             # multiplies the specular level (diagnostic; 1 = Epic's map as exported)
    'rough_mult': 1.0,            # multiplies both lobes' roughness (diagnostic)
    'exposure_gamma': 0.5, 'exposure_lum_ref': 0.24, 'exposure_lo': 0.4,
}


def luminance(rgb):
    return 0.2126 * float(rgb[0]) + 0.7152 * float(rgb[1]) + 0.0722 * float(rgb[2])


def darkness(lum, P=DEFAULTS):
    """0 on light skin, 1 at the dark end, linear in log albedo luminance."""
    a, b = math.log(max(float(P['lum_dark']), 1e-5)), math.log(max(float(P['lum_light']), 1e-5))
    return min(max((b - math.log(max(float(lum), 1e-5))) / (b - a), 0.0), 1.0)


def ld_for(lum, params=None):
    P = dict(DEFAULTS, **(params or {}))
    t = darkness(lum, P) if P['ld_rule'] else 0.0
    return tuple(round(a + t * (b - a), 4) for a, b in zip(P['ld_light_mm'], P['ld_dark_mm']))


def sheen_scale(lum, params=None):
    P = dict(DEFAULTS, **(params or {}))
    if not P['sheen_rule']:
        return 1.0
    return min(max((float(lum) / float(P['lum_light'])) ** float(P['sheen_gamma']), float(P['sheen_min'])), 1.0)


def exposure_target(base_target, lum, params=None):
    """Median face luminance the meter aims at: the base target scaled down for dark albedo."""
    P = dict(DEFAULTS, **(params or {}))
    return float(base_target) * min(max((float(lum) / float(P['exposure_lum_ref'])) ** float(P['exposure_gamma']), float(P['exposure_lo'])), 1.0)


def exposure_shift_ev(lum, params=None):
    """EV change against face-priority metering (negative = darker picture)."""
    return math.log2(exposure_target(1.0, lum, params))


def _node(nt, label):
    return nt.nodes.get(label)


def apply(head, albedo_rgb, params=None):
    """Set the dark-skin rules on a head's skin material (built by mh_skin). Returns a record with before / after
    of every input it touched; restore(head, record) puts them back."""
    P = dict(DEFAULTS, **(params or {}))
    nt = head.skin_material.node_tree
    lum = luminance(albedo_rgb)
    rec = {'ok': True, 'albedo_lum': round(lum, 4), 'darkness': round(darkness(lum, P), 3), 'changes': {},
           'params': {k: (list(v) if isinstance(v, tuple) else v) for k, v in P.items()}}

    def put(label, idx, value, vec=False):
        n = _node(nt, label)
        if n is None:
            rec['changes'][label] = 'node not found'
            return
        s = n.inputs[idx]
        old = tuple(s.default_value) if vec else float(s.default_value)
        s.default_value = tuple(value) if vec else float(value)
        rec['changes'][label] = {'input': idx, 'before': old, 'after': tuple(value) if vec else float(value)}
    n = _node(nt, 'radius_mm = ld / k')
    if n is not None and P['ld_rule']:
        old = tuple(n.inputs[0].default_value)
        ld0 = P['ld_light_mm']
        new = ld_for(lum, P)
        # keep experiment multipliers that were already in the node (sss_mult): scale the ratio, not the absolute
        put('radius_mm = ld / k', 0, tuple(o * (b / a) for o, a, b in zip(old, ld0, new)), vec=True)
        rec['ld_mm'] = new
    n = _node(nt, 'sheen weight')
    if n is not None and P['sheen_rule']:
        put('sheen weight', 1, float(n.inputs[1].default_value) * sheen_scale(lum, P))
        b = nt.nodes.get('skin_bsdf')
        if b is not None and float(P['sheen_tint_mix']) > 0:
            mx = max(max(albedo_rgb), 1e-4)
            hue = [float(c) / mx for c in albedo_rgb]
            t = float(P['sheen_tint_mix']) * darkness(lum, P)
            old = tuple(b.inputs['Sheen Tint'].default_value)
            b.inputs['Sheen Tint'].default_value = (*[1.0 + t * (h - 1.0) for h in hue], 1.0)
            rec['changes']['Sheen Tint'] = {'before': old, 'after': tuple(b.inputs['Sheen Tint'].default_value)}
    if abs(float(P['spec_mult']) - 1.0) > 1e-6:
        n = _node(nt, 'S x spec_mult')
        if n is not None:
            put('S x spec_mult', 1, float(n.inputs[1].default_value) * float(P['spec_mult']))
    if abs(float(P['rough_mult']) - 1.0) > 1e-6:
        for label in ('wide lobe roughness', 'sharp lobe roughness'):
            n = _node(nt, label)
            if n is not None:
                put(label, 1, float(n.inputs[1].default_value) * float(P['rough_mult']))
    return rec


def restore(head, rec):
    nt = head.skin_material.node_tree
    for label, ch in (rec.get('changes') or {}).items():
        if not isinstance(ch, dict):
            continue
        if label == 'Sheen Tint':
            b = nt.nodes.get('skin_bsdf')
            if b is not None:
                b.inputs['Sheen Tint'].default_value = ch['before']
            continue
        n = nt.nodes.get(label)
        if n is not None:
            n.inputs[ch['input']].default_value = ch['before']


def face_colour_stats(rgb_lin):
    """L*, C*, hue and C*/L* of the median of an (n, 3) array of linear RGB face pixels (render, display-linear)."""
    import numpy as np
    try:
        from . import mh_body_match as bm
    except ImportError:
        import mh_body_match as bm
    return bm.lab_summary(np.median(np.asarray(rgb_lin, np.float64).reshape(-1, 3), 0))
