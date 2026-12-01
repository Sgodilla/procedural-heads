"""A parting tone that does not follow the hair colour, for grey hair (prep3). Default OFF. Python + numpy.

Imported only when a spec sets scalp_tint['part_tone'] (mh_run.finish, mhc_tools.t_hair_place): with the flag absent the
scalp tint is built by the old statements and this module is never loaded.

Why. The scalp tint multiplies the skin under the hair toward the hair's fibre colour (mh_strands.fibre_rgb: melanin
and redness only; grey_frac plays no part there) by a per-vertex weight w = max(density term, parting term) x the
hairline ramp, and both terms are cut by (1 - 0.8 grey_frac). At grey 0.9 the parting weight falls to 0.28 of its
value, so the skin at a parting keeps most of its own colour and renders orange in the hair's shade (fix1 item D,
fix2 item 3). On mh01 the 5 mm vertex spacing does not resolve a parting: the parting line carries the same weights as
the rest of the covered scalp (prep3 task_a/real_head_parting.json), so this changes the whole covered scalp.

The flag, scalp_tint['part_tone'] (a hair.place argument; specs and traces carry it):
    absent / None / False         off
    'cool'                        rgb (0.40, 0.47, 0.60): mh_scalp.tint_rgb's cool grey-blue; lowers R more than B, so
                                  the parting is less saturated (C*) as well as darker
    {'preset': 'cool'} or {'rgb': [r, g, b]}, optional 'grey_keep': bool (default True)
Anything else raises ValueError (unknown keys, both or neither of preset/rgb, a non-bool grey_keep, rgb outside 0..1).
A neutral multiply ('neutral', rgb 0.5) was dropped after review: it only darkens and keeps the skin's hue and C*/L*.

Grey ramp (review item 1: the flag must never act on dark hair). r = smoothstep(0.3, 0.8, grey_frac): r = 0 at grey
<= 0.3 (resolve() returns None, so the old statements run unchanged), 1 at grey >= 0.8. With r > 0:
    density term   strength x (1 - 0.8 g) x min(1, density / full)   -> fibre colour (as before)
    parting term   part_cut + r (part - part_cut) (grey_keep; part_cut = part x (1 - 0.8 g)) x the part rule
    weight         max(density term, parting term) x ramp            (mh_store.tint_weights' combination)
    colour         fibre + s (rgb - fibre), s = r x parting / (density + parting)
    specular cut   from the OLD weight (review item 3): the flag changes only the base colour
Blender's MULTIPLY mix (clamped factor f = weight x scalp mottle) gives Base Color = A (1 - f + f B): base_colour().

  parse(value)                  -> None (off) or {'rgb', 'grey_keep', 'preset'}; raises ValueError on a bad value
  resolve(value, grey_frac)     -> None (off, or grey below the ramp) or parse()'s dict + 'ramp', 'grey_frac'
  split_weights(tint_weights, args, tp, pt, part0) -> (w, share, w_old, record)
  base_colour, mottle_factor, parting_colour   the formulas, for numbers without a render
"""
import math
import numbers

import numpy as np

PRESETS = {'cool': (0.40, 0.47, 0.60)}
GREY_RAMP = (0.3, 0.8)           # smoothstep: no effect at grey <= 0.3, full effect at grey >= 0.8
KEYS = ('preset', 'rgb', 'grey_keep')
ATTR_SUFFIX = '_part'            # mh_scalp.apply: share in <attr>_part, the old weight (specular cut) in <attr>_spec


def _rgb(x, what):
    if isinstance(x, (str, bytes, dict)) or not hasattr(x, '__len__') or len(x) != 3:
        raise ValueError(f'part_tone {what} {x!r}: three numbers in 0..1 wanted')
    out = []
    for v in x:
        if isinstance(v, bool) or not isinstance(v, numbers.Real) or not (0.0 <= float(v) <= 1.0):
            raise ValueError(f'part_tone {what} {x!r}: three numbers in 0..1 wanted')
        out.append(float(v))
    return out


def parse(value):
    """Validate scalp_tint['part_tone']. None / False -> None (off). A bad value raises ValueError."""
    if value is None or value is False:
        return None
    if isinstance(value, str):
        if value not in PRESETS:
            raise ValueError(f'part_tone {value!r}: not a preset (presets: {sorted(PRESETS)})')
        return {'rgb': [float(x) for x in PRESETS[value]], 'grey_keep': True, 'preset': value}
    if isinstance(value, dict):
        bad = sorted(set(value) - set(KEYS))
        if bad:
            raise ValueError(f'part_tone: unknown keys {bad} (allowed: {list(KEYS)})')
        has_p, has_rgb = 'preset' in value, 'rgb' in value
        if has_p == has_rgb:
            raise ValueError("part_tone: give exactly one of 'preset' and 'rgb'")
        gk = value.get('grey_keep', True)
        if not isinstance(gk, bool):
            raise ValueError(f'part_tone grey_keep {gk!r}: true or false wanted')
        if has_p:
            p = value['preset']
            if not isinstance(p, str) or p not in PRESETS:
                raise ValueError(f'part_tone preset {p!r}: not a preset (presets: {sorted(PRESETS)})')
            return {'rgb': [float(x) for x in PRESETS[p]], 'grey_keep': gk, 'preset': p}
        return {'rgb': _rgb(value['rgb'], 'rgb'), 'grey_keep': gk, 'preset': None}
    raise ValueError(f'part_tone {value!r}: None, a preset name or a dict wanted')


def ramp(grey_frac):
    """smoothstep(GREY_RAMP[0], GREY_RAMP[1], grey_frac) in 0..1. A grey that is not a finite number (NaN, inf, None, a
    string, a bool) raises ValueError: otherwise NaN would pass min/max as a NaN ramp and +inf would give the full ramp."""
    if isinstance(grey_frac, bool) or not isinstance(grey_frac, numbers.Real) or not math.isfinite(float(grey_frac)):
        raise ValueError(f'part_tone: grey_frac {grey_frac!r} is not a finite number')
    lo, hi = GREY_RAMP
    t = min(max((float(grey_frac) - lo) / (hi - lo), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def resolve(value, grey_frac):
    """parse() then the grey ramp: None when off or when the ramp is 0 (grey <= 0.3): the old statements then run."""
    pt = parse(value)
    if pt is None:
        return None
    r = ramp(grey_frac)
    if r <= 0.0:
        return None
    return dict(pt, ramp=r, grey_frac=float(grey_frac))


def part_used(tp, pt, part0):
    """The parting term's part: tp['part'] is the grey-cut value (the old statements ran); with grey_keep it moves to
    the uncut part0 by the ramp."""
    cut = float(tp['part'])
    if not pt['grey_keep']:
        return cut
    return cut + float(pt['ramp']) * (float(part0) - cut)


def split_weights(tint_weights, args, tp, pt, part0):
    """tint_weights = mh_store.tint_weights; args its first seven arguments; tp the old (grey-cut) parameters; part0 the
    part before the grey cut. Returns (w float32, share float32 0..1, w_old float32 = exactly the old weight, record)."""
    w_old, _ro = tint_weights(*args, dict(tp))
    pu = part_used(tp, pt, part0)
    w_d, _rd = tint_weights(*args, dict(tp, part=0.0))
    w_p, rp = tint_weights(*args, dict(tp, strength=0.0, part=pu))
    w = np.maximum(w_d, w_p)
    tot = w_d.astype(np.float64) + w_p.astype(np.float64)
    share = (float(pt['ramp']) * np.where(tot > 0, w_p / np.maximum(tot, 1e-12), 0.0)).astype(np.float32)
    on = w > 0.01
    rec = {'params': tp, 'roots': rp.get('roots'), 'verts_part_raised': int((on & (w_p > w_d + 0.01)).sum()),
           'verts_tinted': int(on.sum()), 'w_max': round(float(w.max()), 3) if w.size else 0.0,
           'part_tone': {'rgb': [round(float(x), 4) for x in pt['rgb']], 'grey_keep': bool(pt['grey_keep']),
                         'preset': pt.get('preset'), 'ramp': round(float(pt['ramp']), 4), 'part_used': round(pu, 4),
                         'share_mean_tinted': round(float(share[on].mean()), 4) if on.any() else None,
                         'w_old_max': round(float(w_old.max()), 3) if w_old.size else 0.0,
                         'spec_cut_from': 'old weight'}}
    return w, share, w_old, rec


def base_colour(A, f, B):
    """Blender's ShaderNodeMix, RGBA, MULTIPLY, clamp_factor True: A (1 - f + f B) per channel, f clamped to 0..1."""
    f = float(np.clip(f, 0.0, 1.0))
    A = np.asarray(A, np.float64)
    B = np.asarray(B, np.float64)
    return A * (1.0 - f + f * B)


def mottle_factor(between=0.5, blotch=0.25, dots=0.0, noise=0.5):
    """mh_run.scalp_mottle's multiplier of the weight: (between + (1 - between) dots) (1 - blotch noise); dots 0 between
    the follicles, 1 on them; noise is the blotch noise texture (about 0.5 on average)."""
    return (float(between) + (1.0 - float(between)) * float(dots)) * (1.0 - float(blotch) * float(noise))


def parting_colour(A, fibre, grey_frac, part=0.65, strength=0.5, between=0.35, blotch=0.3, dots=0.0, noise=0.5,
                   part_tone=None, density_frac=0.0):
    """The Base Color at a parting vertex where the part rule holds (its clip is 1, inside the hairline ramp), without
    a render. density_frac = the density term there as a share of its cap (1.0 measured on mh01's partings). part_tone
    None = the old tint; else resolve()'s dict (its 'ramp'; 1.0 when absent). Returns (rgb, record)."""
    g = float(grey_frac)
    k = 1.0 - 0.8 * g
    m = mottle_factor(between, blotch, dots, noise)
    wd = float(strength) * k * float(density_frac)
    cut = float(part) * k
    if part_tone is None:
        w = max(wd, cut)
        B = np.asarray(fibre, np.float64)
        s = None
    else:
        r = float(part_tone.get('ramp', 1.0))
        wp = cut + r * (float(part) - cut) if part_tone['grey_keep'] else cut
        w = max(wd, wp)
        s = r * (wp / (wd + wp)) if (wd + wp) > 0 else 0.0
        B = np.asarray(fibre, np.float64) + s * (np.asarray(part_tone['rgb'], np.float64) - np.asarray(fibre, np.float64))
    f = w * m
    return base_colour(A, f, B), {'w': round(w, 4), 'mottle': round(m, 4), 'factor': round(min(max(f, 0.0), 1.0), 4),
                                  'share': None if s is None else round(s, 4), 'B': [round(float(x), 4) for x in B]}
