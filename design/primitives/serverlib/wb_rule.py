"""The v3.2 white-balance rule (SPEC S58, V-1; training review 3 verify item 1 = graphics review 3 verify G3-8): ONE
function for the scene server's camera.set_white_balance clamp, coverage_check.legal_kelvin and api_build.py's docs.
Claude-written tooling code.

mh_env (env_draw.blender_wb_temperature) gives Blender the view temperature
    T = 1e6 / (mired(6500) + mired(kelvin) - mired(reference_k)),   rounded to 0.1 K,
and refuses a mired sum <= 0 or a T outside WB_TEMPERATURE_RANGE (1800-100000 K). So the kelvin a scene can show are
those whose mired lies in [mired(ref) - WARM_SPAN, mired(ref) + COOL_SPAN], with the exact spans
    COOL_SPAN = mired(1800) - mired(6500)   = 401.7094... mired
    WARM_SPAN = mired(6500) - mired(100000) = 143.8462... mired.
v3.1 printed them rounded (401.71, 143.85); a kelvin clamped to the rounded warm edge needs T of about 100,038 K, which
mh_env refuses (graphics review 3 verify: 79 of 100 references). The server clamps 0.05 mired inside both edges
(INSET_MIRED), within the API's 1800-50000 K, and prints valid_kelvin, that interval rounded inward to whole kelvin.

    python -I -B serverlib/wb_rule.py      # the constants, the 2200 K example and the thresholds (arithmetic only)
"""
import math

NEUTRAL_K = 6500.0                        # = mh_env env_draw.NEUTRAL_K
WB_TEMPERATURE_RANGE = (1800.0, 100000.0)  # = mh_env env_draw.WB_TEMPERATURE_RANGE (Blender 5.2's hard limits)
API_KELVIN = (1800.0, 50000.0)            # api.json camera.set_white_balance kelvin range
INSET_MIRED = 0.05                        # the clamp stays this far inside both edges


def mired(k):
    return 1e6 / float(k)


COOL_SPAN = mired(WB_TEMPERATURE_RANGE[0]) - mired(NEUTRAL_K)    # 401.70940170940173
WARM_SPAN = mired(NEUTRAL_K) - mired(WB_TEMPERATURE_RANGE[1])    # 143.84615384615384


def edges(reference_k):
    """The exact legal interval (lo, hi) in K for a scene white (None = 6500 K), before the API's range; hi is inf
    when the scene has no warm edge (mired(ref) <= WARM_SPAN, a reference at or above about 6,952 K)."""
    m = mired(reference_k or NEUTRAL_K)
    lo = 1e6 / (m + COOL_SPAN)
    hi = 1e6 / (m - WARM_SPAN) if m > WARM_SPAN else math.inf
    return lo, hi


def legal_kelvin(reference_k):
    """The interval the server clamps to: INSET_MIRED inside both exact edges, within API_KELVIN."""
    m = mired(reference_k or NEUTRAL_K)
    lo = 1e6 / (m + COOL_SPAN - INSET_MIRED)
    d = m - WARM_SPAN + INSET_MIRED              # inside the warm edge = a lower kelvin = a higher mired
    hi = 1e6 / d if d > 0 else math.inf
    return max(lo, API_KELVIN[0]), min(hi, API_KELVIN[1])


def clamp_kelvin(kelvin, reference_k):
    """(kelvin_applied, clamped): the asked kelvin clamped to legal_kelvin(reference_k). None (white balance off)
    stays None."""
    if kelvin is None:
        return None, False
    lo, hi = legal_kelvin(reference_k)
    k = min(max(float(kelvin), lo), hi)
    return k, k != float(kelvin)


def valid_kelvin(reference_k):
    """What env.set_hdri and camera.set_white_balance print: legal_kelvin rounded inward to whole kelvin."""
    lo, hi = legal_kelvin(reference_k)
    return int(math.ceil(lo)), int(math.floor(hi))


def thresholds():
    """References (K) above which the API's 50,000 K is the top of the interval, and above which the scene has no warm
    edge at all: exact edges and with the inset."""
    return {'api_top_binds_above_k': {'exact': 1e6 / (WARM_SPAN + mired(API_KELVIN[1])),
                                      'inset': 1e6 / (WARM_SPAN - INSET_MIRED + mired(API_KELVIN[1]))},
            'no_warm_edge_above_k': {'exact': 1e6 / WARM_SPAN, 'inset': 1e6 / (WARM_SPAN - INSET_MIRED)}}


if __name__ == '__main__':
    print(f'COOL_SPAN {COOL_SPAN!r} mired, WARM_SPAN {WARM_SPAN!r} mired, inset {INSET_MIRED} mired')
    for r in (2200.0, 3000.0, 5303.0, None):
        lo, hi = edges(r)
        print(f'reference {r}: exact {lo:.2f}-{hi:.2f} K; clamp {legal_kelvin(r)[0]:.2f}-{legal_kelvin(r)[1]:.2f} K; '
              f'valid_kelvin {list(valid_kelvin(r))}')
    print({k: {a: round(b, 1) for a, b in v.items()} for k, v in thresholds().items()})
