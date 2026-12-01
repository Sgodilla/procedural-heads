"""Reference implementation of the tier-1 reward, SPEC v3 D8 (training review 1 problem 2, training review 2 T8; the
user's decision 11 Nov: realism is "log only in tier 1"). Runs in the episode runner, outside the agent container and the scene server, on the
REBUILD from the exported character file. Pure Python.

    R = clip(sum_k w_k S_k - P_makeup - P_tokens, -1, 1)     for a VALID episode
    R = R_FAIL = -1.2                                         for every failure, below the worst valid score

Valid (one definition, checked in this order): submit was called; the rebuild ran; the rebuilt document equals the
live document; no guard refused at submit; the episode stayed under the caps (32K tokens, the turn cap, the wall
clock). Anything else, including no submit, is a failure: stalling never pays.

S_shape  = clip((e_start - e_final) / S_FIXED_MM, -1, 1), e = face p95 vertex error (mm) of the rebuild against the
           target rest mesh; S_FIXED_MM is ONE number for the training set: the median oracle gain, 0.90 mm with
           compare_shape's pair form and 1.10 mm with the absolute form (T8; S_FIXED_MM below).
           Targets whose oracle gain is below DELTA_MM leave the shape term out and the other weights are
           renormalised: 41 % of targets with the pair form, 32.5 % with the absolute form, so
           the shape term is absent on a third or more of the data; w_shape stays <= 0.2 (its noise at w 0.2 is
           0.40 x R1's within-person spread with the pair form). No per-target ratio: v1's (e_start - e_oracle) denominator flipped sign on
           24-58 % of targets.
S_look   = clip(1 - mean_region dE2000 / 10, -1, 1), target and candidate under one evaluation light.
S_hair   = strand statistics against the target groom (privileged), in [-1, 1].
P_makeup = 0.1 per makeup product the target does not wear (cap 0.3): synthetic targets know their makeup, so paint
           cannot buy S_look over a wrong skin (training review: the worked episode bought lip dE 6.8 -> 1.9).
P_tokens = 0.1 x max(0, tokens - 16K) / 16K; the 32K cap is a failure. Renders have no penalty: the budget is a hard
           cap the server enforces, and P0 views count 0.25 each.
Logged, never in R (tier 1): realism (2AFC log-odds; "log only in tier 1"; FFHQ and LFW
"never pick training data", the user's words).
"""
R_FAIL = -1.2
W = {'shape': 0.2, 'look': 0.48, 'hair': 0.32}           # w_shape 0.2 (review: 0.15-0.2); look:hair kept at 3:2
DELTA_MM = 0.5
S_FIXED_MM = {'pair': 0.90, 'abs': 1.10}                  # median oracle gain by compare_shape form
assert W['shape'] <= 0.2
TOKENS_FREE, TOKENS_CAP = 16_000, 32_000
MAKEUP_EACH, MAKEUP_CAP = 0.1, 0.3


def clip(x, lo=-1.0, hi=1.0):
    return max(lo, min(hi, x))


def validity(ep):
    """ep: dict with submitted, rebuild_ok, rebuild_equals_live, guard_refused_at_submit, tokens, turns, turn_cap,
    wall_s, wall_cap_s. Returns (valid, reason)."""
    checks = [('no submit', ep.get('submitted')), ('rebuild failed', ep.get('rebuild_ok')),
              ('rebuild differs from the live document', ep.get('rebuild_equals_live')),
              ('guard refused at submit', not ep.get('guard_refused_at_submit')),
              ('token cap', ep.get('tokens', 0) <= TOKENS_CAP),
              ('turn cap', ep.get('turns', 0) <= ep.get('turn_cap', 10 ** 9)),
              ('wall clock', ep.get('wall_s', 0) <= ep.get('wall_cap_s', 10 ** 9))]
    for reason, ok in checks:
        if not ok:
            return False, reason
    return True, ''


def reward(ep, s_fixed_mm):
    """ep also holds: e_start, e_final, oracle_gain_mm (privileged, mm), s_look, s_hair, makeup_extra (count)."""
    ok, why = validity(ep)
    if not ok:
        return {'R': R_FAIL, 'valid': False, 'why': why}
    w = dict(W)
    terms = {'look': clip(ep['s_look']), 'hair': clip(ep['s_hair'])}
    if ep['oracle_gain_mm'] >= DELTA_MM:
        terms['shape'] = clip((ep['e_start'] - ep['e_final']) / s_fixed_mm)
    else:
        w.pop('shape')
    tot = sum(w.values())
    raw = sum(w[k] / tot * terms[k] for k in terms)
    p_makeup = min(MAKEUP_CAP, MAKEUP_EACH * ep.get('makeup_extra', 0))
    p_tok = 0.1 * max(0, ep.get('tokens', 0) - TOKENS_FREE) / TOKENS_FREE
    return {'R': clip(raw - p_makeup - p_tok), 'valid': True, 'terms': terms, 'weights': {k: w[k] / tot for k in w},
            'p_makeup': p_makeup, 'p_tokens': p_tok}


if __name__ == '__main__':
    base = dict(submitted=True, rebuild_ok=True, rebuild_equals_live=True, guard_refused_at_submit=False, tokens=12000,
                turns=7, e_start=6.6, e_final=5.6, oracle_gain_mm=1.0, s_look=0.6, s_hair=0.5, makeup_extra=0)
    print(reward(base, 1.0))
    print(reward(dict(base, submitted=False), 1.0))
    worst = reward(dict(base, e_final=20.0, s_look=-5, s_hair=-5, makeup_extra=9, tokens=32000), 1.0)
    assert worst['R'] > R_FAIL, worst
    print('worst valid', worst['R'], '> failure', R_FAIL)
