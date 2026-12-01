"""Expressions in the target records: a shot's expression rows, the expression draw and the copy of a
record that carries expressions. Its own file, so runner/r3a_target.py (one of the files every draw record names by
sha256, r3a_target.CODE) keeps its bytes: with or without this file a draw's records are the same bytes.

OFF unless a caller asks: nothing here runs in a draw, a render or a build of neutral records. The reference renderer
(r3a_render.py) calls expr_rows on each shot (a neutral shot has none) and with_expression only under --expr-draw;
r3a_expr_block.py makes the adult read's block with it.
"""
import json
import os
import sys

if __package__:                        # imported as runner.r3a_expr (the renderer): the renderer's own r3a_target
    from . import r3a_target as T
else:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import r3a_target as T
TargetError = T.TargetError

EXPR_SET = 'expr.set'                  # the named expression's call, as a build writes it (cg.expr.set); the first
#                                        read block's folders hold api.json's name for it, which is read too
EXPR_CALLS = (EXPR_SET, 'expr.set_preset', 'expr.blink', 'expr.open_jaw', 'expr.set_gaze')   # a shot's expression rows


def expr_rows(shot):
    """[{name, args}] of a shot's expression calls ([] for a neutral shot). A shot with an expression names it in
    'expression' and carries the calls that make it in 'expr': {'calls': [[name, kwargs], ...]} (EXPR_CALLS only, each
    at most once); the reference renderer sends them in one cell before the shot's render, after an expr.reset."""
    if shot.get('expression') == 'neutral':
        if shot.get('expr') is not None:
            raise TargetError(f'shot {shot.get("ref")}: a neutral shot carries expression calls')
        return []
    calls = (shot.get('expr') or {}).get('calls') if isinstance(shot.get('expr'), dict) else None
    if not isinstance(shot.get('expression'), str) or not isinstance(calls, list) or not calls:
        raise TargetError(f'shot {shot.get("ref")}: not neutral and without expression calls')
    names = [c[0] if isinstance(c, (list, tuple)) and len(c) == 2 and isinstance(c[1], dict) else None for c in calls]
    if any(n not in EXPR_CALLS for n in names) or len(set(names)) != len(names) or \
            {EXPR_SET, 'expr.set_preset'} <= set(names):
        raise TargetError(f'shot {shot.get("ref")}: expression calls are {", ".join(EXPR_CALLS)}, each at most once')
    return [{'name': n, 'args': dict(kw)} for n, kw in calls]


# The expression draw. OFF unless a caller asks for it (with_expression): the stored target files and
# every reader that does not ask stay neutral. One expression per person, a name and a strength from the record's own
# seed and id (label-free), on every photo but the main one: ref1 stays neutral (the shape measure reads it and was
# fitted on neutral faces). The names are scene_server/exprlib/table.py's twelve; a smile is the common one, as in
# photos. Strength 1.0 is the rig's end and reads as a caricature in the proof renders, so the draw stops at 0.9 (until
# 24 Nov surprise and fear stopped at 0.7; with_expression is the 22 Nov draw, pose_shot / with_poses Round A's).
CTR_NAME, CTR_STRENGTH = 50, 51                   # r3a_target.unit counters of the draw (none of r3a_target.CTR's)
EXPR_DRAW_VERSION = 'expr_draw_v3'       # v2: the call is written as expr.set; v3: no strength cap
EXPR_SHARES = (('smile', 0.20), ('smile_teeth', 0.20), ('laugh', 0.08), ('surprise', 0.07), ('fear', 0.04),
               ('angry', 0.07), ('sad', 0.07), ('disgust', 0.05), ('frown', 0.07), ('squint', 0.05),
               ('pucker', 0.04), ('smirk', 0.06))
EXPR_STRENGTHS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
EXPR_CAPS = {}       # 24 Nov: the 0.7 cap on surprise and fear is lifted (0.9 looked right on four people; coordinator)


def expr_strength(name, u):
    """The strength of an expression from u in [0, 1): its grid (EXPR_STRENGTHS up to the name's cap), evenly."""
    g = [k for k in EXPR_STRENGTHS if k <= EXPR_CAPS.get(name, 1.0)]
    return g[min(int(u * len(g)), len(g) - 1)]


def expr_draw(seed, pid):
    """(name, intensity) of a person's drawn expression (EXPR_SHARES, EXPR_STRENGTHS)."""
    u, acc, name = T.unit(seed, pid, CTR_NAME), 0.0, EXPR_SHARES[-1][0]
    for n, share in EXPR_SHARES:
        acc += share
        if u < acc:
            name = n
            break
    return name, expr_strength(name, T.unit(seed, pid, CTR_STRENGTH))


def expr_shot(shot, name, intensity, ref=None):
    """A copy of a neutral shot that carries an expression: one cg.expr.set call (what the build writes)."""
    if shot.get('expression') != 'neutral' or name not in dict(EXPR_SHARES) or not 0.0 < float(intensity) <= 1.0:
        raise TargetError(f'shot {shot.get("ref")}: expression {name!r} at {intensity!r} on a shot that is '
                          f'{shot.get("expression")!r}')
    s = json.loads(json.dumps(shot))
    s['expression'] = name
    s['expr'] = {'calls': [[EXPR_SET, {'name': name, 'intensity': float(intensity)}]]}
    s['pilot_name'] = s['pilot_name'].replace('_neutral_', f'_{name}_')
    if ref is not None:
        s['ref'] = ref
    return s


# The dials beside the named expression (eyelids, jaw, eye direction): what a short task may show (r2/words_expr.py
# DIALS at their largest values, the lids at each of their three steps). (label, calls): a read block's pictures.
DIAL_BLOCK = (
    ('eyes_closed', (('expr.blink', {'amount': 1.0}),)),
    ('eyes_half', (('expr.blink', {'amount': 0.5}),)),
    ('lids_low', (('expr.blink', {'amount': 0.25}),)),
    ('jaw_12mm', (('expr.open_jaw', {'mm': 12.0}),)),
    ('jaw_25mm', (('expr.open_jaw', {'mm': 25.0}),)),
    ('gaze_left_20', (('expr.set_gaze', {'yaw_deg': 20.0, 'pitch_deg': 0.0}),)),
    ('gaze_right_20', (('expr.set_gaze', {'yaw_deg': -20.0, 'pitch_deg': 0.0}),)),
    ('gaze_up_20', (('expr.set_gaze', {'yaw_deg': 0.0, 'pitch_deg': 20.0}),)),
    ('gaze_down_20', (('expr.set_gaze', {'yaw_deg': 0.0, 'pitch_deg': -20.0}),)),
)
DIAL_CALLS = ('expr.blink', 'expr.open_jaw', 'expr.set_gaze')


def dial_shot(shot, label, calls, ref=None):
    """A copy of a neutral shot that carries dial calls (no named expression): 'expression' is the label."""
    names = [n for n, _kw in calls]
    if shot.get('expression') != 'neutral' or not names or any(n not in DIAL_CALLS for n in names) or \
            len(set(names)) != len(names) or not isinstance(label, str) or label == 'neutral' or \
            label in dict(EXPR_SHARES):
        raise TargetError(f'shot {shot.get("ref")}: dial calls {names} as {label!r} on a shot that is '
                          f'{shot.get("expression")!r}')
    s = json.loads(json.dumps(shot))
    s['expression'] = label
    s['expr'] = {'calls': [[n, {a: float(v) for a, v in kw.items()}] for n, kw in calls]}
    s['pilot_name'] = s['pilot_name'].replace('_neutral_', f'_{label.replace("_", "")}_')
    if ref is not None:
        s['ref'] = ref
    return s


def pose_shot(shot, calls, label=None, ref=None):
    """A copy of a neutral shot with any pose (Round A): calls [(name, kwargs), ...] of expr.set (a named
    expression at a strength) and/or the dials (expr.blink, expr.open_jaw, expr.set_gaze), each at most once. Any shot:
    the main photo too, under its own camera and light. 'expression' is the named expression, else label (a dial
    picture needs one). The reference renderer sends the calls as they are (expr_rows)."""
    calls = [(n, dict(kw)) for n, kw in calls]
    names = [n for n, _kw in calls]
    named = [kw for n, kw in calls if n == EXPR_SET]
    if shot.get('expression') != 'neutral' or not names or len(set(names)) != len(names) or \
            any(n != EXPR_SET and n not in DIAL_CALLS for n in names):
        raise TargetError(f'shot {shot.get("ref")}: pose calls {names} on a shot that is {shot.get("expression")!r}')
    if named:
        name, k = named[0].get('name'), named[0].get('intensity')
        if set(named[0]) != {'name', 'intensity'} or name not in dict(EXPR_SHARES) or not 0.0 < float(k) <= 1.0:
            raise TargetError(f'shot {shot.get("ref")}: expression {name!r} at {k!r}')
        label = name
    elif not isinstance(label, str) or label == 'neutral' or label in dict(EXPR_SHARES):
        raise TargetError(f'shot {shot.get("ref")}: a dial picture needs a label of its own, got {label!r}')
    s = json.loads(json.dumps(shot))
    s['expression'] = label
    s['expr'] = {'calls': [[n, {a: (v if a == 'name' else float(v)) for a, v in kw.items()}] for n, kw in calls]}
    s['pilot_name'] = s['pilot_name'].replace('_neutral_', f'_{label.replace("_", "")}_')
    if ref is not None:
        s['ref'] = ref
    return s


def with_poses(rec, poses):
    """A copy of a target record with a pose on the named photos (Round A: a reference photo may show an expression,
    the main one too). poses {ref: [(call, kwargs), ...] or (label, [(call, kwargs), ...])}; photos not named stay as
    they are; rec itself is not changed. The draw that fills poses is the build agent's."""
    out = json.loads(json.dumps(rec))
    refs = [sh['ref'] for sh in rec['shots']]
    if not poses or any(r not in refs for r in poses):
        raise TargetError(f'{rec["person_id"]}: poses for {sorted(poses)} but the photos are {refs}')
    shots = []
    for sh in rec['shots']:
        p = poses.get(sh['ref'])
        if p is None:
            shots.append(json.loads(json.dumps(sh)))
            continue
        label, calls = (p[0], p[1]) if len(p) == 2 and isinstance(p[0], str) and p[0] not in EXPR_CALLS else (None, p)
        shots.append(pose_shot(sh, calls, label))
    out['shots'] = shots
    out['expr_draw'] = {'version': EXPR_DRAW_VERSION, 'poses': {sh['ref']: sh['expr']['calls'] for sh in shots if sh.get('expr')}}
    return out


def with_expression(rec, block=None):
    """A copy of a target record with expressions on its photos; rec itself is not changed.
    block None (the draw): the person's drawn expression (expr_draw) on every photo but the main one (shots[0], s1).
    block [(name, intensity), ...] (a read block for the adult question): one picture per entry, all on the main
    photo's camera (the face largest and frontal, where the adult read is made), refs ref1.. in order; the record's
    own shots are replaced. An entry ('neutral', 0) is the main photo again under its new ref name (the read's noise
    floor: the same neutral picture the person passed with). An entry (label, calls) with calls a tuple of dial calls
    (DIAL_BLOCK) is a dial picture."""
    out = json.loads(json.dumps(rec))
    main = rec['shots'][0]
    if main['shot'] != 's1' or main.get('expression') != 'neutral':
        raise TargetError(f'{rec["person_id"]}: the main photo is not a neutral s1')
    if block is None:
        name, k = expr_draw(int(rec['seed']), rec['person_id'])
        out['shots'] = [main] + [expr_shot(sh, name, k) for sh in rec['shots'][1:]]
        out['expr_draw'] = {'version': EXPR_DRAW_VERSION, 'name': name, 'intensity': k}
    else:
        if not block:
            raise TargetError(f'{rec["person_id"]}: an empty expression block')
        out['shots'] = [dict(json.loads(json.dumps(main)), ref=f'ref{i + 1}') if n == 'neutral' else
                        dial_shot(main, n, k, ref=f'ref{i + 1}') if isinstance(k, (tuple, list)) else
                        expr_shot(main, n, k, ref=f'ref{i + 1}') for i, (n, k) in enumerate(block)]
        out['expr_draw'] = {'version': EXPR_DRAW_VERSION,
                            'block': [[n, [[c, dict(kw)] for c, kw in k] if isinstance(k, (tuple, list)) else float(k)]
                                      for n, k in block]}
    return out
