"""cg.expr in the R3a view of the agent library: the text of proto/chargen_r3a/expr.py.

help_r3a.build() writes this file in place of proto/chargen/expr.py's functions (which describe an unbuilt rig): the
five calls the scene server builds (scene_server/exprlib: set, blink, open_jaw, set_gaze, reset), with help
texts in the style of the other namespaces. set_control and turn_head are not in the view (the server refuses them).
The named expression is cg.expr.set here (on the wire 'expr.set'): api.json's name for the same call holds a word the
R-1 scan refuses in any text the model reads, so the view, the records and the system text never carry it.
The names are exprlib/table.py's twelve; the intensity ends at 1.0 (the rig's end); the jaw range is the basis's
measured opening at the rig's end (33 mm, mean of the 29 base heads).
"""
NAMES = ('smile', 'smile_teeth', 'laugh', 'surprise', 'fear', 'angry', 'sad', 'disgust', 'frown', 'squint', 'pucker',
         'smirk')                               # scene_server/exprlib/table.py NAMES (checked by the test)
JAW_MM = 33
COST = 'cost: instant; the face is posed at the next render (about 1 s more per render call)'

def expr_py(header):
    """The text of the view's expr.py (header: help_r3a's generated-by line)."""
    return f'''"""cg.expr: The expression of the face: one named expression at an intensity (set), the eyelids (blink), the jaw (open_jaw), the eye direction (set_gaze), or none (reset). It belongs to the shot, not to the person: the face-shape measures need a neutral face."""
{header}from ._rpc import call as _call, KEEP  # noqa: F401


def set(*, name=KEEP, intensity=KEEP):
    """Put one named expression on the face. It replaces the named expression that was set; blink, open_jaw and set_gaze stay and add to it.

    name: neutral | {' | '.join(NAMES)} (default neutral)
    intensity: 0..1 (default 1.0); 0.3 is slight, 0.5 moderate, 0.9 strong
    {COST}
    """
    return _call('expr.set', name=name, intensity=intensity)


def blink(*, amount=KEEP):
    """Close both eyes by amount (1 = closed), on top of what the named expression does to the lids.

    amount: 0..1 share (default 0.0)
    {COST}
    """
    return _call('expr.blink', amount=amount)


def open_jaw(*, mm=KEEP):
    """Open the jaw by mm at the incisors, on top of the named expression's own opening.

    mm: 0..{JAW_MM} mm (default 0.0)
    {COST}
    """
    return _call('expr.open_jaw', mm=mm)


def set_gaze(*, yaw_deg=KEEP, pitch_deg=KEEP):
    """Turn both eyes: + yaw_deg is to the person's own left, + pitch_deg is up. The head does not turn.

    yaw_deg: -30..30 deg (default 0.0)
    pitch_deg: -20..20 deg (default 0.0)
    {COST}
    """
    return _call('expr.set_gaze', yaw_deg=yaw_deg, pitch_deg=pitch_deg)


def reset():
    """Neutral face: clears set, blink, open_jaw and set_gaze.

    {COST}
    """
    return _call('expr.reset')
'''
