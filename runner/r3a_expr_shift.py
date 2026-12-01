"""How far a known pose moves the face-shape rows a build reads (Round A, exporter side only).

A reference photo may show an expression. The measure service drops the rows a posed photo cannot give from the
PICTURE alone (scene_server/measure/expr_signal.py); it misses closed-mouth poses that no picture signal separates
from a face at rest (a weak smile, a smirk, pressed lips in anger, a sad mouth, a weak pucker). The coordinator's
rule of 24 Nov: when the signal did not fire and the pose the EXPORTER knows from the shot record shifts a row the
build used by more than LIMIT, the build is dropped and counted. The model never sees this table or the record.

SHIFT[band][pose][x] = the largest |m(pose) / m(same person at rest) - 1| in percent seen on SHIFT_PEOPLE people, for
ROWS (the four rows the model is shown), measured with the measure service's own landmark read on studio pictures:
band 'front' at yaw 10 (compare_shape reads |yaw| <= 25 only), 'turned' at yaw 33. pose: an expression name (x = the
strength) or a dial (expr.open_jaw: mm; expr.blink: amount; gaze_yaw / gaze_up / gaze_down: degrees). Between
measured points the shift is linear from (0, 0); past the last point it stays at the last value.
"""
ROWS = ('chin_height', 'philtrum_length', 'upper_lip_height', 'lower_lip_height')
LIMIT = 0.05
FRONT_MAX_YAW = 25.0
# ---- table (tools: shift_table.py, shift_module.py) ----
SHIFT = {
    'front': {
        'angry': {0.3: (6.3, 5.4, 25.7, 17.2), 0.6: (14.7, 9.7, 43.1, 34.2), 0.9: (22.5, 12.9, 52.7, 40.0)},
        'disgust': {0.3: (4.9, 12.8, 70.9, 8.1), 0.6: (5.6, 24.7, 147.0, 7.5), 0.9: (6.9, 34.2, 195.0, 13.1)},
        'expr.blink': {0.5: (3.5, 3.0, 4.8, 2.9), 1: (7.1, 6.6, 8.8, 7.4)},
        'expr.open_jaw': {8: (11.7, 6.8, 125.6, 19.4), 16: (20.2, 11.0, 261.0, 23.7), 25: (27.1, 13.2, 392.8, 19.2)},
        'fear': {0.3: (10.2, 6.5, 88.1, 9.6), 0.4: (11.2, 8.6, 112.2, 7.3), 0.6: (14.6, 13.3, 147.3, 12.8), 0.7: (16.8, 15.4, 167.0, 14.0), 0.9: (18.8, 15.6, 201.1, 17.5)},
        'frown': {0.3: (0.8, 0.9, 3.2, 1.3), 0.6: (2.6, 3.4, 7.0, 2.8), 0.9: (3.4, 3.7, 7.8, 3.5)},
        'gaze_down': {20: (6.3, 5.0, 6.3, 3.7)},
        'gaze_up': {20: (2.7, 3.9, 2.6, 2.8)},
        'gaze_yaw': {20: (2.7, 3.0, 4.4, 3.3)},
        'laugh': {0.3: (8.9, 16.3, 131.2, 9.8), 0.6: (13.5, 29.7, 254.3, 11.0), 0.9: (14.9, 33.3, 361.7, 18.6)},
        'pucker': {0.3: (4.2, 1.5, 14.7, 10.3), 0.6: (7.3, 3.3, 25.8, 15.5), 0.9: (7.5, 6.7, 23.7, 15.2)},
        'sad': {0.3: (4.8, 2.4, 13.2, 12.3), 0.6: (9.4, 3.4, 23.9, 26.9), 0.9: (17.4, 8.5, 31.0, 35.7)},
        'smile': {0.3: (3.4, 7.5, 5.8, 3.2), 0.6: (6.5, 15.5, 11.2, 6.1), 0.9: (12.5, 20.8, 13.9, 9.4)},
        'smile_teeth': {0.3: (2.7, 14.5, 63.2, 8.8), 0.6: (2.9, 24.4, 112.8, 9.3), 0.9: (2.0, 31.8, 164.7, 15.3)},
        'smirk': {0.3: (3.0, 5.4, 6.3, 4.0), 0.6: (5.7, 8.4, 12.0, 8.9), 0.9: (8.9, 11.7, 11.5, 9.3)},
        'squint': {0.3: (1.5, 1.5, 2.8, 1.8), 0.6: (2.6, 2.2, 4.5, 1.5), 0.9: (2.4, 2.6, 6.6, 1.2)},
        'surprise': {0.3: (9.5, 4.2, 101.2, 15.5), 0.4: (12.8, 2.8, 124.7, 18.9), 0.6: (17.9, 4.4, 166.5, 24.1), 0.7: (21.1, 5.3, 193.2, 25.5), 0.9: (25.1, 5.0, 262.3, 30.0)},
    },
    'turned': {
        'angry': {0.3: (7.6, 9.0, 23.9, 20.7), 0.6: (16.7, 16.3, 42.8, 37.3), 0.9: (25.2, 23.7, 56.6, 47.5)},
        'disgust': {0.3: (5.0, 10.8, 58.3, 11.2), 0.6: (7.1, 19.8, 121.0, 6.9), 0.9: (10.3, 24.0, 159.4, 14.3)},
        'expr.blink': {0.5: (2.0, 4.7, 2.8, 3.5), 1: (2.6, 9.5, 6.3, 6.5)},
        'expr.open_jaw': {8: (12.2, 7.9, 111.2, 12.7), 16: (17.9, 8.3, 224.1, 18.2), 25: (27.0, 8.1, 322.0, 13.4)},
        'fear': {0.3: (11.4, 7.9, 62.0, 6.1), 0.4: (13.4, 11.6, 88.4, 6.6), 0.6: (21.0, 10.9, 125.1, 9.5), 0.7: (23.6, 9.4, 141.1, 8.8), 0.9: (25.6, 12.1, 171.9, 12.0)},
        'frown': {0.3: (2.0, 4.3, 1.9, 1.7), 0.6: (2.6, 5.3, 8.0, 3.5), 0.9: (3.3, 6.1, 8.3, 5.2)},
        'gaze_down': {20: (1.8, 2.6, 2.4, 2.2)},
        'gaze_up': {20: (3.3, 1.0, 1.8, 2.6)},
        'gaze_yaw': {20: (3.5, 5.9, 6.0, 5.0)},
        'laugh': {0.3: (10.1, 22.3, 120.2, 9.2), 0.6: (12.6, 30.6, 212.7, 17.3), 0.9: (16.7, 36.2, 317.4, 22.7)},
        'pucker': {0.3: (4.1, 2.1, 11.5, 6.1), 0.6: (6.2, 4.5, 16.0, 8.5), 0.9: (6.6, 7.1, 19.5, 12.6)},
        'sad': {0.3: (4.3, 2.7, 10.6, 13.9), 0.6: (7.9, 4.7, 22.6, 26.2), 0.9: (12.2, 6.3, 32.3, 36.7)},
        'smile': {0.3: (3.9, 8.4, 10.4, 4.5), 0.6: (8.4, 12.6, 18.3, 10.8), 0.9: (14.9, 23.1, 16.9, 19.4)},
        'smile_teeth': {0.3: (3.4, 16.0, 48.8, 7.0), 0.6: (3.0, 27.0, 99.4, 11.2), 0.9: (1.2, 33.2, 119.1, 19.8)},
        'smirk': {0.3: (3.4, 4.6, 8.0, 3.0), 0.6: (6.3, 10.3, 9.4, 5.7), 0.9: (8.3, 12.7, 15.8, 6.1)},
        'squint': {0.3: (0.9, 3.0, 2.7, 2.1), 0.6: (1.6, 4.0, 3.6, 1.3), 0.9: (3.2, 5.5, 11.5, 2.6)},
        'surprise': {0.3: (10.0, 8.3, 71.0, 12.7), 0.4: (13.4, 10.2, 112.5, 11.4), 0.6: (19.3, 14.3, 150.7, 17.0), 0.7: (20.4, 17.0, 170.5, 18.7), 0.9: (22.5, 18.0, 228.0, 16.7)},
    },
}
SHIFT_PEOPLE = 4
# ---- end of table ----


class ShiftError(ValueError):
    pass


def _at(points, x):
    xs = sorted(points)
    x0, v0 = 0.0, (0.0,) * len(ROWS)
    for x1 in xs:
        if x <= x1:
            t = (x - x0) / (x1 - x0)
            return tuple(a + t * (b - a) for a, b in zip(v0, points[x1]))
        x0, v0 = x1, points[x1]
    return v0


def pose_shift(calls, yaw_deg=0.0):
    """{row: fraction} the shift of each ROWS row under a shot's pose calls [[name, kwargs], ...] (a record shot's
    expr.calls; [] or None: a photo at rest, all 0). Several calls add up (the cautious reading)."""
    table = SHIFT['front' if abs(float(yaw_deg)) <= FRONT_MAX_YAW else 'turned']
    tot = [0.0] * len(ROWS)
    for name, kw in calls or ():
        if name in ('expr.set', 'expr.set_preset'):
            parts = [] if kw.get('name') == 'neutral' else [(kw.get('name'), float(kw.get('intensity', 1.0)))]
        elif name == 'expr.open_jaw':
            parts = [(name, float(kw.get('mm', 0.0)))]
        elif name == 'expr.blink':
            parts = [(name, float(kw.get('amount', 0.0)))]
        elif name == 'expr.set_gaze':
            p = float(kw.get('pitch_deg', 0.0))
            parts = [('gaze_yaw', abs(float(kw.get('yaw_deg', 0.0)))), ('gaze_up' if p > 0 else 'gaze_down', abs(p))]
        else:
            raise ShiftError(f'{name!r} is not a pose call')
        for key, x in parts:
            if key not in table:
                raise ShiftError(f'no measured shift for {key!r}')
            if x > 0:
                tot = [a + b / 100.0 for a, b in zip(tot, _at(table[key], x))]
    return dict(zip(ROWS, tot))


def dirty_rows(calls, used, yaw_deg=0.0, limit=LIMIT):
    """The rows of `used` (the compare_shape rows a build edited from, read on this reference) that the reference's
    known pose shifts by more than limit: () keeps the build, anything else drops it. Rows the service did not print
    are never in `used`, so a photo whose signal fired costs nothing here."""
    bad = [r for r in used if r not in ROWS]
    if bad:
        raise ShiftError(f'{bad} are not rows the model is shown')
    s = pose_shift(calls, yaw_deg)
    return tuple(r for r in ROWS if r in used and s[r] > limit)
