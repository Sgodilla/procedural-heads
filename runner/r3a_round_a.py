"""Round A: which reference photos of a person show an expression.

Until Round A the main photo was always neutral and the other photos carried the person's one drawn expression only
under --expr-draw. A real photo often shows a smile, so a share of the MAIN photos is posed too (the shape measure
then refuses its mouth rows from the picture's own read, and the build makes no measured mouth edit: a real reason).
A pose is drawn only where it can be seen in that photo: VIS is the expression agent's measured table of 24 Nov (how
much of the face's picture a pose changes, the smallest of four people, by view and by the face's share of the frame;
SEEN_FROM is its own limit). The draw is from the person's own seed and id (label-free). The poses go into a copy of
the record through r3a_expr.with_poses. A turned gaze is not drawn on reference photos in Round A (it stays a short
task kind). Its own file: runner/r3a_target.py and runner/r3a_expr.py keep their bytes.
"""
import os
import sys

if __package__:
    from . import r3a_target as T
    from . import r3a_expr as X
else:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import r3a_target as T
    import r3a_expr as X

POSE_DRAW_VERSION = 'round_a_pose_draw_v3'     # v2: only what the photo can show; the jaw and eyelid dials;
#                                                v3: the main photo's own weights
CTR = {'main_on': 130, 'main_name': 131, 'main_k': 132, 'second_on': 133, 'second_name': 134, 'second_k': 135}
MAIN_SHARE, SECOND_SHARE = 0.20, 0.35
STRENGTHS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
JAW_MM = (8.0, 12.0, 16.0, 20.0)
BLINK = (0.5, 1.0)
BLINK_CLOSED_FROM = 0.45                   # closed eyes are seen down to this face share (near front)
SEEN_FROM = 15.0
VIS_AT = {'name': (0.3, 0.6, 0.9), 'jaw': (8.0, 16.0, 25.0)}      # where each row of VIS was measured
# view family by |yaw|: (family, up to this |yaw|)
FAMILY = (('front', 25.0), ('threequarter', 50.0), ('profile', 90.0))
# {family: ((face share of the frame, {pose: values at VIS_AT}), ...)} from /expr/out/vis_frame.json (min over people)
VIS = {
    'front': (
        (0.20, {'smile': (7.3, 11.7, 15.1), 'smile_teeth': (8.6, 16.4, 22.1), 'laugh': (11.9, 21.6, 27.3),
         'surprise': (12.9, 20.0, 23.4), 'fear': (9.9, 15.1, 20.3), 'angry': (6.8, 11.5, 14.8), 'sad': (4.5, 8.1,
         11.0), 'disgust': (8.3, 15.0, 20.2), 'frown': (3.7, 6.4, 8.6), 'squint': (3.7, 6.3, 8.6), 'pucker': (2.9,
         4.8, 6.0), 'smirk': (7.3, 11.7, 14.6), 'jaw': (15.3, 21.1, 20.2), 'blink': (6.5,)}),
        (0.30, {'smile': (11.4, 17.9, 23.1), 'smile_teeth': (12.9, 24.1, 32.6), 'laugh': (17.6, 30.2, 41.1),
         'surprise': (16.5, 23.3, 26.6), 'fear': (14.2, 20.5, 26.4), 'angry': (8.8, 15.8, 21.0), 'sad': (6.1, 11.3,
         16.2), 'disgust': (10.6, 20.5, 28.0), 'frown': (5.8, 10.2, 14.0), 'squint': (6.6, 10.5, 13.1), 'pucker':
         (4.3, 7.2, 9.3), 'smirk': (11.1, 15.7, 20.1), 'jaw': (21.6, 25.5, 24.5), 'blink': (9.7,)}),
        (0.45, {'smile': (16.5, 23.2, 29.2), 'smile_teeth': (15.5, 29.0, 36.4), 'laugh': (24.6, 42.5, 52.5),
         'surprise': (21.3, 29.8, 37.4), 'fear': (20.5, 25.7, 35.1), 'angry': (12.2, 22.3, 29.3), 'sad': (8.6, 15.9,
         24.0), 'disgust': (12.4, 24.7, 32.7), 'frown': (8.1, 15.2, 21.7), 'squint': (9.7, 15.2, 18.3), 'pucker':
         (6.1, 9.5, 11.5), 'smirk': (15.4, 20.4, 25.1), 'jaw': (28.1, 36.1, 38.2), 'blink': (14.4,)}),
        (0.60, {'smile': (18.0, 24.5, 29.3), 'smile_teeth': (18.7, 39.4, 55.4), 'laugh': (24.6, 42.9, 59.1),
         'surprise': (27.1, 40.6, 50.9), 'fear': (23.9, 33.4, 40.8), 'angry': (15.7, 25.6, 32.8), 'sad': (10.7, 19.6,
         27.1), 'disgust': (15.7, 32.4, 46.1), 'frown': (10.7, 19.4, 28.0), 'squint': (11.8, 18.4, 22.4), 'pucker':
         (7.5, 11.2, 13.1), 'smirk': (18.2, 22.0, 26.4), 'jaw': (32.1, 46.7, 50.1), 'blink': (18.7,)}),
    ),
    'threequarter': (
        (0.18, {'smile': (6.0, 9.4, 11.2), 'smile_teeth': (6.9, 12.1, 16.3), 'laugh': (9.3, 16.9, 22.1), 'surprise':
         (8.6, 14.5, 18.3), 'fear': (7.0, 11.6, 16.0), 'angry': (5.2, 8.9, 11.4), 'sad': (3.6, 6.5, 8.9), 'disgust':
         (6.0, 10.8, 14.5), 'frown': (3.0, 5.0, 6.5), 'squint': (3.1, 4.8, 6.2), 'pucker': (2.3, 3.7, 4.7), 'smirk':
         (5.5, 8.1, 9.9), 'jaw': (11.5, 17.0, 16.6), 'blink': (3.6,)}),
        (0.36, {'smile': (12.2, 17.6, 19.8), 'smile_teeth': (14.6, 26.2, 35.0), 'laugh': (17.9, 33.9, 41.1),
         'surprise': (16.6, 27.3, 33.6), 'fear': (14.4, 22.2, 27.2), 'angry': (9.5, 16.0, 20.1), 'sad': (6.8, 12.4,
         17.2), 'disgust': (11.4, 21.8, 28.3), 'frown': (6.6, 11.4, 15.3), 'squint': (5.9, 8.9, 11.3), 'pucker':
         (4.1, 6.2, 7.4), 'smirk': (12.8, 16.3, 17.6), 'jaw': (23.0, 31.4, 28.1), 'blink': (7.6,)}),
    ),
    'profile': (
        (0.22, {'smile': (6.3, 9.3, 10.9), 'smile_teeth': (6.5, 10.4, 14.4), 'laugh': (10.4, 17.2, 23.0),
         'surprise': (10.7, 15.6, 19.0), 'fear': (7.8, 11.4, 16.0), 'angry': (6.0, 9.8, 12.6), 'sad': (3.9, 6.9,
         8.9), 'disgust': (7.1, 11.9, 14.9), 'frown': (3.7, 6.4, 8.8), 'squint': (3.2, 5.5, 7.5), 'pucker': (3.0,
         4.8, 6.3), 'smirk': (6.0, 8.8, 10.4), 'jaw': (13.1, 21.0, 25.5), 'blink': (3.1,)}),
        (0.45, {'smile': (12.1, 16.4, 18.9), 'smile_teeth': (12.2, 19.9, 27.3), 'laugh': (21.5, 33.9, 42.9),
         'surprise': (18.8, 32.6, 39.1), 'fear': (16.0, 22.8, 27.3), 'angry': (10.5, 17.6, 21.3), 'sad': (6.8, 12.4,
         16.2), 'disgust': (12.6, 21.9, 28.2), 'frown': (8.0, 13.7, 18.0), 'squint': (6.6, 11.2, 14.6), 'pucker':
         (5.4, 8.8, 11.6), 'smirk': (12.6, 16.7, 19.7), 'jaw': (24.4, 35.5, 36.4), 'blink': (8.4,)}),
    ),
}
# The main photo (coordinator): these names, a smirk only from 0.6, the jaw dial from 8 mm; angry, sad, frown,
# squint and pucker only on the other photos (on a near-front main photo the picture's read stays silent while the
# pose shifts the measured rows). A face under MAIN_SMALL of the frame: only the open-mouth ones, from 0.6 / 12 mm.
MAIN_NAMES = ('smile', 'smile_teeth', 'laugh', 'surprise', 'fear', 'disgust', 'smirk')
MAIN_LEAST = {'smirk': 0.6}
MAIN_SMALL = (0.22, ('smile_teeth', 'laugh', 'surprise'), 0.6, 12.0)
WEIGHT = dict(X.EXPR_SHARES, jaw=0.06, blink=0.04)                  # a smile is the common one, as in photos
# the main photo's own weights (coordinator): at least half of the expressive main photos smile, as real
# photos do; the rest is spread over the other ruled poses
MAIN_WEIGHT = {'smile': 0.32, 'smile_teeth': 0.32, 'laugh': 0.09, 'surprise': 0.06, 'fear': 0.04, 'disgust': 0.04,
               'smirk': 0.06, 'jaw': 0.07}


def _lin(x, xs, ys):
    """ys at x, linear between the points xs (held at the ends)."""
    if x <= xs[0]:
        return ys[0]
    for i in range(1, len(xs)):
        if x <= xs[i]:
            return ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / (xs[i] - xs[i - 1])
    return ys[-1]


def seen(pose, value, face_frac, yaw_deg):
    """How much of the face's picture the pose changes in a photo of this face share and turn (VIS, linear between
    its rows; the largest row's value above it); 0.0 under the smallest measured share. pose: a name, 'jaw' (value in
    mm) or 'blink' (measured half closed; a closed eye shows at least as much)."""
    rows = VIS[next(f for f, top in FAMILY if abs(float(yaw_deg)) <= top)]
    shares = [s for s, _v in rows]
    if float(face_frac) < shares[0]:
        return 0.0
    def at(v):
        return v[0] if pose == 'blink' else _lin(float(value), VIS_AT['jaw' if pose == 'jaw' else 'name'], v)
    return _lin(float(face_frac), shares, [at(v[pose]) for _s, v in rows])


def options(face_frac, yaw_deg, main):
    """[(pose, [the values it may take])] a photo may show: what is seen in it (SEEN_FROM), and on the main photo only
    the poses the ruling names."""
    f, small = float(face_frac), False
    names = [n for n, _s in X.EXPR_SHARES]
    if main:
        small = f < MAIN_SMALL[0]
        names = [n for n in MAIN_NAMES if not small or n in MAIN_SMALL[1]]
    out = []
    for n in names:
        least = max(MAIN_LEAST.get(n, 0.0) if main else 0.0, MAIN_SMALL[2] if small else 0.0)
        ks = [k for k in STRENGTHS if k >= least and seen(n, k, f, yaw_deg) >= SEEN_FROM]
        if ks:
            out.append((n, ks))
    mm = [m for m in JAW_MM if (not small or m >= MAIN_SMALL[3]) and seen('jaw', m, f, yaw_deg) >= SEEN_FROM]
    if mm:
        out.append(('jaw', mm))
    if not main and abs(float(yaw_deg)) <= FAMILY[0][1]:     # the eyelids: half closed where VIS sees it, closed from
        half = seen('blink', 0.5, f, yaw_deg) >= SEEN_FROM
        lids = [b for b in BLINK if (half if b < 1.0 else f >= BLINK_CLOSED_FROM)]
        if lids:                                             # BLINK_CLOSED_FROM (the expression agent's report)
            out.append(('blink', lids))
    return out


def _pick(u, opts, weight=WEIGHT):
    """One of [(pose, values)] by its weight."""
    tot, acc = sum(weight[n] for n, _v in opts), 0.0
    for n, v in opts:
        acc += weight[n] / tot
        if u < acc:
            return n, v
    return opts[-1]


def _pose(name, value):
    """with_poses' form of one drawn pose: the calls of a named expression, (label, calls) of a dial."""
    if name == 'jaw':
        return (f'jaw_{int(value)}mm', [('expr.open_jaw', {'mm': float(value)})])
    if name == 'blink':
        return ('eyes_closed' if value >= 1.0 else 'eyes_half', [('expr.blink', {'amount': float(value)})])
    return [(X.EXPR_SET, {'name': name, 'intensity': float(value)})]


def pose_draw(rec):
    """{ref: with_poses' pose} of a Round A person's posed photos ({}: all at rest). The main photo by MAIN_SHARE, the
    second photo by SECOND_SHARE, each among what that photo can show (none: it stays at rest); further photos stay
    at rest (the close one is the measures' photo)."""
    seed, pid = int(rec['seed']), rec['person_id']
    if not T.round_a(pid):
        return {}
    u = lambda k: T.unit(seed, pid, CTR[k])                 # noqa: E731
    out = {}
    for i, key, share in ((0, 'main', MAIN_SHARE), (1, 'second', SECOND_SHARE)):
        if i >= len(rec['shots']) or u(key + '_on') >= share:
            continue
        s = rec['shots'][i]['slots']
        opts = options(s['camera.set_framing']['face_frac'], s['camera.set_view']['yaw_deg'], main=i == 0)
        if not opts:
            continue
        name, values = _pick(u(key + '_name'), opts, MAIN_WEIGHT if i == 0 else WEIGHT)
        out[rec['shots'][i]['ref']] = _pose(name, values[min(int(u(key + '_k') * len(values)), len(values) - 1)])
    return out


def calls_of(pose):
    """[(call, kwargs)] of a pose_draw entry."""
    return list(pose[1]) if len(pose) == 2 and isinstance(pose[0], str) and pose[0] not in X.EXPR_CALLS else list(pose)


def with_round_a_poses(rec):
    """The record with its drawn poses (a copy), or rec itself when every photo is at rest."""
    poses = pose_draw(rec)
    if not poses:
        return rec
    out = X.with_poses(rec, poses)
    out['expr_draw']['pose_draw'] = POSE_DRAW_VERSION
    return out
