"""The picture's own pose signal (Round A): which face-shape measures a reference photo cannot give.

A reference photo may show an expression (a real photo has no record that says so), and compare_shape's calibration
reads resting faces: teeth read as lip, a smile shortens the under-nose length, an open mouth lengthens the chin. The
service decides from the PICTURE alone (the landmark read it already makes), never from a shot record, so a rendered
reference and a real photo are treated the same way:

  lips_apart   the inner lip points (MediaPipe 13 and 14) are apart by LIP_GAP of the eye-corner spacing or more
  smile        the larger of the two mouth-smile scores is SMILE or more (a one-sided smile counts; lips pressed and
               stretched in anger score here too, so the model is told 'the lips are stretched')
  lids         the mean of the two blink scores is LIDS or more

  any signal            -> eye_height is not measured (a smile already narrows the eyes)
  lips_apart, smile     -> upper_lip_height, lower_lip_height, philtrum_length, chin_height are not measured
  lips_apart, lids      -> brow_height is not measured (open-mouth expressions move the brows; the upper lid is the
                           measure's lower point); lips_apart also drops nose_length (its upper point moves with the brows)
  jaw_width, eye_spacing, eye_width are always measured (3 %, 3 % and 7 % at most under any drawn expression).

Measured 24 Nov. Posed: 588 studio pictures of four people at yaw 10, yaw 20 off-centre and yaw 33, and 39 pictures
under hair and HDRI light: every open-mouth pose (smile_teeth, laugh, surprise, fear, disgust, the jaw dial from
8 mm) from strength 0.3 has a lip gap of 0.08 or more. At rest: 80 reference photos of 40 people of the 22 Nov dev
block (hair, HDRI light, |yaw| up to 45): lip gap 0.024 at most, smile score 0.143 at most (0.084 at the 99th
percentile), blink score 0.22 at most. The lip gap is meaningless beyond |yaw| 45 (7 of 9 resting photos read as open);
compare_shape reads |yaw| <= 25 only.
Not caught: a weak closed-mouth pose (angry, sad, frown, squint, a smile or smirk near 0.3) is not told from a face
at rest by any of the 52 scores, and the pucker / funnel scores do not separate a pucker at all (resting photos score
up to 0.49, puckers at 0.9 from 0.04), so there is no pucker flag. The exporter drops a build whose known pose shifted
a row it used (runner/r3a_expr_shift.py).
The thresholds are provisional until they are fitted on the neutral reference photos of the Round A draw.
"""
LIP_GAP, SMILE, LIDS = 0.05, 0.15, 0.30
INNER_UP, INNER_LO = 13, 14
FLAGS = ('lips_apart', 'smile', 'lids')
MOUTH = ('upper_lip_height', 'lower_lip_height', 'philtrum_length', 'chin_height')
ALWAYS = ('jaw_width', 'eye_spacing', 'eye_width')
SKIPPABLE = ('chin_height', 'philtrum_length', 'nose_length', 'eye_height', 'upper_lip_height', 'lower_lip_height',
             'brow_height')
NONE = {f: False for f in FLAGS}


def values(det, eye_spacing_px):
    """The three raw values of a landmark read (service.Ctx.det): {'lip_gap', 'smile', 'lids'}."""
    bs = dict(zip(det.get('bs_names') or (), [float(x) for x in (det.get('bs') if det.get('bs') is not None else ())]))
    pts = det['pts']
    gap = (float(pts[INNER_LO][1]) - float(pts[INNER_UP][1])) / float(eye_spacing_px) if eye_spacing_px else 0.0
    return {'lip_gap': gap,
            'smile': max(bs.get('mouthSmileLeft', 0.0), bs.get('mouthSmileRight', 0.0)),
            'lids': 0.5 * (bs.get('eyeBlinkLeft', 0.0) + bs.get('eyeBlinkRight', 0.0))}


def flags(v):
    """{flag: bool} of the raw values (FLAGS order)."""
    return {'lips_apart': v['lip_gap'] >= LIP_GAP, 'smile': v['smile'] >= SMILE, 'lids': v['lids'] >= LIDS}


def skipped(fl):
    """The measures a picture with these flags does not give (a tuple in SKIPPABLE's order)."""
    out = set()
    if any(fl[f] for f in FLAGS):
        out.add('eye_height')
    if fl['lips_apart'] or fl['smile']:
        out.update(MOUTH)
    if fl['lips_apart'] or fl['lids']:
        out.add('brow_height')
    if fl['lips_apart']:
        out.add('nose_length')
    return tuple(f for f in SKIPPABLE if f in out)
