"""Expressions: the word tables of the expression tasks. Pure data and two helpers, written by hand; no
family draws from them unless expressions are switched on (expr_switch.ON).

  NAMES          the twelve expressions of scene_server/exprlib/table.py, in its order (cg.expr.set names)
  STRENGTH       strength words -> the intensity the word stands for (the draw's grid is 0.3 .. 0.9 in steps of 0.1)
  SET            name -> request texts; {s} takes a STRENGTH word ("Make them smile {s}." with "slightly" =
                 cg.expr.set(name="smile", intensity=0.3))
  DIALS          the three dials beside the named expression: (text, call, arguments)
  RELATIVE       "more" / "less" on the expression that is set: the build reads it with cg.doc.get and sets the same
                 name STEP higher or lower (kept inside 0.1 .. 1.0)
  NEUTRAL        back to a neutral face: cg.expr.reset()
  FAULT_NOTES    what the look-and-fix loop says when the build's expression is not the photo's (a planted fault)
  IMPOSSIBLE     expression requests outside the tools: (what is asked, the thing the note names)
  SERVED         requests of words_r3b's cannot-do tables that cg.expr serves: with expressions on they leave those
                 tables (families_r3a.impossible); THING: requests that stay, with the thing the note names now

"Their left" is the person's own left (cg.expr.set_gaze: + yaw). The texts name nobody by a label: "them", "the person".
"""

NAMES = ('smile', 'smile_teeth', 'laugh', 'surprise', 'fear', 'angry', 'sad', 'disgust', 'frown', 'squint', 'pucker',
         'smirk')

STRENGTH = (('slightly', 0.3), ('a little', 0.4), ('moderately', 0.5), ('clearly', 0.7), ('strongly', 0.9))
#           (inside the photo draw's strengths, 0.3 .. 0.9: a short task shows nothing the adult read did not see)

SET = {
    'smile': ['Make them smile {s}, mouth closed.', 'Give the person a closed-mouth smile, {s}.',
              'They should smile {s} with the lips together.'],
    'smile_teeth': ['Make them smile {s} with the teeth showing.', 'Give the person a toothy smile, {s}.',
                    'They should grin {s}, teeth visible.'],
    'laugh': ['Make them laugh {s}.', 'Show the person laughing {s}, mouth open.',
              'They should be laughing {s}.'],
    'surprise': ['Make them look {s} surprised.', 'Show the person {s} surprised: brows up, mouth open.',
                 'They should look {s} startled.'],
    'fear': ['Make them look {s} afraid.', 'Show the person {s} frightened.', 'They should look {s} scared.'],
    'angry': ['Make them look {s} angry.', 'Show the person {s} angry: brows down, mouth tight.',
              'They should look {s} cross.'],
    'sad': ['Make them look {s} sad.', 'Show the person {s} sad: mouth corners down.',
            'They should look {s} unhappy.'],
    'disgust': ['Make them look {s} disgusted.', 'Show the person {s} disgusted: nose wrinkled, upper lip raised.',
                'They should look {s} repelled.'],
    'frown': ['Make them frown {s}.', 'Show the person frowning {s}: brows drawn together.',
              'They should knit the brows {s}.'],
    'squint': ['Make them squint {s}.', 'Show the person squinting {s}, as in bright light.',
               'They should narrow the eyes {s}.'],
    'pucker': ['Make them purse the lips {s}.', 'Show the person with the lips puckered {s}.',
               'They should push the lips together and forward {s}.'],
    'smirk': ['Make them smirk {s}.', 'Give the person a one-sided smile, {s}.',
              'They should smile {s} with one corner of the mouth only.'],
}

DIALS = (
    ('Close their eyes.', 'expr.blink', {'amount': 1.0}),
    ('Close the eyes halfway.', 'expr.blink', {'amount': 0.5}),
    ('Lower the eyelids a little.', 'expr.blink', {'amount': 0.25}),
    ('Open the eyes again.', 'expr.blink', {'amount': 0.0}),
    ('Open the mouth by {v} mm.', 'expr.open_jaw', {'mm': '{v}'}),
    ('Drop the jaw {v} mm.', 'expr.open_jaw', {'mm': '{v}'}),
    ('Close the mouth.', 'expr.open_jaw', {'mm': 0.0}),
    ('Make them look {v} degrees to their left.', 'expr.set_gaze', {'yaw_deg': '{v}', 'pitch_deg': 0.0}),
    ('Make them look {v} degrees to their right.', 'expr.set_gaze', {'yaw_deg': '-{v}', 'pitch_deg': 0.0}),
    ('Make them look up by {v} degrees.', 'expr.set_gaze', {'yaw_deg': 0.0, 'pitch_deg': '{v}'}),
    ('Make them look down by {v} degrees.', 'expr.set_gaze', {'yaw_deg': 0.0, 'pitch_deg': '-{v}'}),
    ('Make them look straight ahead.', 'expr.set_gaze', {'yaw_deg': 0.0, 'pitch_deg': 0.0}),
)
DIAL_VALUES = {'expr.open_jaw': (4.0, 8.0, 12.0, 16.0, 20.0, 25.0), 'expr.set_gaze': (5.0, 10.0, 15.0, 20.0)}

STEP = 0.2
RELATIVE = (('Make the expression stronger.', +1), ('A bit more of that expression.', +1),
            ('Make the expression weaker.', -1), ('Tone the expression down a little.', -1))

NEUTRAL = ('Give them a neutral face.', 'Take the expression off.', 'Back to a relaxed, neutral face.')

FAULT_NOTES = ('The expression is not the photo\'s.', 'The face in the build does not show the photo\'s expression.',
               'The photo shows another expression than the build.')

SERVED = frozenset((
    'a smile', 'a big grin', 'an angry look', 'a frown', 'a surprised expression', 'closed eyes', 'an open mouth',
    'raised eyebrows as in surprise', 'a gaze to the left', 'white teeth showing', 'a wide grin', 'a pout',
    'a sleepy look'))
THING = {'a wink': 'a one-eyed wink', 'a tongue sticking out': 'the tongue'}

IMPOSSIBLE = (('Make them wink with one eye.', 'a one-eyed wink'), ('Make them stick the tongue out.', 'the tongue'),
              ('Turn the head to the side.', 'turning the head'), ('Make them cry.', 'tears'),
              ('Make them raise one eyebrow.', 'a single raised eyebrow'), ('Make them puff the cheeks.', 'puffed cheeks'))


def set_text(name, k, word, intensity):
    """(request text, call, arguments) of SET[name][k] with a STRENGTH word."""
    return SET[name][k].format(s=word), 'expr.set', {'name': name, 'intensity': float(intensity)}


def relative(intensity, sign):
    """The intensity a RELATIVE request asks for, from the one that is set."""
    return round(min(1.0, max(0.1, float(intensity) + sign * STEP)), 2)
