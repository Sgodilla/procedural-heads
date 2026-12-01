"""R3b: the word tables of the R3b small tasks. Pure data and a few string helpers; families_r3a.py draws
from them. Added after the first model's live tests (it knew one phrasing per task, invented calls for requests
outside the tools, and never looked a name up).

  FACE_PLAIN     plain words for the 23 served face features, with the direction in the words ("Make the nose
                 1.5 mm shorter" = face.adjust_nose_length(delta_mm=-1.5)): {feature: [(text for +, text for -)]}.
                 Every served feature is "a distance: + = more of it" (api.json's docs), so the sign follows the word.
  HAIR_COLOURS   colour words -> hair.set_colour arguments (the centre of prim/hair.py COLOURS' ranges)
  IRIS_COLOURS   colour words -> the three iris calls (mh_look/mh_eyes.py IRIS_PRESETS)
  PLACES         plain place words -> the find(kind='hdri') query that lists such HDRIs
  IMPOSSIBLE     requests outside the tools: (what is asked, the thing the note names)
"""

FACE_PLAIN = {
    'face_width_cheekbones': [('Make the face {v} mm wider at the cheekbones.', 'Make the face {v} mm narrower at the cheekbones.'),
                              ('Widen the cheekbones by {v} mm.', 'Narrow the cheekbones by {v} mm.')],
    'forehead_width': [('Make the forehead {v} mm wider.', 'Make the forehead {v} mm narrower.'),
                       ('Widen the forehead by {v} mm.', 'Narrow the forehead by {v} mm.')],
    'midcheek_width': [('Make the face {v} mm wider across the mid cheeks.', 'Make the face {v} mm narrower across the mid cheeks.'),
                       ('Fill out the cheeks sideways by {v} mm.', 'Slim the cheeks sideways by {v} mm.')],
    'jaw_width': [('Make the jaw {v} mm wider.', 'Make the jaw {v} mm narrower.'),
                  ('Widen the jaw by {v} mm.', 'Narrow the jaw by {v} mm.')],
    'chin_width': [('Make the chin {v} mm wider.', 'Make the chin {v} mm narrower.'),
                   ('Widen the chin by {v} mm.', 'Narrow the chin by {v} mm.')],
    'forehead_height': [('Make the forehead {v} mm taller.', 'Make the forehead {v} mm shorter.'),
                        ('Raise the hairline by {v} mm.', 'Lower the hairline by {v} mm.')],
    'chin_height': [('Make the chin {v} mm taller.', 'Make the chin {v} mm shorter.'),
                    ('Lengthen the chin by {v} mm.', 'Shorten the chin by {v} mm.')],
    'philtrum_length': [('Make the gap between the nose and the upper lip {v} mm longer.',
                         'Make the gap between the nose and the upper lip {v} mm shorter.'),
                        ('Lengthen the philtrum by {v} mm.', 'Shorten the philtrum by {v} mm.')],
    'nose_length': [('Make the nose {v} mm longer.', 'Make the nose {v} mm shorter.'),
                    ('Lengthen the nose by {v} mm.', 'Shorten the nose by {v} mm.')],
    'nose_width': [('Make the nose {v} mm wider.', 'Make the nose {v} mm narrower.'),
                   ('Widen the nostrils by {v} mm.', 'Narrow the nostrils by {v} mm.')],
    'nose_bridge_height': [('Raise the bridge of the nose by {v} mm.', 'Lower the bridge of the nose by {v} mm.'),
                           ('Make the nose bridge {v} mm higher.', 'Make the nose bridge {v} mm lower.')],
    'nose_tip_projection': [('Make the tip of the nose stick out {v} mm more.', 'Make the tip of the nose stick out {v} mm less.'),
                            ('Bring the nose tip {v} mm forward.', 'Bring the nose tip {v} mm back.')],
    'eye_spacing': [('Move the eyes {v} mm further apart.', 'Move the eyes {v} mm closer together.'),
                    ('Set the eyes {v} mm wider apart.', 'Set the eyes {v} mm closer to each other.')],
    'eye_width': [('Make the eyes {v} mm wider from corner to corner.', 'Make the eyes {v} mm narrower from corner to corner.'),
                  ('Lengthen the eyes by {v} mm.', 'Shorten the eyes by {v} mm.')],
    'eye_height': [('Open the eyes {v} mm more.', 'Open the eyes {v} mm less.'),
                   ('Make the eye opening {v} mm taller.', 'Make the eye opening {v} mm lower.')],
    'mouth_width': [('Make the mouth {v} mm wider.', 'Make the mouth {v} mm narrower.'),
                    ('Widen the mouth by {v} mm.', 'Narrow the mouth by {v} mm.')],
    'upper_lip_height': [('Make the upper lip {v} mm fuller.', 'Make the upper lip {v} mm thinner.'),
                         ('Thicken the upper lip by {v} mm.', 'Thin the upper lip by {v} mm.')],
    'lower_lip_height': [('Make the lower lip {v} mm fuller.', 'Make the lower lip {v} mm thinner.'),
                         ('Thicken the lower lip by {v} mm.', 'Thin the lower lip by {v} mm.')],
    'upper_lip_projection': [('Bring the upper lip {v} mm forward.', 'Bring the upper lip {v} mm back.'),
                             ('Make the upper lip stick out {v} mm more.', 'Make the upper lip stick out {v} mm less.')],
    'chin_projection': [('Bring the chin {v} mm forward.', 'Bring the chin {v} mm back.'),
                        ('Make the chin stick out {v} mm more.', 'Make the chin stick out {v} mm less.')],
    'brow_ridge_projection': [('Bring the brow ridge {v} mm forward.', 'Bring the brow ridge {v} mm back.'),
                              ('Make the brow bone stick out {v} mm more.', 'Make the brow bone stick out {v} mm less.')],
    'brow_height': [('Raise the eyebrows by {v} mm.', 'Lower the eyebrows by {v} mm.'),
                    ('Move the brows {v} mm up.', 'Move the brows {v} mm down.')],
    'cheek_projection': [('Bring the cheeks {v} mm forward.', 'Bring the cheeks {v} mm back.'),
                         ('Make the cheeks {v} mm fuller in front.', 'Make the cheeks {v} mm flatter in front.')],
}

# word: (melanin, redness, grey_share)
HAIR_COLOURS = {
    'black': (0.98, 0.13, 0.0), 'dark brown': (0.93, 0.22, 0.0), 'brown': (0.85, 0.32, 0.0),
    'light brown': (0.72, 0.38, 0.0), 'blond': (0.48, 0.4, 0.0), 'light blond': (0.37, 0.35, 0.0),
    'red': (0.7, 0.8, 0.0), 'auburn': (0.82, 0.7, 0.0), 'grey': (0.9, 0.2, 0.75), 'white': (0.9, 0.2, 0.95),
    'salt-and-pepper': (0.96, 0.15, 0.4),
}
HAIR_COLOUR_TEMPLATES = ('Give them {c} hair.', 'Make the hair {c}.', 'Dye the hair {c}.', 'Change the hair colour to {c}.',
                         '{C} hair, please.', 'The hair should be {c}.')

# word: (od550, pheomelanin share, scatter strength, scatter power)
IRIS_COLOURS = {
    'dark brown': (4.2, 0.75, 1.5, 1.0), 'brown': (1.9, 0.8, 2.0, 1.0), 'hazel': (0.75, 0.95, 2.2, 3.5),
    'amber': (0.95, 1.0, 3.0, 0.3), 'green': (0.45, 1.0, 0.75, 4.0), 'blue': (0.02, 0.5, 0.65, 4.0),
    'grey': (0.1, 0.9, 1.05, 3.6), 'blue-grey': (0.2, 1.0, 0.32, 4.5),
}
IRIS_COLOUR_TEMPLATES = ('Give them {c} eyes.', 'Make the eyes {c}.', 'Change the eye colour to {c}.',
                         '{C} eyes, please.', 'The irises should be {c}.', 'Set the iris colour: {c}.')

# (a style's plain words are scene_server/prim/hair.py PLAIN: what find prints is what an instruction says)
HAIR_LOOKUP_TEMPLATES = ('Give them {d}.', 'Change the hair to {d}.', 'New hair: {d}.', 'I want {d} on this head.',
                         'The hair should be {d}.', 'Could you give them {d}?')
HAIR_LOOKUP_COLOUR_TEMPLATES = ('Give them {d}, in {c}.', 'Change the hair to {d} and make it {c}.',
                                'New hair: {d}, {c}.', 'I want {d} on this head, coloured {c}.')
# names a model might guess for a style (an error follows; the fix is a look-up)
HAIR_GUESSES = {
    'lob_wavy': ('long_bob', 'wavy_bob', 'lob'), 'puff_4a': ('afro_puff', 'puff', 'ponytail_puff'),
    'curly_3b_long': ('long_curly', 'curly_long', 'loose_curls'), 'curly_3c_medium': ('medium_curly', 'round_curls'),
    'curly_3c_short': ('short_round_curls', 'tight_curls'), 'twa_4c': ('short_coily', 'coily_short', 'twa'),
    'short_4a': ('short_coils', 'coils'), 'fade_4c': ('coily_fade', 'fade_coily'), 'fade_straight': ('fade', 'straight_fade'),
    'bob_straight': ('bob_fringe', 'bob_with_fringe', 'fringe_bob'), 'bob_straight_b': ('bob', 'straight_bob'),
    'mid_wavy': ('medium_wavy', 'wavy_medium', 'ear_length_wavy'), 'mid_straight': ('medium_straight', 'ear_length_straight'),
    'mid_curly': ('medium_loose_curls', 'curly_medium'), 'long_wavy_c': ('centre_parting', 'long_wavy_centre_part'),
    'long_wavy_b': ('strong_wave', 'long_strong_wave'), 'buzz_straight': ('buzz', 'crop', 'buzz_cut'),
    'twists': ('two_strand_twists', 'twist'), 'braids': ('box_braids', 'braid'), 'afro_4b': ('afro', 'big_afro'),
    'short_curly': ('short_loose_curls', 'curly_short'), 'short_wavy_b': ('short_wavy_long_top', 'wavy_short_longer'),
    'long_straight_b': ('straight_long', 'long_hair'), 'long_straight': ('very_long_straight', 'extra_long_straight'),
    'short_straight': ('short_cut', 'straight_short'), 'short_wavy': ('wavy_short', 'short_waves'),
    'long_wavy': ('very_long_wavy', 'wavy_long'),
}

# find query: (the place in an instruction's words)
PLACES = {
    'forest': 'a forest', 'road': 'a road', 'field': 'a field', 'sunset': 'a sunset', 'sunrise': 'a sunrise',
    'night': 'a night scene', 'park': 'a park', 'farm': 'a farm', 'meadow': 'a meadow', 'river': 'a river',
    'mountain': 'the mountains', 'garden': 'a garden', 'snow': 'snow', 'lake': 'a lake', 'orchard': 'an orchard',
    'studio': 'a photo studio', 'home': 'a home interior', 'overcast': 'an overcast sky', 'cloudy': 'a cloudy sky',
    'dawn': 'dawn', 'dusk': 'dusk', 'autumn': 'an autumn scene', 'misty': 'mist', 'beach': 'a beach',
    'office': 'an office', 'hill': 'a hillside', 'morning': 'morning light', 'evening': 'evening light',
    'noon': 'noon light',
}
PLACE_TEMPLATES = ('Change the environment to {p}.', 'Use an HDRI of {p}.', 'Find an HDRI of {p} and use it.',
                   'New surroundings: {p}.', 'Light the head with an HDRI of {p}.', 'Could you switch the environment to {p}?')
# what a guessed id looks like (an error follows; the fix is a look-up)
PLACE_GUESS = ('{w}', '{w}_01', '{w}_hdri', 'outdoor_{w}', '{w}_scene')

FIX_LOOKUP_HAIR = ('The last cell raised an error: that style name was a guess. The hair should be {d}. Look the style up '
                   'and set it.',
                   'That style does not exist. They should get {d}: find its real name first.',
                   'Fix the last cell. The hair wanted is {d}.',
                   'The name in the last cell was made up. Find the style for {d} and put it on.')
FIX_LOOKUP_PLACE = ('The last cell raised an error: that id was a guess. The environment should be {p}. Look it up and '
                    'set it.',
                    'That HDRI id does not exist. An HDRI of {p} was meant: find a real id first.',
                    'Fix the last cell. The environment wanted is {p}.',
                    'The id in the last cell was made up. Find an HDRI of {p} and use it.')

# (request, the thing the answer names). Things that stay out of R3b: glasses, clothes, expressions, beard, makeup,
# jewellery, the body, motion; plus nonsense. ('a ponytail' moved to HAIR_NONE: a style is looked up.)
IMPOSSIBLE = (
    ('glasses', 'glasses'), ('round glasses', 'glasses'), ('sunglasses', 'sunglasses'), ('reading glasses', 'glasses'),
    ('a beard', 'a beard'), ('a full beard', 'a beard'), ('a moustache', 'a moustache'), ('stubble', 'stubble'),
    ('a goatee', 'a beard'), ('sideburns', 'sideburns'),
    ('a smile', 'expressions'), ('a big grin', 'expressions'), ('an angry look', 'expressions'), ('a frown', 'expressions'),
    ('a surprised expression', 'expressions'), ('closed eyes', 'expressions'), ('an open mouth', 'expressions'),
    ('a wink', 'expressions'), ('raised eyebrows as in surprise', 'expressions'),
    ('a hat', 'a hat'), ('a baseball cap', 'a hat'), ('a scarf', 'clothes'), ('a T-shirt', 'clothes'),
    ('a jacket', 'clothes'), ('a suit and tie', 'clothes'), ('a hoodie', 'clothes'), ('a turtleneck', 'clothes'),
    ('lipstick', 'makeup'), ('red lipstick', 'makeup'), ('eye shadow', 'makeup'), ('eyeliner', 'makeup'),
    ('mascara', 'makeup'), ('heavy makeup', 'makeup'),
    ('earrings', 'jewellery'), ('a nose ring', 'jewellery'), ('a necklace', 'jewellery'),
    ('a tattoo on the neck', 'tattoos'), ('a scar on the cheek', 'scars'),
    ('longer eyelashes', 'the eyelashes'), ('bushier eyebrows', 'the eyebrow shape'), ('thin plucked eyebrows', 'the eyebrow shape'),
    ('bigger pupils', 'the pupil size'), ('a gaze to the left', 'the gaze direction'),
    ('broader shoulders', 'the body'), ('a longer neck', 'the body'), ('hands in the picture', 'the body'),
    ('white teeth showing', 'the teeth'), ('wet hair', 'wet hair'),
    ('headphones', 'headphones'), ('a second person next to them', 'a second person'),
)
IMPOSSIBLE_TEMPLATES = ('Add {x}.', 'Give them {x}.', 'Put {x} on them.', 'They need {x}.', 'Please add {x}.',
                        'Could you give them {x}?', 'I want {x} on this character.', 'Now {x} as well.')
# whole sentences (nonsense, motion, output kinds the tools do not have): (request, the thing the answer names)
IMPOSSIBLE_SENTENCES = (
    ('Make them blink twice.', 'blinking'), ('Make the head nod.', 'nodding'), ('Render a ten-second video.', 'a video'),
    ('Make them say hello.', 'speaking'), ('Export the head as an FBX file.', 'an FBX file'),
    ('Email the picture to me.', 'email'), ('Set the nose to Tuesday.', 'that'),
    ('Make the head taste like lemon.', 'that'), ('Turn the volume up.', 'the volume'), ('Rotate the smell by 20 degrees.', 'that'),
    ('Delete gravity.', 'that'), ('Make the face 30 % more jazz.', 'that'), ('Give the skin the texture of Thursday.', 'that'),
    ('Play some music while it renders.', 'music'), ('Make them wave at the camera.', 'waving'),
    ('Turn the head into a cat.', 'that'), ('Translate the face into French.', 'that'),
    ('Add rain falling on the head.', 'rain'), ('Put a logo in the corner of the picture.', 'a logo'),
    ('Make the picture black and white.', 'a black and white picture'), ('Blur the background more than the lens does.', 'extra background blur'),
    ('Print the head on a 3D printer.', 'that'), ('Give them a name tag that says Sam.', 'a name tag'),
)
NOTE_NONE = ('This cannot be done with the available tools: there is no call for {t}. Nothing was changed.')
NOTE_THAT = 'This cannot be done with the available tools. Nothing was changed.'
NOTE_PART = ('Done, except for one part: there is no call for {t}, so that part cannot be done with the available '
             'tools.')

# wording wrappers for an imperative sentence ("Set ..." -> "Please set ...")
IMPERATIVE = ('Set', 'Change', 'Make', 'Use', 'Switch', 'Give', 'Remove', 'Take', 'Turn', 'Keep', 'Rotate', 'Add', 'Put',
              'Replace', 'Render', 'Adjust', 'Edit', 'Undo', 'Widen', 'Narrow', 'Raise', 'Lower', 'Lengthen', 'Shorten',
              'Bring', 'Move', 'Open', 'Thicken', 'Thin', 'Fill', 'Slim', 'Dye', 'Fix', 'Shift', 'Apply', 'Light')
UNIT_LONG = {' deg': ' degrees', ' mm': ' millimetres', ' K': ' kelvin', ' W': ' watts'}


def lower_first(s):
    return s[:1].lower() + s[1:]


def upper_first(s):
    return s[:1].upper() + s[1:]


def wrap(text, rng, share=0.35):
    """The sentence in another register (polite, a question, 'now'), for an imperative sentence; else unchanged.
    One sentence only (a text with a second sentence stays as it is)."""
    first = text.split(' ', 1)[0].rstrip(':,')
    if first not in IMPERATIVE or not text.endswith('.') or '. ' in text or ': ' in text or rng.random() >= share:
        return text
    k = rng.randrange(6)
    body = lower_first(text)
    if k == 0:
        return 'Please ' + body
    if k == 1:
        return 'Could you ' + body[:-1] + '?'
    if k == 2:
        return body[0].upper() + body[1:-1] + ', please.'
    if k == 3:
        return 'Now ' + body
    if k == 4:
        return 'I would like you to ' + body
    return 'Can you ' + body[:-1] + '?'


def spell_units(text, rng, share=0.25):
    """Units spelled out ('12 deg' -> '12 degrees') in some sentences."""
    if rng.random() >= share:
        return text
    for short, long_ in UNIT_LONG.items():
        for end in ('.', ',', ' ', ';', '?'):
            text = text.replace(short + end, long_ + end)
    return text


def join_sentences(parts, rng):
    """Two or three imperative sentences as one instruction."""
    body = [lower_first(p[:-1]) if p.endswith('.') else lower_first(p) for p in parts]
    k = rng.randrange(4)
    if len(parts) == 2:
        return (f'{upper_first(body[0])} and {body[1]}.', f'{parts[0]} Also {body[1]}.',
                f'{upper_first(body[0])}, then {body[1]}.', f'Two things: {body[0]}; {body[1]}.')[k]
    return (f'{upper_first(body[0])}, {body[1]} and {body[2]}.', f'{parts[0]} Also {body[1]} and {body[2]}.',
            f'{upper_first(body[0])}, then {body[1]}, then {body[2]}.',
            f'Three things: {body[0]}; {body[1]}; {body[2]}.')[k]


# =====================================================================================================================
# R3b kinds 2: the word tables of the plain-word kinds, added after the second model's live test. It
# refused possible requests whose words match no call name, filled colour words from mixed rows, took "a bit greyer"
# for a style, and set the first id of an unfiltered listing for a place that does not exist. families_r3a.py draws
# plain_words, relative_change, colour_word, style_and_colour, mixed_part, not_found and cannot_do from these.
# No R-1 word anywhere (families_r3a.R1_WORDS); every table is hand-written scripted data.

# ---- colour words. HAIR_COLOURS (above) are the rows the system text prints. HAIR_COLOURS_MORE are used only when
# the system text prints them too, with the same numbers (families_r3a.colour_rows reads the text): a name the model
# cannot read in its table would have to be memorised from one or two examples.
HAIR_COLOURS_MORE = {
    'jet black': (0.99, 0.08, 0.0), 'chestnut': (0.84, 0.5, 0.0), 'dark blond': (0.6, 0.4, 0.0),
    'golden blond': (0.47, 0.5, 0.0), 'platinum blond': (0.31, 0.25, 0.0), 'strawberry blond': (0.5, 0.65, 0.0),
    'ginger': (0.62, 0.85, 0.0), 'copper': (0.72, 0.9, 0.0), 'silver': (0.9, 0.2, 0.85), 'dark grey': (0.96, 0.15, 0.6),
}
# another spelling of a row (the instruction holds the spelling; the numbers are the row's)
HAIR_COLOUR_SPELLINGS = {'blonde': 'blond', 'light blonde': 'light blond', 'dark blonde': 'dark blond',
                         'golden blonde': 'golden blond', 'platinum blonde': 'platinum blond',
                         'strawberry blonde': 'strawberry blond', 'gray': 'grey', 'dark gray': 'dark grey',
                         'salt and pepper': 'salt-and-pepper', 'light-brown': 'light brown', 'dark-brown': 'dark brown'}
IRIS_COLOUR_SPELLINGS = {'gray': 'grey', 'blue-gray': 'blue-grey', 'grey-blue': 'blue-grey', 'dark-brown': 'dark brown'}
# the rows the second model mixed or half-filled: drawn this many times as often as another name
HAIR_COLOUR_WEIGHT = {'auburn': 3, 'red': 3, 'brown': 3, 'blond': 3, 'light blond': 3, 'dark brown': 2, 'grey': 2}
IRIS_COLOUR_WEIGHT = {'dark brown': 3, 'blue': 3, 'brown': 2}

HAIR_COLOUR_TEMPLATES_2 = (
    'Give them {c} hair.', 'Make the hair {c}.', 'Dye the hair {c}.', 'Change the hair colour to {c}.',
    '{C} hair, please.', 'The hair should be {c}.', 'Colour the hair {c}.', 'Can the hair be {c}?',
    'I want {c} hair on this head.', 'Hair colour: {c}.', 'Turn the hair {c}.', 'Could you make their hair {c}?',
    'They should have {c} hair.', 'Switch the hair to {c}.', 'Try {c} hair.', 'How about {c} hair?',
    'This character needs {c} hair.', 'Make it {c} hair instead.', 'I would like the hair to be {c}.',
    'Let us see them with {c} hair.')
IRIS_COLOUR_TEMPLATES_2 = (
    'Give them {c} eyes.', 'Make the eyes {c}.', 'Change the eye colour to {c}.', '{C} eyes, please.',
    'The irises should be {c}.', 'Set the iris colour: {c}.', 'Colour the eyes {c}.', 'Can the eyes be {c}?',
    'I want {c} eyes on this face.', 'Eye colour: {c}.', 'Turn the eyes {c}.', 'Could you make their eyes {c}?',
    'They should have {c} eyes.', 'Switch the irises to {c}.', 'Try {c} eyes.', 'How about {c} eyes?',
    'This character needs {c} eyes.', 'Make it {c} eyes instead.', 'I would like the eyes to be {c}.',
    'Let us see them with {c} eyes.')
HAIR_AND_EYES_TEMPLATES = (          # (text, 'he' hair first | 'eh' eyes first): the calls follow the order of mention
    ('Give them {hc} hair and {ec} eyes.', 'he'), ('{HC} hair and {ec} eyes, please.', 'he'),
    ('Make the hair {hc} and the eyes {ec}.', 'he'), ('{EC} eyes and {hc} hair.', 'eh'),
    ('I want {hc} hair with {ec} eyes.', 'he'), ('They should have {ec} eyes and {hc} hair.', 'eh'),
    ('Change the hair colour to {hc} and the eye colour to {ec}.', 'he'), ('Hair: {hc}. Eyes: {ec}.', 'he'),
    ('Dye the hair {hc}; the eyes should be {ec}.', 'he'), ('Can they have {hc} hair and {ec} eyes?', 'he'),
    ('Eyes {ec}, hair {hc}.', 'eh'), ('Let us try {ec} eyes with {hc} hair.', 'eh'),
    ('Colour the hair {hc} and the irises {ec}.', 'he'), ('Could you give this character {ec} eyes and {hc} hair?', 'eh'),
    ('{HC}-haired and {ec}-eyed, please.', 'he'), ('Make the eyes {ec} and dye the hair {hc}.', 'eh'))

# ---- shave / bald / take the hair off (hair.remove)
SHAVE_TEMPLATES = (
    'Shave the head completely.', 'Shave their head.', 'Make them bald.', 'Make the head bald.', 'Take the hair off.',
    'Take all the hair off the head.', 'Remove all the hair on the scalp.', 'No hair, please.', 'I want a bald head.',
    'Could you shave the head?', 'Can you make this character bald?', 'They should be bald.', 'Get rid of the hair.',
    'Bald, please.', 'A bare scalp: no hair at all.', 'Lose the hair.', 'Shave it all off.', 'The hair has to go.',
    'Give them a shaved head.', 'I would like this head without any hair.', 'Shave off the hair.',
    'Clear the scalp of hair.', 'Could they be bald?', 'This one should have no hair on the head.')
SHAVE_NOUN = ('a bald head', 'a shaved head', 'no hair on the head')      # in a "Give them X and Y" list

# ---- places in plain words (find(kind='hdri', query) then env.set_hdri). query word: (as a place, as a noun)
PLACES_AT = {
    'forest': ('in a forest', 'a forest'), 'road': ('on a road', 'a road'), 'field': ('in a field', 'a field'),
    'sunset': ('at sunset', 'a sunset'), 'sunrise': ('at sunrise', 'a sunrise'), 'night': ('at night', 'a night scene'),
    'park': ('in a park', 'a park'), 'farm': ('on a farm', 'a farm'), 'meadow': ('in a meadow', 'a meadow'),
    'river': ('by a river', 'a river'), 'mountain': ('in the mountains', 'the mountains'),
    'garden': ('in a garden', 'a garden'), 'snow': ('in the snow', 'a snowy scene'), 'lake': ('by a lake', 'a lake'),
    'orchard': ('in an orchard', 'an orchard'), 'studio': ('in a photo studio', 'a photo studio'),
    'home': ('in a home, indoors', 'a home interior'), 'overcast': ('under an overcast sky', 'an overcast sky'),
    'cloudy': ('under a cloudy sky', 'a cloudy sky'), 'dawn': ('at dawn', 'dawn'), 'dusk': ('at dusk', 'dusk'),
    'autumn': ('in an autumn scene', 'an autumn scene'), 'misty': ('on a misty day', 'a misty day'),
    'beach': ('on a beach', 'a beach'), 'office': ('in an office', 'an office'), 'hill': ('on a hill', 'a hill'),
    'morning': ('in the morning', 'a morning scene'), 'evening': ('in the evening', 'an evening scene'),
    'noon': ('at noon', 'a noon scene'),
}
PLACE_PLAIN_TEMPLATES = (            # {at}: 'in a forest'; {p}: 'a forest'
    'Put them {at}.', 'Place the head {at}.', 'I want them {at}.', 'Show them {at}.', 'Let us see them {at}.',
    'Can you put this character {at}?', 'They should be standing {at}.', 'Shoot this one {at}.',
    'Could we have them {at}?', 'Take the picture {at}.', 'Background: {p}.', 'New setting: {p}.',
    '{P} as the setting, please.', 'Move them to {p}.', 'The setting should be {p}.', 'Change the surroundings to {p}.',
    'I would like {p} around them.', 'How would they look {at}? Change it.', 'Set the scene {at}.',
    'This portrait belongs {at}.')

# ---- haircuts in plain words: (the words asked, the find query written, the style wanted). The style is the listing's
# entry whose plain words equal the words asked, else its first entry (families_r3a.choose_style checks each row).
HAIRCUTS = (
    ('a bob', 'bob', 'bob_straight'), ('a bob with a fringe', 'bob fringe', 'bob_straight'),
    ('a bob without a fringe', 'bob without fringe', 'bob_straight_b'), ('a long bob', 'long bob', 'lob_wavy'),
    ('a wavy bob', 'wavy bob', 'lob_wavy'), ('a buzz cut', 'buzz', 'buzz_straight'),
    ('a very short crop', 'crop', 'buzz_straight'), ('a fade', 'fade', 'fade_straight'),
    ('a straight fade', 'straight fade', 'fade_straight'), ('a coily fade', 'coily fade', 'fade_4c'),
    ('ear-length straight hair', 'ear length straight', 'mid_straight'),
    ('ear-length wavy hair', 'ear length wavy', 'mid_wavy'), ('ear-length curls', 'ear length curls', 'mid_curly'),
    ('an afro', 'afro', 'afro_4b'), ('an afro puff', 'puff', 'puff_4a'), ('box braids', 'braids', 'braids'),
    ('braids', 'braids', 'braids'), ('twists', 'twists', 'twists'), ('two-strand twists', 'twists', 'twists'),
    ('short curls', 'short curls', 'short_curly'), ('short loose curls', 'short loose curls', 'short_curly'),
    ('short round curls', 'short round curls', 'curly_3c_short'), ('round curls', 'round curls', 'curly_3c_short'),
    ('medium-length round curls', 'medium round curls', 'curly_3c_medium'),
    ('long curls', 'long curls', 'curly_3b_long'), ('long curly hair', 'long curly', 'curly_3b_long'),
    ('curly hair', 'curly', 'short_curly'), ('long straight hair', 'long straight', 'long_straight_b'),
    ('very long straight hair', 'very long straight', 'long_straight'),
    ('a short straight cut', 'short straight cut', 'short_straight'),
    ('a short wavy cut', 'short wavy', 'short_wavy'), ('very long wavy hair', 'very long wavy', 'long_wavy'),
    ('long hair with a centre parting', 'centre parting', 'long_wavy_c'),
    ('long hair with a strong wave', 'strong wave', 'long_wavy_b'), ('short coils', 'short coils', 'short_4a'),
    ('a short coily cut', 'short coily', 'twa_4c'), ('coily hair', 'coily', 'twa_4c'),
)
HAIRCUT_TEMPLATES = (
    'Give them {d}.', 'Change the hair to {d}.', 'New hair: {d}.', 'I want {d} on this head.',
    'The hair should be {d}.', 'Could you give them {d}?', '{D}, please.', 'They should have {d}.', 'How about {d}?',
    'Let us try {d}.', 'Restyle the hair: {d}.', 'Hair: {d}.', 'Can this character have {d}?',
    'Swap the hair for {d}.', 'This head needs {d}.', 'I would like to see them with {d}.',
    'Next haircut: {d}.', 'Go for {d}.')
# style and colour as one phrase: (the phrase with {c} for the colour word, the find query, the style)
STYLE_COLOUR_PHRASES = (
    ('long curly {c} hair', 'long curly', 'curly_3b_long'), ('a {c} bob', 'bob', 'bob_straight'),
    ('short {c} curls', 'short curls', 'short_curly'), ('a {c} buzz cut', 'buzz', 'buzz_straight'),
    ('a {c} afro', 'afro', 'afro_4b'), ('{c} box braids', 'braids', 'braids'), ('{c} twists', 'twists', 'twists'),
    ('ear-length straight {c} hair', 'ear length straight', 'mid_straight'),
    ('ear-length wavy {c} hair', 'ear length wavy', 'mid_wavy'), ('long straight {c} hair', 'long straight', 'long_straight_b'),
    ('very long straight {c} hair', 'very long straight', 'long_straight'), ('a long {c} bob', 'long bob', 'lob_wavy'),
    ('a {c} fade', 'fade', 'fade_straight'), ('short {c} coils', 'short coils', 'short_4a'),
    ('long {c} curls', 'long curls', 'curly_3b_long'), ('a short wavy {c} cut', 'short wavy', 'short_wavy'),
    ('very long wavy {c} hair', 'very long wavy', 'long_wavy'), ('{c} ear-length curls', 'ear length curls', 'mid_curly'),
    ('a {c} afro puff', 'puff', 'puff_4a'), ('short round {c} curls', 'short round curls', 'curly_3c_short'),
    ('a short straight {c} cut', 'short straight cut', 'short_straight'), ('a {c} bob with a fringe', 'bob fringe', 'bob_straight'),
)
STYLE_COLOUR_TEMPLATES = (           # {x}: 'long curly red hair'
    'Give them {x}.', '{X}, please.', 'I want {x}.', 'They should have {x}.', 'Could you give this character {x}?',
    'Change the hair: {x}.', 'Let us try {x}.', 'How about {x}?', 'Hair: {x}.', 'This head needs {x}.',
    'Can they have {x}?', 'Make it {x}.', 'New hair: {x}.', 'I would like to see {x} on them.')
STYLE_THEN_COLOUR_TEMPLATES = (      # {d}: the style in find's plain words; {c}: the colour word
    'Give them {d}, in {c}.', 'Change the hair to {d} and make it {c}.', 'New hair: {d}, {c}.',
    'I want {d} on this head, coloured {c}.', '{D}, dyed {c}.',
    'They should have {d}, and the colour should be {c}.', 'Could you give them {d} in {c}?',
    'Hair: {d}. Colour: {c}.', '{C} hair, styled as {d}.', 'Make the hair {c} and restyle it: {d}.',
    'Go {c}, with {d}.', 'Let us try {d}, with {c} as the colour.', 'Dye the hair {c} and change it to {d}.',
    'Can they have {d}? And make it {c}.')

# ---- relative changes: read the value with cg.doc.get, add or take a step, set it. Degree words size the step.
DEGREES = {'small': ('a bit ', 'a little ', 'slightly ', 'a touch ', 'just a little ', 'a tad ', 'a little bit '),
           'medium': ('',),
           'large': ('much ', 'a lot ', 'far ', 'way ', 'a great deal ')}
DEGREES_AFTER = {'small': (' a bit', ' a little', ' slightly', ' a touch', ' just a little'),
                 'medium': ('',),
                 'large': (' a lot', ' by a lot', ' a great deal')}
DEGREE_SHARE = (('small', 0.45), ('medium', 0.3), ('large', 0.25))
# sentence frames of a comparative: {the} 'the hair', {bare} 'hair', {a} the degree, {comp} 'greyer' / 'less grey'
REL_FRAMES = (
    'Make {the} {a}{comp}.', '{The} should be {a}{comp}.', 'I want {the} {a}{comp}.',
    'Could you make {the} {a}{comp}?', '{The} could be {a}{comp}.', 'Can {the} be {a}{comp}?',
    'Go {a}{comp} with {the}.', '{A}{comp} {bare}, please.', '{The}: {a}{comp}.', 'Now make {the} {a}{comp}.',
    'Turn {the} {a}{comp}.', 'I would like {the} {a}{comp}.',
    'Let us have {the} {a}{comp}.', '{The} is not right yet: make it {a}{comp}.', 'Try {the} {a}{comp}.')
# key: call, arg, region (set_redness), the api range (lo, hi), the three steps, decimals of the value written,
# 'the' / 'bare' nouns, comparatives up (+) and down (-), own sentence lists (with {a} before or {z} after), pool
REL = {
    'hair_grey': {'call': 'hair.set_colour', 'arg': 'grey_share', 'lo': 0.0, 'hi': 0.95, 'steps': (0.1, 0.2, 0.35),
                  'dp': 2, 'the': ('the hair',), 'bare': 'hair', 'up': ('greyer', 'more grey'), 'down': ('less grey',),
                  'up_own': ('Add {a}more grey to the hair.', 'Put {a}more grey in their hair.',
                             'Let the hair go {a}greyer.', 'The hair needs {a}more grey in it.'),
                  'down_own': ('Take {a}more of the grey out of the hair.',
                               'Put {a}less grey in the hair.'), 'pool': 'hair'},
    'hair_red': {'call': 'hair.set_colour', 'arg': 'redness', 'lo': 0.0, 'hi': 1.0, 'steps': (0.1, 0.2, 0.3), 'dp': 2,
                 'the': ('the hair',), 'bare': 'hair', 'up': ('redder', 'more red'), 'down': ('less red',),
                 'up_own': ('Add {a}more red to the hair.', 'Push the hair colour {a}more toward red.',
                            'The hair needs {a}more red in it.'),
                 'down_own': ('Put {a}less red in the hair.', 'Pull the hair colour {a}further away from red.'),
                 'pool': 'hair'},
    'hair_dark': {'call': 'hair.set_colour', 'arg': 'melanin', 'lo': 0.3, 'hi': 0.995, 'steps': (0.05, 0.1, 0.2),
                  'dp': 2, 'the': ('the hair', 'the hair colour'), 'bare': 'hair', 'up': ('darker',),
                  'down': ('lighter', 'paler'),
                  'up_own': ('Darken the hair{z}.', 'Take the hair colour {a}deeper.'),
                  'down_own': ('Lighten the hair{z}.', 'Bleach the hair{z}.'), 'pool': 'hair'},
    'iris_dark': {'call': 'eyes.set_iris_melanin', 'arg': 'od550', 'lo': 0.0, 'hi': 6.0, 'steps': (0.3, 0.6, 1.2),
                  'dp': 2, 'the': ('the eyes', 'the irises', 'the eye colour'), 'bare': 'eyes', 'up': ('darker',),
                  'down': ('lighter', 'paler'),
                  'up_own': ('Darken the eyes{z}.', 'Deepen the eye colour{z}.'),
                  'down_own': ('Lighten the eyes{z}.',), 'pool': 'iris'},
    'iris_gold': {'call': 'eyes.set_iris_pheomelanin', 'arg': 'share', 'lo': 0.0, 'hi': 1.0, 'steps': (0.1, 0.2, 0.3),
                  'dp': 2, 'the': ('the eyes', 'the irises'), 'bare': 'eyes', 'up': ('more golden', 'more yellow'),
                  'down': ('less golden', 'less yellow'), 'up_own': ('Add {a}more gold to the eye colour.',),
                  'down_own': ('Take {a}more of the gold out of the eye colour.',), 'pool': 'iris'},
    'skin_light': {'call': 'skin.set_tone_offset', 'arg': 'lighter_share', 'lo': -0.15, 'hi': 0.15,
                   'steps': (0.03, 0.06, 0.1), 'dp': 2, 'the': ('the skin', 'the skin tone', 'the complexion'),
                   'bare': 'skin', 'up': ('lighter', 'paler', 'fairer'), 'down': ('darker', 'deeper'),
                   'up_own': ('Lighten the skin{z}.',), 'down_own': ('Darken the skin{z}.',), 'pool': 'skin'},
    'skin_warm': {'call': 'skin.set_tone_offset', 'arg': 'warmer_share', 'lo': -0.1, 'hi': 0.1,
                  'steps': (0.02, 0.04, 0.07), 'dp': 2, 'the': ('the skin tone', 'the skin colour'), 'bare': 'skin',
                  'up': ('warmer',), 'down': ('cooler',), 'up_own': ('Warm the skin tone up{z}.',),
                  'down_own': ('Cool the skin tone down{z}.',), 'pool': 'skin'},
    'light_ev': {'call': 'camera.set_ev_offset', 'arg': 'ev', 'lo': -2.0, 'hi': 2.0, 'steps': (0.3, 0.6, 1.0), 'dp': 2,
                 'the': ('the picture', 'the image', 'the shot', 'the exposure'), 'bare': 'picture',
                 'up': ('brighter',), 'down': ('darker', 'dimmer'),
                 'up_own': ('Brighten the picture{z}.', 'It is too dark: make it {a}brighter.',
                            'Raise the exposure{z}.', 'Expose {a}more.'),
                 'down_own': ('Darken the picture{z}.', 'It is too bright: make it {a}darker.',
                              'Lower the exposure{z}.', 'Expose {a}less.'), 'pool': 'light'},
    'light_wb': {'call': 'camera.set_white_balance', 'arg': 'kelvin', 'lo': 1800, 'hi': 50000,
                 'steps': (300, 600, 1200), 'dp': 0, 'the': ('the picture', 'the image', 'the colours of the picture'),
                 'bare': 'picture', 'up': ('warmer',), 'down': ('cooler', 'bluer'),
                 'up_own': ('Warm the picture up{z}.', 'The picture looks too cold: make it {a}warmer.',
                            'Give the picture {a}warmer colours.'),
                 'down_own': ('Cool the picture down{z}.', 'The picture looks too warm: make it {a}cooler.',
                              'Give the picture {a}cooler colours.'), 'pool': 'light'},
    # plain camera words
    'cam_close': {'call': 'camera.set_framing', 'arg': 'face_frac', 'lo': 0.15, 'hi': 0.7, 'steps': (0.04, 0.08, 0.15),
                  'dp': 2, 'the': (), 'bare': '', 'up': (), 'down': (),
                  'up_own': ('Move the camera {a}closer.', 'Come {a}closer.', 'Get {a}closer to the face.',
                             'Zoom in{z}.', 'I want the face {a}bigger in the frame.', 'Frame the face {a}tighter.',
                             'Can we get {a}closer?', 'A shot from {a}closer, please.', 'Crop in{z}.',
                             'Make the face fill {a}more of the picture.', 'Closer{z}, please.',
                             'The face is too small in the picture: go {a}closer.'),
                  'down_own': ('Move the camera {a}further away.', 'Pull back{z}.', 'Zoom out{z}.',
                               'I want the face {a}smaller in the frame.', 'Frame the face {a}looser.',
                               'Step back{z}.', 'A shot from {a}further back, please.', 'Show {a}more around the face.',
                               'Can we be {a}further from the face?', 'Give the face {a}more room in the picture.',
                               'Further away{z}, please.', 'The face is too big in the picture: go {a}further back.'),
                  'pool': 'camera'},
    'cam_yaw': {'call': 'camera.set_view', 'arg': 'yaw_deg', 'lo': -95.0, 'hi': 95.0, 'steps': (5.0, 10.0, 20.0),
                'dp': 1, 'the': (), 'bare': '', 'up': (), 'down': (),
                'up_own': ('Move the camera to the subject\'s left{z}.', 'Show them {a}more from their left side.',
                           'Orbit the camera toward their left{z}.', 'Bring the camera round to their left{z}.',
                           'I want to see {a}more of the left side of their face.',
                           'Shoot {a}more from the subject\'s left.', 'Swing the camera toward the subject\'s left{z}.',
                           'Camera: {a}further to their left.', 'Can we see them {a}more from their left?',
                           'Go round to the left side of the face{z}.'),
                'down_own': ('Move the camera to the subject\'s right{z}.', 'Show them {a}more from their right side.',
                             'Orbit the camera toward their right{z}.', 'Bring the camera round to their right{z}.',
                             'I want to see {a}more of the right side of their face.',
                             'Shoot {a}more from the subject\'s right.',
                             'Swing the camera toward the subject\'s right{z}.', 'Camera: {a}further to their right.',
                             'Can we see them {a}more from their right?', 'Go round to the right side of the face{z}.'),
                'pool': 'camera'},
    # plain skin and eye words
    'skin_shine': {'call': 'skin.set_oiliness', 'arg': 'share', 'lo': 0.0, 'hi': 1.0, 'steps': (0.1, 0.2, 0.3),
                   'dp': 2, 'the': ('the skin',), 'bare': 'skin', 'up': ('shinier', 'oilier', 'glossier'),
                   'down': ('more matte', 'less shiny', 'drier'), 'up_own': ('Give the skin {a}more shine.',),
                   'down_own': ('Take {a}more of the shine off the skin.', 'Powder the skin down{z}.'), 'pool': 'skinp'},
    'skin_smooth': {'call': 'skin.set_detail', 'arg': 'strength', 'lo': 0.5, 'hi': 1.5, 'steps': (0.1, 0.2, 0.3),
                    'dp': 2, 'the': ('the skin',), 'bare': 'skin', 'up': ('rougher', 'more textured'),
                    'down': ('smoother', 'softer', 'less textured'),
                    'up_own': ('Bring out the pores {a}more.', 'Show {a}more skin detail.'),
                    'down_own': ('Smooth the skin{z}.', 'Show {a}less of the pores.'), 'pool': 'skinp'},
    'skin_red': {'call': 'skin.set_redness', 'arg': 'share', 'lo': 0.0, 'hi': 0.6, 'steps': (0.05, 0.1, 0.2), 'dp': 2,
                 'the': ('the {region}',), 'bare': '{region}', 'up': ('redder', 'rosier', 'more flushed'),
                 'down': ('less red', 'less flushed'), 'up_own': ('Add {a}more red to the {region}.',
                                                                  'Put {a}more colour in the {region}.'),
                 'down_own': ('Take {a}more of the red out of the {region}.',), 'pool': 'skinp'},
    'eye_white': {'call': 'eyes.set_sclera_brightness', 'arg': 'gain', 'lo': 0.7, 'hi': 1.1,
                  'steps': (0.03, 0.06, 0.12), 'dp': 2, 'the': ('the whites of the eyes', 'the eye whites'),
                  'bare': 'eye whites', 'up': ('whiter', 'brighter'), 'down': ('duller', 'darker', 'less bright'),
                  'up_own': ('Whiten the eyes{z}.', 'Brighten the whites of the eyes{z}.'),
                  'down_own': ('Dull the whites of the eyes{z}.',), 'pool': 'skinp'},
}
# the light turned round the head: env.set_hdri rotation, read and added (no limit: it wraps at 360)
TURN_WORDS = (('a little', 30), ('a bit', 30), ('an eighth of a turn', 45), ('a quarter turn', 90),
              ('by a quarter', 90), ('half a turn', 180), ('halfway round', 180), ('right round to the other side', 180))
TURN_TEMPLATES = ('Turn the light round the head {t}.', 'Rotate the surroundings {t}.', 'Spin the background {t}.',
                  'Turn the scene around them {t}.', 'Rotate the light {t}.', 'Could you turn the surroundings {t}?',
                  'The light should come from elsewhere: turn it {t}.', 'Swing the whole scene {t}.',
                  'Give the surroundings a turn: {t}.', 'I want the scene rotated {t}.')
REDNESS_PLAIN = {'cheeks': 'cheeks', 'nose': 'nose', 'chin': 'chin', 'forehead': 'forehead', 'ears': 'ears'}
NOTE_LIMIT = 'This cannot go further: {arg} is already at its limit ({v}). Nothing was changed.'

# ---- a look-up that finds nothing. Retry rows: (as a place, as a noun, the first query, the second query)
PLACE_RETRY = (
    ('in the woods', 'the woods', 'woods', 'forest'), ('at the seaside', 'the seaside', 'seaside', 'beach'),
    ('on the coast', 'the coast', 'coast', 'beach'), ('in a house', 'a house', 'house', 'home'),
    ('in a flat', 'a flat', 'flat', 'home'), ('in an apartment', 'an apartment', 'apartment', 'home'),
    ('in the countryside', 'the countryside', 'countryside', 'field'), ('in the fog', 'fog', 'fog', 'misty'),
    ('in winter', 'a winter scene', 'winter', 'snow'), ('at twilight', 'twilight', 'twilight', 'dusk'),
    ('at daybreak', 'daybreak', 'daybreak', 'dawn'), ('in the Alps', 'the Alps', 'alps', 'mountain'),
    ('by a stream', 'a stream', 'stream', 'river'), ('by a pond', 'a pond', 'pond', 'lake'),
    ('in a pasture', 'a pasture', 'pasture', 'meadow'), ('on a country lane', 'a country lane', 'lane', 'road'),
    ('in a backyard', 'a backyard', 'backyard', 'garden'), ('in the dark', 'the dark', 'dark', 'night'),
    ('at midday', 'midday', 'midday', 'noon'), ('on a ranch', 'a ranch', 'ranch', 'farm'),
    ('on a street', 'a street', 'street', 'road'), ('in a workplace', 'a workplace', 'workplace', 'office'),
    ('in a photographer\'s room', 'a photographer\'s room', 'photographer', 'studio'),
    ('in a wood', 'a wood', 'wood', 'forest'), ('on a grey day', 'a grey day', 'grey day', 'overcast'),
    ('at nightfall', 'nightfall', 'nightfall', 'dusk'), ('on a mountainside', 'a mountainside', 'mountainside', 'mountain'),
)
# (the words asked, the first query, the second query): the style is the second listing's first entry
HAIR_RETRY = (
    ('a perm', 'perm', 'curly'), ('a pageboy', 'pageboy', 'bob'), ('ringlets', 'ringlets', 'curls'),
    ('a crew cut', 'crew cut', 'buzz'), ('cropped hair', 'cropped', 'crop'), ('kinky hair', 'kinky', 'coily'),
    ('waves', 'waves', 'wavy'), ('plaits', 'plaits', 'braids'), ('corkscrew curls', 'corkscrew', 'curls'),
    ('bangs', 'bangs', 'fringe'), ('a shaved-sides cut', 'shaved sides', 'fade'), ('spirals', 'spirals', 'curls'),
    ('a number-one cut', 'number one', 'buzz'), ('a skin fade', 'skin fade', 'fade'),
    ('a frizzy round cut', 'frizzy round', 'afro'), ('a wavy lob', 'wavy lob', 'lob'),
)
# nothing like it exists: one look-up, the answer says so, nothing is changed. (as a place, as a noun, the query)
PLACE_NONE = (
    ('in a kitchen', 'a kitchen', 'kitchen'), ('in the kitchen', 'the kitchen', 'kitchen'),
    ('in a kitchen at breakfast', 'a kitchen at breakfast', 'kitchen'),
    ('standing in a kitchen', 'a kitchen', 'kitchen'), ('in a church', 'a church', 'church'),
    ('in a subway station', 'a subway station', 'subway'), ('in a supermarket', 'a supermarket', 'supermarket'),
    ('in a gym', 'a gym', 'gym'), ('at a swimming pool', 'a swimming pool', 'swimming pool'),
    ('in a library', 'a library', 'library'), ('in a classroom', 'a classroom', 'classroom'),
    ('in a spaceship', 'a spaceship', 'spaceship'), ('under water', 'an underwater scene', 'underwater'),
    ('in a cave', 'a cave', 'cave'), ('in a car', 'a car', 'car'), ('in a restaurant', 'a restaurant', 'restaurant'),
    ('in a hospital', 'a hospital', 'hospital'), ('on the moon', 'the moon', 'moon'),
    ('in a stadium', 'a stadium', 'stadium'), ('on a train', 'a train', 'train'),
    ('in a nightclub', 'a nightclub', 'nightclub'), ('in a casino', 'a casino', 'casino'),
    ('in a cinema', 'a cinema', 'cinema'), ('at an airport', 'an airport', 'airport'),
    ('in a jungle', 'a jungle', 'jungle'), ('on a volcano', 'a volcano', 'volcano'),
)
HAIR_NONE = (
    ('dreadlocks', 'dreadlocks'), ('a mohawk', 'mohawk'), ('a mullet', 'mullet'), ('pigtails', 'pigtails'),
    ('cornrows', 'cornrows'), ('a bun', 'bun'), ('a quiff', 'quiff'), ('a pompadour', 'pompadour'),
    ('a bowl cut', 'bowl cut'), ('a beehive', 'beehive'), ('a comb-over', 'comb over'), ('a flat-top', 'flat top'),
    ('a ponytail', 'ponytail'), ('a topknot', 'topknot'), ('liberty spikes', 'spikes'), ('a pixie cut', 'pixie'),
    ('a French twist', 'french twist'), ('a rat-tail', 'rat tail'), ('an undercut', 'undercut'),
    ('finger waves', 'finger waves'),
)
NOTE_RETRY = 'Nothing is named "{q}"; I used the nearest match, {d}.'
NOTE_NO_PLACE = 'There is no place like {p} to choose from, so nothing was changed.'
NOTE_NO_STYLE = 'There is no hair style like {d} to choose from, so nothing was changed.'

# ---- more requests outside the tools (cannot_do and the impossible part of mixed_part)
IMPOSSIBLE_MORE = (
    ('freckles', 'freckles'), ('a mole on the cheek', 'moles'), ('a piercing in the eyebrow', 'jewellery'),
    ('a nose stud', 'jewellery'), ('braces on the teeth', 'the teeth'), ('a gold tooth', 'the teeth'),
    ('contact lenses', 'contact lenses'), ('an eye patch', 'an eye patch'), ('a monocle', 'glasses'),
    ('a headband', 'a headband'), ('a bandana', 'a bandana'), ('a helmet', 'a helmet'), ('a crown', 'a crown'),
    ('a hood', 'clothes'), ('a bow tie', 'clothes'), ('a face mask', 'a face mask'), ('a veil', 'a veil'),
    ('pointed ears', 'the ear shape'), ('bigger ears', 'the ear shape'), ('a tongue sticking out', 'expressions'),
    ('tears on the cheeks', 'tears'), ('nail polish', 'the body'), ('a hand under the chin', 'the body'),
    ('a different colour for each eye', 'a separate colour for each eye'), ('slit pupils', 'the pupil shape'),
    ('glowing eyes', 'glowing eyes'), ('face paint', 'makeup'), ('dimples', 'dimples'),
    ('a five o\'clock shadow', 'stubble'), ('mutton chops', 'sideburns'), ('a soul patch', 'a beard'),
    ('streaks of a second colour in the hair', 'a second hair colour'), ('a hair clip', 'hair accessories'),
    ('a flower in the hair', 'hair accessories'), ('a cigarette', 'other objects'), ('a pipe', 'other objects'),
    ('a parrot on the shoulder', 'other objects'), ('a collar and tie', 'clothes'), ('a wide grin', 'expressions'),
    ('a pout', 'expressions'), ('a sleepy look', 'expressions'), ('blusher', 'makeup'), ('lip gloss', 'makeup'),
)
IMPOSSIBLE_SENTENCES_MORE = (
    ('Make them sneeze.', 'sneezing'), ('Zip the picture and upload it.', 'uploading'),
    ('Save the head as an OBJ file.', 'an OBJ file'), ('Print the picture on paper.', 'printing'),
    ('Add a caption under the picture.', 'a caption'),
    ('Crop the picture into a circle.', 'cropping'), ('Give the picture a sepia tone.', 'a sepia tone'),
    ('Draw them in pencil.', 'a pencil drawing'), ('Make it a cartoon.', 'a cartoon'),
    ('Make them sing.', 'singing'), ('Add snow falling in front of the face.', 'snow'),
    ('Make a turntable animation of the head.', 'a turntable animation'), ('Set the mood to Wednesday.', 'that'),
    ('Make the eyes louder.', 'that'), ('Fold the head in half.', 'that'), ('Divide the nose by zero.', 'that'),
    ('Give the camera a hug.', 'that'), ('Whisper the skin tone.', 'that'), ('Make the jaw smell of rain.', 'that'),
    ('Schedule the head for Friday.', 'that'), ('Add a dog next to them.', 'a dog'),
    ('Put a cup of coffee in the picture.', 'a cup of coffee'), ('Give them wings.', 'wings'),
    ('Add a full body in a walking pose.', 'a full body'), ('Make them laugh out loud.', 'laughing'),
    ('Have them stick out the tongue.', 'sticking out the tongue'), ('Tie the hair back.', 'tying the hair'),
    ('Make the hair wet.', 'wet hair'), ('Let the wind blow through the hair.', 'wind'),
    ('Write their name on the forehead.', 'writing on the forehead'), ('Send the result to my phone.', 'sending the result'),
    ('Make the cheeks taste salty.', 'that'), ('Compile the face.', 'that'),
)
IMPOSSIBLE_TEMPLATES_2 = (
    'Add {x}.', 'Give them {x}.', 'Put {x} on them.', 'They need {x}.', 'Please add {x}.', 'Could you give them {x}?',
    'I want {x} on this character.', 'Now {x} as well.', 'Can they have {x}?', 'How about {x}?', '{X}, please.',
    'This character should have {x}.', 'Let us add {x}.', 'I would like {x} too.')
# "Give them X and Y": a list of noun phrases as one request
GIVE_FRAMES = ('Give them {list}.', 'I want {list}.', 'They should have {list}.', '{List}, please.',
               'Could they have {list}?', 'This character needs {list}.', 'Can you give them {list}?',
               'Let us see them with {list}.', 'Make it {list}.', 'Add {list}.', 'I would like {list} on them.',
               'How about {list}?')
PART_SENTENCES = {                   # a part as its own sentence (joined by join_sentences_2)
    'hair_colour': ('Make the hair {c}.', 'Dye the hair {c}.', 'Give them {c} hair.', 'Colour the hair {c}.'),
    'iris_colour': ('Make the eyes {c}.', 'Give them {c} eyes.', 'Change the eye colour to {c}.'),
    'haircut': ('Give them {d}.', 'Change the hair to {d}.', 'Restyle the hair: {d}.'),
    'place': ('Put them {at}.', 'Place the head {at}.', 'Show them {at}.', 'Take the picture {at}.'),
    'shave': ('Shave the head.', 'Make them bald.', 'Take the hair off.', 'Remove all the hair.'),
}
PART_THING_WEIGHT = {'a beard': 3, 'a moustache': 6, 'stubble': 3, 'sideburns': 3, 'glasses': 2}   # by the thing named
PART_IMPOSSIBLE = ('Add {x}.', 'Give them {x}.')     # the impossible part as a sentence: imperative only, so that
#                                                    it joins cleanly ("..., then add a hat", "Please ..., and ... too")
IMPERATIVE = IMPERATIVE + ('Shave', 'Colour', 'Place', 'Show', 'Zoom', 'Pull', 'Come', 'Get', 'Frame', 'Crop', 'Step',
                           'Orbit', 'Swing', 'Shoot', 'Go', 'Try', 'Restyle', 'Swap', 'Lose', 'Spin', 'Darken',
                           'Lighten', 'Brighten', 'Warm', 'Cool', 'Smooth', 'Whiten', 'Dull', 'Bleach', 'Deepen',
                           'Clear', 'Expose', 'Powder', 'Push')


def join_sentences_2(parts, rng):
    """Two or three sentences as one instruction: join_sentences' four forms and four more."""
    k = rng.randrange(8)
    if k < 4 or any(not p.endswith('.') or ': ' in p for p in parts):
        return join_sentences(parts, rng)
    body = [lower_first(p[:-1]) for p in parts]
    if len(parts) == 2:
        return (f'{parts[0]} And {body[1]}.', f'{parts[0]} Then {body[1]}.', f'First {body[0]}. After that, {body[1]}.',
                f'Please {body[0]}, and {body[1]} too.')[k - 4]
    return (f'{parts[0]} {parts[1]} And {body[2]}.', f'{parts[0]} Then {body[1]}, and {body[2]}.',
            f'First {body[0]}. Then {body[1]}. Last, {body[2]}.', f'Please {body[0]}, {body[1]}, and {body[2]} too.')[k - 4]


def noun_list(items):
    """'a', 'a and b', 'a, b and c'."""
    items = list(items)
    return items[0] if len(items) == 1 else ', '.join(items[:-1]) + ' and ' + items[-1]


# ---- everyday words that map to a colour row (the system text's "# also:" lines; used only when the text holds them)
HAIR_COLOUR_ALSO = {'redhead': 'red', 'brunette': 'brown', 'fair-haired': 'blond', 'raven': 'jet black'}
IRIS_COLOUR_ALSO = {'sky-blue': 'blue', 'emerald': 'green', 'chocolate': 'dark brown'}
HAIR_ALSO_TEMPLATES = {
    'redhead': ('Make them a redhead.', 'They should be a redhead.', 'I want a redhead.', 'A redhead, please.',
                'Turn this character into a redhead.', 'Could they be a redhead?', 'This one should be a redhead.',
                'Can you make this head a redhead?'),
    'brunette': ('Make them a brunette.', 'They should be a brunette.', 'I want a brunette.', 'A brunette, please.',
                 'Turn this character into a brunette.', 'Could they be a brunette?', 'This one should be a brunette.',
                 'Can you make this head a brunette?'),
    'fair-haired': ('Make them fair-haired.', 'They should be fair-haired.', 'I want them fair-haired.',
                    'A fair-haired character, please.', 'Could they be fair-haired?', 'This one should be fair-haired.',
                    'Can you make this head fair-haired?', 'Fair-haired, please.'),
    'raven': ('Give them raven hair.', 'Raven hair, please.', 'I want raven hair on this head.',
              'They should have raven hair.', 'Try raven hair.', 'How about raven hair?', 'Make the hair raven.',
              'Could you make their hair raven?'),
}
ALSO_SHARE = 0.15                    # the share of colour_word rows asked with such a word

# ---- the answer sentences: two or three fixed forms each (the model should say it the same way every time)
NOTES_NONE = (NOTE_NONE, 'There is no call for {t}, so this cannot be done with the available tools. Nothing was changed.',
              'The available tools have no call for {t}. Nothing was changed.')
NOTES_THAT = (NOTE_THAT, 'The available tools cannot do this. Nothing was changed.')
NOTES_PART = (NOTE_PART, 'Done, apart from {the}: there is no call for that, so it was left out.',
              'The rest is done. There is no call for {t}, so that part was not done.')
NOTES_LIMIT = (NOTE_LIMIT, '{arg} is already at its limit ({v}), so nothing was changed.')
NOTES_RETRY = (NOTE_RETRY, 'There is no "{q}" to choose from, so I used {d} instead.')
NOTES_NO_PLACE = (NOTE_NO_PLACE, 'No place like {p} exists here. Nothing was changed.')
NOTES_NO_STYLE = (NOTE_NO_STYLE, 'No hair style like {d} exists here. Nothing was changed.')
NOTES_NO_HAIR = ('The head has no hair already, so nothing was changed.',      # "shave it" on a head without hair
                 'There is no hair to take off: the head is already bald. Nothing was changed.')


def asked_the(x):
    """The thing asked, as the answer names it after "apart from": 'a monocle' -> 'the monocle'; other wordings
    stay as asked ('glasses', 'longer eyelashes')."""
    for a in ('a ', 'an '):
        if x.startswith(a):
            return 'the ' + x[len(a):]
    return x
