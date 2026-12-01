"""The hair and brows parts' authority side (R3b). chargen scene_server/prim. Pure: hashlib, json, os.

What the model gets (api.json rows; one slot per row):
  hair.grow_style(style, seed=0)                    place a stored style on the current face
  hair.set_colour(melanin, redness, grey_share=0)   the hair's colour; the brows follow it (a little darker)
  hair.remove()                                     no scalp hair
Brows are always built (the neutral start has them); their colour is the hair colour's (brow_colour), whether or not
the head has scalp hair.

THE LANES (one setting, $CHARGEN_HAIR_LANE):
  'own'             our own 10 styles only (hairlib.catalogue.BOX: 8 coil-generator styles, twists, braids). These
                    may go to rented machines.
  'all'  (default)  the 10 plus the 18 DiffLocks-derived styles (non-commercial research licence: the set and
                    anything trained on it are research-only, and its pictures stay off public pages). DiffLocks
                    data never goes into git; on a rented machine only once the licence guard's lane allows it.
The style list is mh_hair2/styles2.json's, in its order; a style's kind is its params.source.kind there.

THE SPECS (cache.with_keys adds 'part', 'up' and 'key'). Both parts are sent on every materialize, so "no hair" is a
spec (style None), never an absent part:
  hair   {'version', 'style': None | name, 'seed': int, 'colour': {'melanin', 'redness', 'grey_frac'}, 'lane'}
  brows  {'version', 'colour': {'melanin', 'redness', 'grey_frac'}, 'seed': 0}

THE DRAW (draw): a person's hair for a target, label-free: the style is uniform over the lane's styles with a share
NONE_SHARE of no hair; the colour is drawn from the skin tone's row of the colour table (COLOURS, SHARES) and nothing else: no label of the person. Every draw is a sha256 of (salt, seed, id, name), so one draw never
moves another.
"""
import hashlib
import json
import os

VERSION = 'hair_r3b_v1'
BROWS_VERSION = 'brows_r3b_v1'
LANE_ENV = 'CHARGEN_HAIR_LANE'
STORE_ENV = 'CHARGEN_HAIR_STORE'
LANES = ('own', 'all')
DEFAULT_LANE = 'all'      # R3b (the user's decision): DiffLocks hair is on. Every step of one run (the target
#                           draw, the refs' render, the stage, the episodes) must run with the same lane: the draw
#                           picks a person's style from the lane's list.
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STYLES_JSON = os.path.join(ROOT, 'mh_hair2', 'styles2.json')
OWN_KINDS = ('coil', 'p1')
GROW, COLOUR, REMOVE = 'hair.grow_style', 'hair.set_colour', 'hair.remove'
ROWS = (GROW, COLOUR, REMOVE)
RANGES = {'melanin': (0.3, 0.995), 'redness': (0.0, 1.0), 'grey_share': (0.0, 0.95)}      # api.json hair.set_colour
DEFAULT_COLOUR = {'melanin': 0.93, 'redness': 0.25, 'grey_share': 0.0}                    # a dark brown: the start's
SEED_MAX = 2 ** 31 - 1
FIND_KIND = 'hair_style'
NONE_SHARE = 0.06
GREY_P, GREY_RANGE = 0.12, (0.05, 0.6)
DRAW_SALT = 'r3b_hair_v2'
# 22 Nov (next draw): a loose tie of grey hair and no hair to the one age signal that is not a label, the wrinkle
# level of the person's own skin texture (Epic's attribute, read by the draw from skin_find's table): (odds of grey,
# its share range, odds of no hair). Without a level the draw is the 21 Nov one, value for value (its salt, its flat
# odds, braids among the styles): the people whose photos exist are drawn again from their seed at every read.
DRAW_SALT_V3 = 'r3b_hair_v3'
BY_WRINKLES = {'Low': (0.04, (0.05, 0.30), 0.03), 'Medium': (0.18, (0.05, 0.60), 0.07),
               'High': (0.45, (0.20, 0.95), 0.12)}
TONE_GROUP = {'T1_light': 'light', 'T2_medium': 'medium', 'T3_tan': 'tan', 'T4_deep': 'deep'}
# R3b colour table (widened on the coordinator's ruling): every skin tone gets real shares of black, dark brown,
# brown, light brown, blond and red; only the shares lean with the tone. name: (melanin range, redness range)
COLOURS = {'black': ([0.96, 0.995], [0.08, 0.18]), 'dark_brown': ([0.90, 0.96], [0.15, 0.30]),
           'brown': ([0.80, 0.90], [0.25, 0.40]), 'light_brown': ([0.65, 0.80], [0.30, 0.45]),
           'blond': ([0.35, 0.60], [0.30, 0.50]), 'red': ([0.60, 0.80], [0.65, 0.90])}
SHARES = {'light': {'black': 0.12, 'dark_brown': 0.20, 'brown': 0.25, 'light_brown': 0.15, 'blond': 0.20, 'red': 0.08},
          'medium': {'black': 0.25, 'dark_brown': 0.30, 'brown': 0.22, 'light_brown': 0.10, 'blond': 0.06, 'red': 0.07},
          'tan': {'black': 0.35, 'dark_brown': 0.30, 'brown': 0.18, 'light_brown': 0.08, 'blond': 0.04, 'red': 0.05},
          'deep': {'black': 0.45, 'dark_brown': 0.28, 'brown': 0.14, 'light_brown': 0.06, 'blond': 0.03, 'red': 0.04}}
assert all(abs(sum(v.values()) - 1.0) < 1e-9 for v in SHARES.values())
# The cropped styles read as a pale cap in blond or light brown on tan and deep skin (sheet v2): those two
# colours are not drawn for them there (the other colours share their weight). The model may still set any colour.
NO_LIGHT_STYLES, NO_LIGHT_TONES, LIGHT_COLOURS = ('buzz_straight', 'fade_straight'), ('tan', 'deep'), ('blond', 'light_brown')
# Draw v3 (the coordinator after the redness sheet: blond locs AND blond brows on deep skin). A person has a
# NATURAL colour, drawn with the skin tone from NATURAL (no blond or red on tan and deep skin, none to speak of on
# medium); the hair shows it, except in DYED_SHARE of the people, whose hair takes any of the six colours evenly.
# The brows stay natural: the server never makes them lighter than BROW_FLOOR of the skin tone (brows_spec), so dyed
# light hair on dark skin keeps dark brows, and most people's hair, brows and skin agree.
NATURAL = {'light': SHARES['light'],
           'medium': {'black': 0.30, 'dark_brown': 0.35, 'brown': 0.24, 'light_brown': 0.09, 'blond': 0.01, 'red': 0.01},
           'tan': {'black': 0.45, 'dark_brown': 0.37, 'brown': 0.18},
           'deep': {'black': 0.62, 'dark_brown': 0.30, 'brown': 0.08}}
DYED_SHARE = 0.06
BROW_FLOOR = {'medium': 0.80, 'tan': 0.90, 'deep': 0.95}      # melanin; light skin: none (blond brows are natural)
BROW_FLOOR_REDNESS = 0.22                                     # of a brow held at its floor (a dark brown)
TONE_SLOT = ('skin.set_tone', ())
COLOUR_BY_TONE = {g: {n: (p, COLOURS[n][0], COLOURS[n][1]) for n, p in row.items()} for g, row in SHARES.items()}
# Styles left out of every lane: short_straight_b's centre parting shows bare scalp on every head, and a
# stronger scalp shade (0.95) did not hide it.
DROPPED = ('short_straight_b',)
# Styles the DRAW no longer gives a person: braids show the bare-parting grid at full quality. The style stays
# in the catalogue, so the people of earlier draws still build and a model may still ask for it.
NOT_DRAWN = ('braids',)
# Draw v3 (profile and three-quarter renders on passing heads): these four hang in front of the face. In a
# profile long_wavy_b and bob_straight cover it from both sides, long_straight and long_wavy from one side, so the
# picture reads as hair with a nose. They stay styles the model can ask for; the draw v3 targets do not wear them.
NOT_DRAWN_V3 = NOT_DRAWN + ('long_wavy_b', 'bob_straight', 'long_straight', 'long_wavy')
_STYLES = {}


class HairRefused(ValueError):
    """A hair call or spec that cannot be built; the text names the call's own arguments only."""


def lane(env=None):
    """The lane this process serves: $CHARGEN_HAIR_LANE, DEFAULT_LANE when unset. Any other value is refused."""
    v = (os.environ if env is None else env).get(LANE_ENV) or DEFAULT_LANE
    if v not in LANES:
        raise HairRefused(f'${LANE_ENV} {v[:20]!r} is not one of {", ".join(LANES)}')
    return v


def style_kinds():
    """{style: kind} of styles2.json, in its order (read once)."""
    if 'kinds' not in _STYLES:
        with open(STYLES_JSON) as f:
            rows = json.load(f)['styles']
        _STYLES['kinds'] = {k: ((v.get('params') or {}).get('source') or {}).get('kind') for k, v in rows.items()}
    return dict(_STYLES['kinds'])


def styles(which=None):
    """The style names of a lane (default: this process's), in styles2.json's order."""
    which = lane() if which is None else which
    if which not in LANES:
        raise HairRefused(f'lane {str(which)[:20]!r} is not one of {", ".join(LANES)}')
    kinds = style_kinds()
    return tuple(k for k, kind in kinds.items() if (which == 'all' or kind in OWN_KINDS) and k not in DROPPED)


# What find(kind='hair_style') prints beside each name (R3b, 21 Nov: plain words, so a style asked for in plain words
# can be looked up; no label words). The short tight styles say how far the hair stands from the
# scalp, measured on one head's front render against the same head bald (laptop, studio light; hairlen/cat_sizes.json):
# fade_4c 1.0 cm on top / 0.4 cm at the sides, twa_4c 1.6 / 1.3, short_curly 2.4 / 1.6, short_4a 3.5 / 2.5,
# curly_3c_short 3.9 / 3.0 (then afro_4b 5.3 / 4.2). Each is rounded to the nearest half centimetre.
PLAIN = {
    'buzz_straight': 'a very short straight crop', 'short_straight': 'a short straight cut',
    'fade_straight': 'a straight fade with very short sides', 'mid_straight': 'ear-length straight hair',
    'bob_straight': 'a straight bob with a fringe', 'bob_straight_b': 'a straight bob without a fringe',
    'long_straight': 'very long straight hair', 'long_straight_b': 'long straight hair',
    'short_wavy': 'a short wavy cut', 'short_wavy_b': 'a short wavy cut with a longer top',
    'mid_wavy': 'ear-length wavy hair', 'lob_wavy': 'a wavy long bob', 'long_wavy': 'very long wavy hair',
    'long_wavy_b': 'long hair with a strong wave', 'long_wavy_c': 'long wavy hair with a centre parting',
    'short_curly': 'short loose curls, about 2.5 cm', 'mid_curly': 'ear-length loose curls',
    'curly_3c_short': 'short round curls, about 4 cm', 'curly_3c_medium': 'medium-length round curls',
    'curly_3b_long': 'long loose curls', 'twa_4c': 'a close coily crop, about 1.5 cm all round',
    'short_4a': 'short coils standing about 3.5 cm, a round shape',
    'fade_4c': 'a coily fade, about 1 cm on top with shorter sides', 'afro_4b': 'an afro',
    'puff_4a': 'an afro puff tied back on the crown',
    'twists': 'two-strand twists', 'braids': 'box braids',
}


def describe(name, row=None):
    """'<group>, <length>: <plain words>' of a style."""
    if row is None:
        with open(STYLES_JSON) as f:
            row = json.load(f)['styles'].get(name) or {}
    head = f'{row.get("group")}, {row.get("length")}'
    return f'{head}: {PLAIN[name]}' if name in PLAIN else head


def find(names, query):
    """find(kind='hair_style', query): the styles whose name or description holds every word of the query (case, '_'
    and '-' ignored), in the catalogue's order; all names when none does."""
    import re
    q = [w for w in re.split(r'[\s,;_\-]+', str(query or '').lower()) if w]
    with open(STYLES_JSON) as f:
        rows = json.load(f)['styles']
    names = list(names)
    text = {n: describe(n, rows.get(n) or {}) for n in names}
    hay = {n: (n.replace('_', ' ') + ' ' + text[n].replace('-', ' ')).lower() for n in names}
    hits = [n for n in names if all(w in hay[n] for w in q)] or names
    return [[n, text[n]] for n in hits]


def query_words(query):
    import re
    return [w for w in re.split(r'[\s,;_\-]+', str(query or '').lower()) if w]


# fit.4: measure.hair reads a photo's hair texture as one of two classes, and find(kind='hair_style',
# query=<that word>) lists the class's styles (every one: FIND_ROWS_HAIR in the proto server). A query of that one word
# lists by the style's group; any other query is read as before (so "loose curls" still finds the loose curls).
TEXTURE = {'straight': 'loose', 'wavy': 'loose', 'curly': 'tight', 'coily': 'tight'}
TEXTURE_WORDS = ('tight', 'loose')


def texture_rows(names, word):
    """The styles of one texture class (TEXTURE_WORDS), in the catalogue's order, as find() lists them."""
    with open(STYLES_JSON) as f:
        rows = json.load(f)['styles']
    return [[n, describe(n, rows.get(n) or {})] for n in names if TEXTURE.get((rows.get(n) or {}).get('group')) == word]


# fit.5: measure.hair reads tight hair's length too, as one of two read words; find(kind='hair_style',
# query=<read word>) lists the tight styles of that length. CROP: the tight styles cut close to the scalp (measured on
# one head's front render, PLAIN's note: at most 1.6 cm above the bald head; the next tight styles stand 2.4 cm or more).
CROP = ('fade_4c', 'twa_4c')
READ_WORDS = ('tight-crop', 'tight-longer', 'loose')


def read_class(name, row=None):
    """The read word of a style (READ_WORDS): loose for straight and wavy; tight-crop or tight-longer for curly and
    coily by CROP; None for a style without a texture group."""
    if row is None:
        with open(STYLES_JSON) as f:
            row = json.load(f)['styles'].get(name) or {}
    t = TEXTURE.get(row.get('group'))
    if t == 'tight':
        return 'tight-crop' if name in CROP else 'tight-longer'
    return t


def read_rows(names, word):
    """The styles of one read word (READ_WORDS), in the catalogue's order, as find() lists them."""
    with open(STYLES_JSON) as f:
        rows = json.load(f)['styles']
    return [[n, describe(n, rows.get(n) or {})] for n in names if read_class(n, rows.get(n) or {}) == word]


def matches(names, query):
    """find()'s rows without the fall-back: only the styles that hold every word of the query ([] when none does);
    a query of one texture word (TEXTURE_WORDS) lists that class's styles, and a read word (READ_WORDS: "tight-crop",
    "tight-longer"; '-' or a space) the tight styles of that length."""
    q = query_words(query)
    if not q:
        return find(names, '')
    if len(q) == 1 and q[0] in TEXTURE_WORDS:
        return texture_rows(list(names), q[0])
    if '-'.join(q) in READ_WORDS:
        return read_rows(list(names), '-'.join(q))
    hit = {n for n, _t in find(names, query)}
    with open(STYLES_JSON) as f:
        rows = json.load(f)['styles']
    names = list(names)
    hay = {n: (n.replace('_', ' ') + ' ' + describe(n, rows.get(n) or {}).replace('-', ' ')).lower() for n in names}
    return [[n, describe(n, rows.get(n) or {})] for n in names if n in hit and all(w in hay[n] for w in q)]


NOTHING = 'NOTHING FOUND'      # the first entry of a listing whose query matched no name (find never said so)
NEAR_CAP = 5


def nothing_found(kind, query, all_rows, hint=''):
    """The listing of a query that matched nothing (find kinds hair_style and hdri): one plain entry that says so, then
    up to NEAR_CAP entries that hold at least one word of the query or a word close to one (difflib, 0.8), best first.
    all_rows: the kind's whole listing [[name, text]]. hint: one more sentence (the HDRI classes)."""
    import difflib
    import re
    q = [w for w in query_words(query) if len(w) >= 3]          # 'a', 'of', 'in' are in every name

    def near_(w, toks):
        return any(w in x or (len(w) > 3 and difflib.SequenceMatcher(None, w, x).ratio() >= 0.8) for x in toks)
    scored = []
    for i, (n, t) in enumerate(all_rows):
        name = [w for w in re.split(r'[^a-z0-9]+', str(n).lower()) if w]
        text = [w for w in re.split(r'[^a-z0-9]+', str(t).split(' HDRI (')[0].lower()) if w]
        s = sum(2 if near_(w, name) else 1 if near_(w, text) else 0 for w in q)     # a word of the name counts double
        if s:
            scored.append((-s, i, [n, t]))
    near = [r for _s, _i, r in sorted(scored)[:NEAR_CAP]]
    shown = str(query).strip()[:60]
    if near:
        text = f'no {kind} name matches "{shown}". The nearest names follow; none of them is a match.'
    else:
        text = (f'no {kind} name matches "{shown}" and none is near it. cg.find(kind="{kind}") with no query lists '
                f'the first names.')
    return [[NOTHING, (text + (' ' + hint if hint else ''))[:200]]] + near


def _num(v, name, call):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v:
        raise HairRefused(f'{call}: {name} is not a number')
    lo, hi = RANGES[name]
    if not lo <= v <= hi:
        raise HairRefused(f'{call}: {name} {float(v)!r} is outside {lo:g}..{hi:g}')
    return float(v) + 0.0


def colour_of(kw, call=COLOUR):
    """{'melanin', 'redness', 'grey_frac'} (hairlib's colour keys) of a hair.set_colour slot (None: the default)."""
    kw = dict(DEFAULT_COLOUR, **(kw or {}))
    extra = sorted(set(kw) - set(DEFAULT_COLOUR))
    if extra:
        raise HairRefused(f'{call}: no argument {extra[0][:40]!r}')
    return {'melanin': _num(kw['melanin'], 'melanin', call), 'redness': _num(kw['redness'], 'redness', call),
            'grey_frac': _num(kw['grey_share'], 'grey_share', call)}


def brow_colour(colour, tone=None):
    """Brows from the hair colour (mhc_spec.brow_colour): a little darker, the same redness, grey later. tone (the
    document's skin tone name, or None): the brows are never lighter than BROW_FLOOR of its group (dyed
    light hair on dark skin keeps the natural dark brows)."""
    out = {'melanin': round(min(0.995, colour['melanin'] + 0.05), 4), 'redness': round(colour['redness'], 4),
           'grey_frac': round(0.75 * colour['grey_frac'], 4)}
    floor = BROW_FLOOR.get(TONE_GROUP.get(tone))
    if floor is not None and out['melanin'] < floor:
        out.update(melanin=floor, redness=round(min(out['redness'], BROW_FLOOR_REDNESS), 4))
    return out


def resolve(slots, which=None):
    """(style or None, seed, colour) of the document's hair slots ({(name, selector): kwargs})."""
    which = lane() if which is None else which
    g = slots.get((GROW, ()))
    style, seed = None, 0
    if g is not None and (REMOVE, ()) not in slots:
        style, seed = g.get('style'), g.get('seed', 0)
        if not isinstance(style, str) or style not in styles(which):
            raise HairRefused(f'{GROW}: no style {str(style)[:40]!r} on this server (find(kind="{FIND_KIND}") '
                              f'lists them)')
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= SEED_MAX:
            raise HairRefused(f'{GROW}: seed is an integer in 0..{SEED_MAX}')
    return style, seed, colour_of(slots.get((COLOUR, ())))


def hair_spec(slots, which=None):
    which = lane() if which is None else which
    style, seed, colour = resolve(slots, which)
    return {'version': VERSION, 'style': style, 'seed': int(seed), 'colour': colour, 'lane': which}


def brows_spec(slots, which=None):
    _style, _seed, colour = resolve(slots, which)
    tone = (slots.get(TONE_SLOT) or {}).get('tone')
    return {'version': BROWS_VERSION, 'colour': brow_colour(colour, tone if isinstance(tone, str) else None),
            'seed': 0}


def _colour_ok(v):
    return (isinstance(v, dict) and sorted(v) == ['grey_frac', 'melanin', 'redness'] and
            all(type(v[k]) is float and v[k] == v[k] for k in v) and
            RANGES['melanin'][0] <= v['melanin'] <= RANGES['melanin'][1] and 0.0 <= v['redness'] <= 1.0 and
            0.0 <= v['grey_frac'] <= 0.95)


# the worker's SPEC_FIELDS (worker.spec_problems)
SPEC_FIELDS = {
    'version': lambda v: v == VERSION,
    'style': lambda v: v is None or (isinstance(v, str) and v in style_kinds()),
    'seed': lambda v: isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= SEED_MAX,
    'colour': _colour_ok,
    'lane': lambda v: v in LANES,
}
BROWS_SPEC_FIELDS = {
    'version': lambda v: v == BROWS_VERSION,
    'colour': _colour_ok,
    'seed': lambda v: isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= SEED_MAX,
}


def spec_cross_problem(spec):
    """None, or the lane problem: a style outside the spec's own lane."""
    if spec['style'] is not None and spec['style'] not in styles(spec['lane']):
        return 'materialize: part hair: the style is not one of the spec\'s lane'
    return None


# ------------------------------------------------------------------------------------------------- the target draw
def _unit(*parts):
    h = hashlib.sha256('|'.join(str(p) for p in parts).encode('utf-8')).digest()
    return int.from_bytes(h[:8], 'big') / 2.0 ** 64


def draw(seed, person_id, tone, which=None, none_share=NONE_SHARE, wrinkles=None, style_weights=None,
         none_scale=1.0, natural=False):
    """A target's hair: {'style': name | None, 'seed', 'colour': {'melanin', 'redness', 'grey_share'}, 'colour_name'}.
    Label-free: the style is uniform over the lane's styles (no hair at none_share); the colour's table row is the
    skin tone's. tone: a skin tone name (T1_light .. T4_deep). wrinkles: the wrinkle level of the person's skin
    texture ('Low' | 'Medium' | 'High'; BY_WRINKLES) or None. style_weights (R3b draw v3): {style: weight}; the
    style is then drawn at these weights (a style with no weight counts 1.0, weight 0 is never drawn) instead of
    uniformly; none_scale multiplies the no-hair share."""
    which = lane() if which is None else which
    grey_p, grey_range = GREY_P, GREY_RANGE
    if wrinkles is not None:
        if wrinkles not in BY_WRINKLES:
            raise HairRefused(f'draw: wrinkles {str(wrinkles)[:40]!r} is not one of {", ".join(BY_WRINKLES)}')
        grey_p, grey_range, none_share = BY_WRINKLES[wrinkles]
    names = styles(which) if wrinkles is None else [n for n in styles(which)
                                                    if n not in (NOT_DRAWN_V3 if natural else NOT_DRAWN)]
    if tone not in TONE_GROUP:
        raise HairRefused(f'draw: tone {str(tone)[:40]!r} is not one of {", ".join(TONE_GROUP)}')
    key = (DRAW_SALT if wrinkles is None else DRAW_SALT_V3, int(seed), str(person_id))
    style = None
    if _unit(*key, 'none') >= none_share * float(none_scale):
        if style_weights is None:
            style = names[min(int(_unit(*key, 'style') * len(names)), len(names) - 1)]
        else:
            ws = [max(0.0, float(style_weights.get(n, 1.0))) for n in names]
            if not sum(ws) > 0.0:
                raise HairRefused('draw: the style weights leave no style')
            u, acc = _unit(*key, 'style') * sum(ws), 0.0
            for style, w in zip(names, ws):
                acc += w
                if w > 0.0 and u < acc:
                    break
            else:
                style = [n for n, w in zip(names, ws) if w > 0.0][-1]
    table = COLOUR_BY_TONE[TONE_GROUP[tone]]
    dyed = None
    if natural:                                               # draw v3: the natural colour, or (rarely) a dyed one
        dyed = _unit(*key, 'dyed') < DYED_SHARE
        table = {n: (1.0 if dyed else NATURAL[TONE_GROUP[tone]].get(n, 0.0), m, r) for n, (m, r) in COLOURS.items()}
        table = {n: v for n, v in table.items() if v[0] > 0.0}
    if style in NO_LIGHT_STYLES and TONE_GROUP[tone] in NO_LIGHT_TONES:      # a colour-by-style exclusion
        table = {n: v for n, v in table.items() if n not in LIGHT_COLOURS}
    total = sum(p for p, _m, _r in table.values())
    u, acc, cname = _unit(*key, 'colour') * total, 0.0, None
    for cname, (p, _m, _r) in table.items():
        acc += p
        if u < acc:
            break
    _p, mel, red = table[cname]
    colour = {'melanin': round(mel[0] + (mel[1] - mel[0]) * _unit(*key, 'melanin'), 4),
              'redness': round(red[0] + (red[1] - red[0]) * _unit(*key, 'redness'), 4), 'grey_share': 0.0}
    if _unit(*key, 'grey') < grey_p:
        colour['grey_share'] = round(grey_range[0] + (grey_range[1] - grey_range[0]) * _unit(*key, 'grey_share'), 4)
    out = {'style': style, 'seed': 1 + int(_unit(*key, 'seed') * 999), 'colour': colour, 'colour_name': cname}
    return out if dyed is None else dict(out, dyed=bool(dyed))


def draw_calls(d):
    """A draw as document calls, (name, kwargs): the style (or hair.remove), then the colour."""
    first = (GROW, {'style': d['style'], 'seed': int(d['seed'])}) if d['style'] is not None else (REMOVE, {})
    return [first, (COLOUR, dict(d['colour']))]
