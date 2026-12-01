"""Catalogue names of the prototype scene server (P12: catalogue membership).

api.json gives these arguments a catalogue, not a list: hair styles, face presets, makeup and top colours, HDRIs and
expression controls. The real server checks membership against its asset store. The prototype checks it against the
lists below: the stored names copied from the generator's tables (mh_character/mhc_spec.py's style table and
COILY_STYLES; mh_makeup/mh_looks.py PALETTE and SKIN_RULES; mh_garment/mh_tops.py PALETTE, 11 Nov 2026), the names the
shipped skills and api.json defaults use, and the ids the synthetic world's find() returns. Presets, HDRIs and
expression controls have no names in the design folder, so the prototype uses stand-in ids for them.

v3.3 (REVIEW1 must-fix 5): **replace, not union.** For every kind a backend catalogues
(sim.catalogue(kind) answers anything but None), that answer IS the kind's catalogue: the stand-ins in BASE, the
skills' names, the api.json defaults and the find() ids are not added, so a stand-in id is refused at call time instead
of failing later in Blender. Kinds the backend does not catalogue (no catalogue() method, or it answers None) keep the
union above, unchanged; today's synthetic worlds define no catalogue(), so the prototype behaves as before.
An empty answer ([] or an empty generator) is an empty catalogue, not "no catalogue" (v3.3 fix round, VERIFY1 C1): every
name of that kind is refused, the stand-ins never come back, and backend_problems() reports the kind as empty.
backend_problems() is the self-test a real backend runs before it serves an episode: empty catalogues, find() ids,
skill names and api.json defaults outside its catalogue, and catalogue ids that resolve to no file.

v3.4 (VERIFY2, the coordinator's ruling): a kind served by find() without catalogue() takes EVERY id
that find(kind, '') returns. build() used to keep only the first 64, so a find-only kind with more ids (hdri offers
530) refused the rest at call time.
"""
import os
import re

HAIR_STYLES = [
    'buzz_straight', 'short_straight', 'short_straight_b', 'fade_straight', 'short_wavy', 'short_wavy_b', 'short_curly',
    'curly_3c_short', 'fade_4c', 'twa_4c', 'short_4a', 'mid_straight', 'bob_straight', 'bob_straight_b',
    'long_straight', 'long_straight_b', 'mid_wavy', 'lob_wavy', 'long_wavy', 'long_wavy_b', 'long_wavy_c', 'mid_curly',
    'curly_3c_medium', 'curly_3b_long', 'afro_4b', 'puff_4a', 'twists', 'braids']                      # 28 stored
MAKEUP_COLOURS = [
    'blush_peach', 'blush_rose', 'blush_bold', 'highlight', 'lip_rose', 'lip_red', 'lip_red_dark', 'lip_berry',
    'lip_glam', 'lip_glam_dark', 'shadow_champagne', 'shadow_brown', 'shadow_charcoal', 'shadow_black', 'shadow_gold',
    'shadow_plum', 'liner_black', 'liner_brown',                                                       # PALETTE
    'skin', 'concealer', 'contour', 'bronzer', 'shadow_taupe', 'shadow_skin_light', 'lip_nude']        # skin-relative
TOP_COLOURS = [
    'white', 'off_white', 'heather_grey', 'light_grey', 'charcoal', 'black', 'navy', 'denim', 'olive', 'forest',
    'burgundy', 'rust', 'mustard', 'sand', 'brown', 'dusty_pink', 'sky', 'teal']
PRESETS = [f'pr{i:04d}' for i in range(1, 29)]                 # stand-in ids: 28 presets (Bo excluded)
HDRIS = [f'hdri_{i:03d}' for i in range(1, 745)]               # stand-in ids: 744 pooled HDRIs
EXPRESSION_CONTROLS = [f'ctrl_{i:03d}' for i in range(1, 252)]  # stand-in ids: 251 CTRL_expressions names

# argument -> catalogue kind (the find() kind where there is one)
ARG_KIND = {
    ('face.mix_region', 'preset'): 'preset',
    ('hair.grow_style', 'style'): 'hair_style',
    ('makeup.set_blush', 'colour'): 'makeup_colour',
    ('makeup.set_eyeshadow', 'colour'): 'makeup_colour',
    ('makeup.set_lips', 'colour'): 'makeup_colour',
    ('makeup.set_lip_liner', 'colour'): 'makeup_colour',
    ('top.set_colour', 'name'): 'top_colour',
    ('expr.set_control', 'name'): 'expression_control',
    ('env.set_hdri', 'hdri_id'): 'hdri',
}
BASE = {'hair_style': HAIR_STYLES, 'makeup_colour': MAKEUP_COLOURS, 'top_colour': TOP_COLOURS, 'preset': PRESETS,
        'hdri': HDRIS, 'expression_control': EXPRESSION_CONTROLS}
NO_FIND = frozenset({'expression_control'})    # find() has no kind for raw rig controls (server.FIND_KINDS)


def _skill_names():
    """Catalogue names the shipped skills pass (so every shipped skill runs)."""
    out = {}
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'chargen', 'skills')
    pat = re.compile(r'(\w+)\.(\w+)\((?:[^()]*?)\b(colour|style|name|preset|hdri_id)="([A-Za-z0-9_]+)"')
    try:
        files = sorted(f for f in os.listdir(d) if f.endswith('.py'))
    except OSError:
        return out
    for f in files:
        with open(os.path.join(d, f)) as fh:
            for m in pat.finditer(fh.read()):
                kind = ARG_KIND.get((f'{m.group(1)}.{m.group(2)}', m.group(3)))
                if kind:
                    out.setdefault(kind, set()).add(m.group(4))
    return out


def backend_catalogue(sim, kind):
    """The backend's own names for one kind as a frozenset of strings, or None when it does not catalogue the kind
    (no catalogue() method, or it answers None). Any other answer is the whole catalogue of the kind, even an empty
    one: [] or an empty generator gives frozenset(), so every name of the kind is refused (v3.3 fix round, VERIFY1
    C1: an empty answer used to fall back to the stand-ins). An error in the backend's catalogue() is not caught:
    falling back to the stand-ins would bring back the ids this rule exists to refuse."""
    own = getattr(sim, 'catalogue', None)
    if not callable(own):
        return None
    ans = own(kind)
    if ans is None:
        return None
    return frozenset(x for x in ans if isinstance(x, str))


def build(lang, sim=None):
    """{kind: frozenset of names} for one server. A kind the backend catalogues (backend_catalogue) gets exactly the
    backend's names (v3.3: replace, not union). Every other kind gets the base lists, api.json defaults, the skills'
    names and the world's find() ids, as before v3.3, with every find() id (v3.4: no 64-id cap)."""
    skills = _skill_names()
    cat = {}
    for (call, arg), kind in ARG_KIND.items():
        names = set(cat.get(kind, ())) | set(BASE.get(kind, ())) | skills.get(kind, set())
        d = lang.prims.get(call, {}).get(arg, {}).get('default')
        if isinstance(d, str) and d != 'auto':
            names.add(d)
        cat[kind] = names
    for kind in list(cat):
        own = backend_catalogue(sim, kind)
        if own is not None:
            cat[kind] = set(own)
            continue
        find = getattr(sim, 'find', None)
        if callable(find):
            try:
                cat[kind] |= {x[0] for x in (find(kind, '') or []) if x and isinstance(x[0], str)}
            except Exception:
                pass
    return {k: frozenset(v) for k, v in cat.items()}


def backend_problems(lang, sim, cat=None):
    """Self-test for a real backend (v3.3, REVIEW1 must-fix 5): the names that would pass the call-time check and
    then fail in Blender, or that a shipped skill or an omitted argument would send and the server would refuse.
    For every kind the backend catalogues:
    - an empty catalogue (v3.3 fix round, VERIFY1 C1): "{kind}: the backend catalogue is empty";
    - find() ids that are not in the catalogue (all of them, not only the first 64);
    - skill names and api.json string defaults (not 'auto') that are not in it;
    - with sim.resolve(kind, name) -> path: catalogue ids whose path does not exist. Only the kinds in
      sim.file_kinds are checked when the backend gives that attribute (palette colours and rig controls are not
      files); otherwise every catalogued kind is.
    Returns a sorted list of one-line problems; [] means clean. Pure Python: no I/O beyond os.path.exists."""
    cat = build(lang, sim) if cat is None else cat
    skills = _skill_names()
    find = getattr(sim, 'find', None)
    resolve = getattr(sim, 'resolve', None)
    file_kinds = getattr(sim, 'file_kinds', None)
    out = []
    for kind in sorted(set(ARG_KIND.values())):
        own = backend_catalogue(sim, kind)
        if own is None:
            continue
        if not own:
            out.append(f'{kind}: the backend catalogue is empty')
        names = cat.get(kind, frozenset())
        if callable(find) and kind not in NO_FIND:
            try:
                found = [x[0] for x in (find(kind, '') or []) if x and isinstance(x[0], str)]
            except Exception as e:
                out.append(f'{kind}: find() raised {type(e).__name__}: {str(e)[:120]}')
                found = []
            out += [f'{kind}: find() id {x!r} is not in the backend catalogue' for x in found if x not in names]
        out += [f'{kind}: skill name {x!r} is not in the backend catalogue' for x in sorted(skills.get(kind, ()))
                if x not in names]
        for (call, arg), k in ARG_KIND.items():
            d = lang.prims.get(call, {}).get(arg, {}).get('default')
            if k == kind and isinstance(d, str) and d != 'auto' and d not in names:
                out.append(f'{kind}: {call} {arg} default {d!r} is not in the backend catalogue')
        if callable(resolve) and (file_kinds is None or kind in file_kinds):
            for x in sorted(names):
                p = resolve(kind, x)
                if not isinstance(p, str) or not p or not os.path.exists(p):
                    out.append(f'{kind}: {x!r} resolves to no file ({str(p)[:160]!r})')
    return sorted(out)
