"""find('skin') and catalogue('skin') for the real server (P6). chargen scene_server/prim.

Q3: the agent sees only fields whose source is Epic's own metadata or a pixel measurement made by skin_labels.py's
code; never a Claude read, never a U9-quarantined value, never a label of a face. The table is built at
run time from the library (D:, or the box bundle) and never committed. Plain Python (json, hashlib); no bpy.

The fields, each with its source:
  wrinkles     Epic's texture attribute 'Face Wrinkles' (its names, e.g. Low / Medium / High):
               <skins>/labels/epic_texture_attributes.json, the copy skin_labels.py keeps of the MetaHumanCharacter
               plugin's texture_attributes.json; position i of each list is face texture index i (skin_labels.py's
               docstring cites FMetaHumanFaceTextureAttributeMap::Filter)
  stubble      Epic's 'Face Stubble' (e.g. None / Low / Medium / High), the same file
  marks        Epic's 'Face Marks' (e.g. Low / Medium / High), the same file
  wrinkle_abs  skin_labels.py's wrinkle_measures on the index's normal map (band-pass energy in the forehead, eye
               corner, under-eye and nasolabial boxes, x 1000): <skins>/skin_labels.json indices[i].measures
  beard_tex    skin_labels.py's beard_measures on the lightest tone set's base colour (ln of the beard zone's fine-
               texture energy over the upper cheek's), the same place
Never read: skin_labels.json's label fields (Q3: only the fields above are read, by name), tone_set, sources, u, v,
and the header's free text. Both files are pinned by sha256 (a re-run of skin_labels.py re-pins in a commit), and the
per-index Epic values that skin_labels.json repeats must equal Epic's file (fail closed).

find(table, query): up to 8 [name, text]. The query's words name attributes (ATTR_WORDS) and levels (LEVEL_WORDS); a
whole number 0-152 names an index. Indices whose Epic levels match every named (attribute, level) come first, then
the rest; within each group, by the first named attribute's measure (wrinkle_abs for wrinkles, beard_tex for
stubble; marks has none, so its Epic level), high first unless the level named is the attribute's lowest; ties by
index. With no attribute named: index order. A named index comes first of all.
"""
import hashlib
import json
import math
import os
import re

VERSION = 'skin_find_v2'
EPIC_FILE = os.path.join('labels', 'epic_texture_attributes.json')
LABELS_FILE = 'skin_labels.json'
EPIC_SHA256 = '247a65fed4784e2c78f7efd693dea99d575726b4e5415892c612716efdbdebea'      # 15 Nov 2026
LABELS_SHA256 = '378d61eb21ef2f9a807e013dcbc4761707ce8b0417336d229c89cf086ce017bb'    # skin_labels_v1, 10 Nov 2026
N_INDEX = 153
NAME = 'skin_{:03d}'
ATTRS = (('wrinkles', 'Face Wrinkles', 'wrinkle_abs'), ('stubble', 'Face Stubble', 'beard_tex'),
         ('marks', 'Face Marks', None))
MEASURES = ('wrinkle_abs', 'beard_tex')
ATTR_WORDS = {'wrinkles': ('wrinkle', 'wrinkles', 'wrinkled', 'wrinkly', 'lines', 'lined'),
              'stubble': ('stubble', 'stubbly', 'beard', 'shaven', 'shaved', 'unshaven'),
              'marks': ('mark', 'marks', 'marked', 'freckles', 'freckled', 'spots', 'spotted', 'moles')}
LEVEL_WORDS = {'lowest': ('none', 'no', 'clean', 'smooth', 'without'), 'low': ('low', 'light', 'few', 'slight'),
               'medium': ('medium', 'moderate', 'some'), 'high': ('high', 'heavy', 'many', 'deep', 'strong')}


class SkinFindError(RuntimeError):
    """The find table cannot be built (missing or changed files, or a failed check): find('skin') fails closed."""


def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load_table(skins, sha_fn=None, pins=(EPIC_SHA256, LABELS_SHA256)):
    """The find table: a tuple of N_INDEX dicts {index, wrinkles, stubble, marks, wrinkle_abs, beard_tex} (plus each
    Epic level's position, '<attr>_level'). Raises SkinFindError on a missing file, a sha256 other than the pins, or
    any failed check."""
    sha_fn = sha_fn or _sha
    paths = (os.path.join(skins, EPIC_FILE), os.path.join(skins, LABELS_FILE))
    for p, pin, what in zip(paths, pins, ("Epic's attribute file", 'skin_labels.json')):
        if not os.path.isfile(p):
            raise SkinFindError(f'find skin: {what} is missing')
        if sha_fn(p) != pin:
            raise SkinFindError(f'find skin: {what} is not the pinned file (sha256)')
    with open(paths[0]) as f:
        epic = json.load(f)
    with open(paths[1]) as f:
        lab = json.load(f)
    att = epic.get('attributes') if isinstance(epic, dict) else None
    if not isinstance(att, dict):
        raise SkinFindError("find skin: Epic's attribute file has no attributes")
    levels = {}
    for field, key, _ in ATTRS:
        a = att.get(key)
        ok = isinstance(a, dict) and isinstance(a.get('names'), list) and isinstance(a.get('values'), list)
        ok = ok and all(isinstance(n, str) and 0 < len(n) <= 16 for n in a['names']) and len(a['values']) == N_INDEX
        ok = ok and all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v < len(a['names'])
                        for v in a['values'])
        if not ok:
            raise SkinFindError(f"find skin: Epic's {key!r} is not {N_INDEX} positions into its names")
        levels[field] = a
    ix = lab.get('indices') if isinstance(lab, dict) else None
    if not isinstance(ix, dict) or sorted(ix, key=lambda k: int(k) if k.isdigit() else -1) != \
            [str(i) for i in range(N_INDEX)]:
        raise SkinFindError(f'find skin: skin_labels.json does not list the indices 0-{N_INDEX - 1}')
    rows = []
    for i in range(N_INDEX):
        r = ix[str(i)]
        if not isinstance(r, dict) or r.get('index') != i or r.get('finished') is not True:
            raise SkinFindError(f'find skin: skin_labels.json index {i} is not a finished index')
        m = r.get('measures')
        if not isinstance(m, dict):
            raise SkinFindError(f'find skin: skin_labels.json index {i} has no measures')
        row = {'index': i}
        for k in MEASURES:
            v = m.get(k)
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
                raise SkinFindError(f'find skin: index {i} has no finite {k}')
            row[k] = float(v)
        ep = r.get('epic')
        for field, key, _ in ATTRS:
            a = levels[field]
            v = a['values'][i]
            e = ep.get(key) if isinstance(ep, dict) else None
            if not isinstance(e, dict) or e.get('value') != v or e.get('name') != a['names'][v]:
                raise SkinFindError(f"find skin: skin_labels.json's {key} of index {i} is not Epic's")
            row[field] = a['names'][v]
            row[f'{field}_level'] = v
        rows.append(row)
    return tuple(rows)


def describe(row):
    """The text find() shows for one index (Epic's levels, then the two measures)."""
    return (f"index {row['index']}: wrinkles {row['wrinkles']}, stubble {row['stubble']}, marks {row['marks']} "
            f"(Epic's attributes); measured wrinkle_abs {row['wrinkle_abs']:.0f}, beard_tex {row['beard_tex']:.2f}")


def _level_of(field, word_level, table):
    """The Epic level position a level word names for one attribute (None: the word does not name one)."""
    names = sorted({(r[f'{field}_level'], r[field]) for r in table})
    if word_level == 'lowest':
        return names[0][0]
    for pos, n in names:
        if n.lower() == word_level:
            return pos
    return None


def _clause(words, table):
    """(attributes, level word, wanted {attribute: Epic level}) that one clause's words name."""
    attrs = [f for f, _, _ in ATTRS if any(w in ATTR_WORDS[f] for w in words)]
    if 'clean' in words or 'shaven' in words or 'shaved' in words:
        attrs = attrs + (['stubble'] if 'stubble' not in attrs else [])
    if 'smooth' in words and 'wrinkles' not in attrs:
        attrs.append('wrinkles')
    level = next((lv for lv, ws in LEVEL_WORDS.items() if any(w in ws for w in words)), None)
    if 'unshaven' in words and level is None:
        level = 'high'
    want = {f: _level_of(f, level, table) for f in attrs} if level else {}
    return attrs, level, {f: v for f, v in want.items() if v is not None}


def _pairs(words, table):
    """A query with a level for each attribute ("low wrinkles no stubble medium marks"): {attribute: Epic level},
    each attribute word taking the level word before it (or after it, when the query starts with an attribute);
    None unless the query names two or more levels."""
    lv = lambda w: next((k for k, ws in LEVEL_WORDS.items() if w in ws), None)           # noqa: E731
    at = lambda w: next((f for f, _, _ in ATTRS if w in ATTR_WORDS[f]), None)            # noqa: E731
    if sum(1 for w in words if lv(w)) < 2:
        return None
    first = next((w for w in words if lv(w) or at(w)), None)
    out, last = {}, None
    for w in (words if lv(first) else words[::-1]):   # "low wrinkles ..." reads forward, "wrinkles low ..." backward
        if lv(w):
            last = lv(w)
        elif at(w):
            if last is not None and at(w) not in out:
                out[at(w)] = last
            last = None
    return out or None


LIST_ALL = 48
HEAD_NAME = 'skin'
HEAD = ("{n} indices have wrinkles {w}, stubble {s}, marks {m} (Epic's attributes); each row: its measured "
        "wrinkle_abs and beard_tex")


def describe_short(row):
    """A row of a whole-group listing: the index and the two measures (the head line has the levels)."""
    return f"index {row['index']}: wrinkle_abs {row['wrinkle_abs']:.0f}, beard_tex {row['beard_tex']:.2f}"


def find(table, query, n=8):
    """Up to n [name, text] for a query (the module docstring's rule). 22 Nov 2026 (R3b): a query that names two or
    more levels gives each attribute its own ("low wrinkles no stubble medium marks": the find call takes no commas):
    an index matches when it has every named level; the order within a group is by the first attribute named, as
    before. A query with one level, or none, reads as it always did."""
    words = [w for w in re.split(r'[^a-z0-9]+', str(query).lower()) if w]
    named = [int(w) for w in words if w.isdigit() and int(w) < N_INDEX]
    pairs = _pairs(words, table)
    if pairs:
        attrs = [f for f in dict.fromkeys(a for w in words for a, _, _ in ATTRS if w in ATTR_WORDS[a]) if f in pairs]
        level = pairs[attrs[0]]
        want = {f: _level_of(f, pairs[f], table) for f in attrs}
        want = {f: v for f, v in want.items() if v is not None}
    else:
        attrs, level, want = _clause(words, table)

    if pairs and len(want) >= 2:
        # 22 Nov 2026 (R3b, after the second rehearsal): a query that names two or more levels lists EVERY index with
        # all of them (up to LIST_ALL). With 8, an index of a large group (43, 15 and 11 share their three levels)
        # was often not listed, and a build then took the first listed one: 18 of 90 builds ended on index 35 or 57
        # whatever the photo showed.
        n = max(n, min(LIST_ALL, sum(1 for r in table if all(r[f'{f}_level'] == v for f, v in want.items()))))

    def key(r):
        first = 0 if r['index'] in named else 1
        match = 0 if all(r[f'{f}_level'] == v for f, v in want.items()) else 1
        if not attrs:
            return (first, match, 0.0, r['index'])
        f = attrs[0]
        meas = dict((a, m) for a, _, m in ATTRS)[f]
        x = r[meas] if meas else float(r[f'{f}_level'])
        lowest = level == 'lowest' or want.get(f) == min(q[f'{f}_level'] for q in table)
        return (first, match, x if lowest else -x, r['index'])
    rows = sorted(table, key=key)[:n]
    if n > 8:
        # the whole group: one head line with the three levels every row has, then a short row per index (a cell's
        # output is cut at 4,000 characters; 43 full rows are 5,166)
        r0 = rows[0]
        return [[HEAD_NAME, HEAD.format(n=len(rows), w=r0['wrinkles'], s=r0['stubble'], m=r0['marks'])]] + \
            [[NAME.format(r['index']), describe_short(r)] for r in rows]
    return [[NAME.format(r['index']), describe(r)] for r in rows]


def catalogue(table):
    """Every skin name, in index order."""
    return [NAME.format(r['index']) for r in table]
