"""The HDRI catalogue of the ENVIRONMENT axis: every Poly Haven HDRI assigned to one environment class by rules on Poly
Haven's OWN metadata (category path, categories, attributes, tags, the id's words). chargen mh_env, 2026-11-11.

  python3 -I mh_env/env_catalogue.py <hdris.json from api.polyhaven.com/assets?t=hdris> <out catalogue.json>
          [--local <folder of <id>_4k.hdr files>]

Plain Python (no bpy, no network). No HDRI is labelled by looking at it: a class is the first rule that matches the
listing's text, and an exclusion is a keyword in the listing's text. The rules are the tables below; change them
there, rebuild, and the catalogue records the rule version and the listing's hash.

Classes (CLASSES): studio, office, home, cafe_shop, public_indoor, street, park_nature, beach_mountain, night.
  * place class: the first CATEGORY_RULES prefix of Poly Haven's 'category' path ('Interiors/Residential/Bedrooms').
  * night: an OUTDOOR HDRI (attributes.environment, else the categories) that Poly Haven marks night (time_of_day
    'night' or the category 'night'). An indoor HDRI marked night keeps its place class and gets flag 'night_indoor'.
  * excluded: a whole Poly Haven category (EXCLUDE_CATEGORY: abandoned, industrial, pure skies), a category leaf
    (EXCLUDE_LEAF), 'nsfw' in the listing, an asset of a Vault that is not released (RELEASED_VAULTS), or words
    (EXCLUDE_WORDS) with TWO SIGNALS: found in at least two of the tags, the id's words and Poly Haven's own
    description (v1 took one word anywhere and removed about 25 ordinary places: review 1), unless
    DESCRIPTION_ALLOW lists the id (Poly Haven's description names an ordinary place; the word is incidental).
    Kept in the catalogue with the reason, never drawn.
  * soft flags (SOFT_FLAGS): kept and counted, out of the default pool (coloured gel light, seasonal or themed sets,
    medical rooms); environment_draw(..., allow_flags=...) lets them in.
  * every entry records Poly Haven's files_hash, img_version, date_published and vault (provenance for records).
"""
import hashlib
import json
import os
import re
import statistics
import sys
from collections import Counter

RULES_VERSION = 'env_catalogue v3 (2026-11-11, fix2: six more ordinary places allowed by description)'
CLASSES = ('studio', 'office', 'home', 'cafe_shop', 'public_indoor', 'street', 'park_nature', 'beach_mountain', 'night')
INDOOR_CLASSES = ('studio', 'office', 'home', 'cafe_shop', 'public_indoor')
OUTDOOR_CLASSES = ('street', 'park_nature', 'beach_mountain', 'night')

# Poly Haven category path prefix -> place class. First match wins, so the more specific prefixes come first.
CATEGORY_RULES = (
    ('Studio/Photo Studios', 'studio'),
    ('Interiors/Retail & Commercial/Offices', 'office'),
    ('Interiors/Residential', 'home'),
    ('Interiors/Dining & Hospitality', 'cafe_shop'),
    ('Interiors/Retail & Commercial/Shops & Stores', 'cafe_shop'),
    ('Interiors/Retail & Commercial/Malls & Markets', 'cafe_shop'),
    ('Interiors/Retail & Commercial/Canteens & Cafeterias', 'cafe_shop'),
    ('Interiors/Retail & Commercial', 'public_indoor'),
    ('Interiors/Cultural & Civic', 'public_indoor'),
    ('Interiors/Halls & Venues', 'public_indoor'),
    ('Interiors/Religious', 'public_indoor'),
    ('Interiors/Sports & Recreation', 'public_indoor'),
    ('Interiors/Workshops & Garages', 'public_indoor'),
    ('Interiors', 'public_indoor'),
    ('Coast & Water/Harbours & Piers/Promenades & Seafronts', 'street'),
    ('Coast & Water/Harbours & Piers/Working Harbours', 'street'),
    ('Streets & Town', 'street'),
    ('Coast & Water/Beaches', 'beach_mountain'),
    ('Coast & Water/Cliffs & Headlands', 'beach_mountain'),
    ('Coast & Water/Rocky Coast', 'beach_mountain'),
    ('Coast & Water/Harbours & Piers', 'beach_mountain'),
    ('Mountains & Hills', 'beach_mountain'),
    ('Coast & Water/Rivers & Lakes', 'park_nature'),
    ('Coast & Water', 'park_nature'),
    ('Parks & Gardens', 'park_nature'),
    ('Forest & Woodland', 'park_nature'),
    ('Fields & Countryside', 'park_nature'),
    ('Desert & Arid', 'park_nature'),
)
# Excluded: places that look unlike an everyday portrait backdrop (the task's examples: abandoned, construction,
# industrial), and backgrounds that are not a place at all (pure skies: no ground below the horizon).
EXCLUDE_CATEGORY = ('Abandoned & Ruins', 'Industrial', 'Pure Skies')
EXCLUDE_LEAF = ('Grottos & Caves', 'Mine Dumps & Tailings', 'Quarries', 'Race Tracks', 'Underground Garages',
                'Parking Garages', 'Cemeteries', 'Crypts & Cloisters', 'Industrial Workshops',
                'Agricultural & Farm Buildings', 'Underpasses & Tunnels', 'Working Harbours',
                'Monuments & Heritage Interiors')
# whole words (or phrases) in the tags, the id's words or the description; an exclusion needs two of the three
# (v2 adds the word forms 'surgical' and 'scorched' of 'surgery' and 'burnt')
EXCLUDE_WORDS = ('abandoned', 'derelict', 'ruin', 'ruins', 'rubble', 'debris', 'construction', 'unfinished',
                 'demolition', 'industrial', 'factory', 'warehouse', 'hangar', 'hanger', 'boiler', 'pump', 'foundry',
                 'machine', 'pipe', 'valve', 'quarry', 'mine', 'minedump', 'tank farm', 'pylons', 'smelting', 'cellar',
                 'basement', 'crypt', 'tomb', 'tombs', 'sepulchral', 'cave', 'grotto', 'tunnel', 'bunker', 'missile',
                 'vault', 'surgery', 'surgical', 'morgue', 'graveyard', 'cemetery', 'creepy', 'spooky', 'burnt',
                 'scorched', 'trash', 'simulation', 'lunar', 'skeleton')
WORD_SIGNALS_NEEDED = 2       # of: tags, id words, description
# ordinary places whose description still holds an exclusion word (review 1 named them as ordinary): Poly Haven's own
# description of the place, quoted from the saved listing (ph_api/hdris.json, 2026-11-11)
DESCRIPTION_ALLOW = {}      # the private copy lists ten place ids here with their own descriptions; withheld in the public copy
# Poly Haven Vaults (polyhaven.com/vaults, saved by review 1 at 10:07 EST 2026-11-11: dl_vaults/vaults.html): only
# released vaults are pooled ("Once a Vault is released, it will remain free and public domain forever"; "all assets
# in the Vaults are CC0"). The listing's vault ids: 'studio' (61 HDRIs), 'moon' (1).
RELEASED_VAULTS = {
    'studio': 'Studio Scenarios: "HDRIs captured in real photography studios", 61 HDRIs, unlocked January 30, 2026',
    'moon': 'Lunar Landscape (Spaceport Rostock lunar regolith simulant), unlocked June 19, 2025 (id mapping inferred '
            'from the listing: its one HDRI, place_N here, is "Spaceport Rostock\'s lunar test facility")',
}
# soft flags: in the catalogue and the counts, out of the default pool
SOFT_FLAGS = {
    'coloured_light': {'leaf': ('Coloured & Gel Lighting',), 'words': ('neon', 'gel', 'rgb')},
    'seasonal': {'leaf': (), 'words': ('christmas', 'xmas', 'halloween')},
    'themed': {'leaf': (), 'words': ('western decor', 'wild west', 'pirate', 'saloon')},
    'medical': {'leaf': ('Medical & Healthcare',), 'words': ()},       # hospital rooms
}
# info flags: recorded, never used to pool. fix5: 'people_tagged' (Poly Haven's own tags name people) was called
# 'people_visible' before; the spec's people rule (design/primitives serverlib hdri_rule) reads both names. A file
# written before the rename is read through upgrade_flags (load, env_draw.load_catalogue); it is not rewritten, and
# the rules version stays: the flag's name is not a rule (the classes, the pool and the exclusions are the same, so the
# frozen stats' catalogue check and the records' provenance stay valid).
INFO_FLAGS = {'people_tagged': ('people', 'person', 'crowd'), 'backplates_available': ()}
INFO_FLAGS_RENAMED = {'people_visible': 'people_tagged'}          # old name -> today's
THIN_BELOW = 25         # a class with fewer usable HDRIs than this is "thin"
VERY_THIN_BELOW = 10


def words_of(v, key):
    """Lower-case text a rule may look at: the tags joined by '|' and the id's words (digits dropped)."""
    return f'|{tags_text(v)}| {id_text(key)} '


def tags_text(v):
    return '|'.join(t.lower() for t in v.get('tags') or [])


def id_text(key):
    return ' '.join(w for w in re.split(r'[_\W]+', key.lower()) if w and not w.isdigit())


def word_signals(key, v):
    """The exclusion words found in each of the three texts: tags, the id's words, Poly Haven's description."""
    src = {'tags': f'|{tags_text(v)}|', 'id': f' {id_text(key)} ', 'description': f" {(v.get('description') or '').lower()} "}
    return {s: [w for w in EXCLUDE_WORDS if has_word(t, w)] for s, t in src.items()}


def has_word(text, w):
    return re.search(r'(?<![a-z])' + re.escape(w) + r'(?![a-z])', text) is not None


def environment_of(v):
    a = v.get('attributes') or {}
    if a.get('environment') in ('indoor', 'outdoor'):
        return a['environment']
    cats = v.get('categories') or []
    return 'indoor' if 'indoor' in cats or 'studio' in cats else 'outdoor'


def is_night(v):
    a = v.get('attributes') or {}
    return a.get('time_of_day') == 'night' or 'night' in (v.get('categories') or [])


def time_of_day(v):
    """Poly Haven's attributes.time_of_day, else a bucket from its time categories, else None (most interiors)."""
    a = v.get('attributes') or {}
    if a.get('time_of_day'):
        return a['time_of_day']
    cats = v.get('categories') or []
    for c, t in (('night', 'night'), ('sunrise-sunset', 'sunrise-sunset'), ('midday', 'midday'),
                 ('morning-afternoon', 'morning-afternoon')):
        if c in cats:
            return t
    return None


def contrast_of(v):
    a = v.get('attributes') or {}
    if a.get('contrast'):
        return a['contrast']
    cats = v.get('categories') or []
    for c in ('low contrast', 'medium contrast', 'high contrast'):
        if c in cats:
            return c.split()[0]
    return None


def word_exclusion(key, v):
    """(exclusion reasons from words, note): the words of the tags and the id count only when found in at least
    WORD_SIGNALS_NEEDED of the three texts (tags, id, description) and the id is not in DESCRIPTION_ALLOW."""
    sig = word_signals(key, v)
    n_src = sum(1 for ws in sig.values() if ws)
    found = sorted({w for ws in sig.values() for w in ws})
    if not found:
        return [], None
    if key in DESCRIPTION_ALLOW:
        return [], f'allowed by description: {DESCRIPTION_ALLOW[key]}'
    if n_src < WORD_SIGNALS_NEEDED:
        return [], f"one signal only ({', '.join(f'{s}: {ws}' for s, ws in sig.items() if ws)})"
    return [f'word:{w}' for w in found], f"{n_src} signals ({', '.join(f'{s}: {ws}' for s, ws in sig.items() if ws)})"


def classify(key, v):
    """(place class or None, final class or None, exclusion reasons, soft flags, info flags) of one listing entry."""
    cat = v.get('category') or ''
    text = words_of(v, key)
    place = next((c for p, c in CATEGORY_RULES if cat == p or cat.startswith(p + '/')), None)
    why = []
    for p in EXCLUDE_CATEGORY:
        if cat == p or cat.startswith(p + '/'):
            why.append(f'category:{p}')
    for p in EXCLUDE_LEAF:
        if p in cat.split('/'):
            why.append(f'leaf:{p}')
    why += word_exclusion(key, v)[0]
    if v.get('nsfw'):
        why.append('listing:nsfw')
    if v.get('vault') and v['vault'] not in RELEASED_VAULTS:
        why.append(f"vault:{v['vault']} (not released)")
    if place is None and not why:
        why.append('no class rule')
    soft = sorted(f for f, r in SOFT_FLAGS.items() if any(x in cat.split('/') for x in r['leaf'])
                  or any(has_word(text, w) for w in r['words']))
    info = [f for f, ws in INFO_FLAGS.items() if any(has_word(text, w) for w in ws)]
    if v.get('backplates'):
        info.append('backplates_available')
    env = environment_of(v)
    cls = place
    if place not in (None, 'studio') and is_night(v):
        if env == 'outdoor':
            cls = 'night'
        else:
            info.append('night_indoor')
    return place, (None if why else cls), why, soft, sorted(info)


def summary(vals):
    vals = sorted(x for x in vals if x is not None)
    if not vals:
        return {'n': 0}
    q = statistics.quantiles(vals, n=4) if len(vals) > 1 else [vals[0]] * 3
    return {'n': len(vals), 'min': vals[0], 'p25': round(q[0], 1), 'median': round(statistics.median(vals), 1),
            'p75': round(q[2], 1), 'max': vals[-1]}


def build(listing, local_ids=()):
    local_ids = set(local_ids)
    entries = {}
    for key in sorted(listing):
        v = listing[key]
        place, cls, why, soft, info = classify(key, v)
        a = v.get('attributes') or {}
        entries[key] = {
            'class': cls, 'place_class': place, 'excluded': why, 'soft_flags': soft, 'info_flags': info,
            'pool': bool(cls) and not soft, 'local_4k': key in local_ids, 'word_rule': word_exclusion(key, v)[1],
            'category': v.get('category'), 'environment': environment_of(v), 'time_of_day': time_of_day(v),
            'weather': a.get('weather'), 'light_type': a.get('light_type'), 'contrast': contrast_of(v),
            'sky_view': a.get('sky_view'), 'whitebalance_k': v.get('whitebalance'), 'evs_cap': v.get('evs_cap'),
            'max_resolution': v.get('max_resolution'), 'name': v.get('name'), 'tags': v.get('tags'),
            'vault': v.get('vault'), 'files_hash': v.get('files_hash'), 'img_version': v.get('img_version'),
            'date_published': v.get('date_published'),
        }
    classes = {}
    for c in CLASSES:
        ids = [k for k, e in entries.items() if e['class'] == c]
        pool = [k for k in ids if entries[k]['pool']]
        es = [entries[k] for k in pool]
        widths = [e['max_resolution'][0] for e in es if e.get('max_resolution')]
        classes[c] = {
            'count_all': len(ids), 'count': len(pool), 'ids': pool,
            'soft_flagged': {f: [k for k in ids if f in entries[k]['soft_flags']] for f in SOFT_FLAGS},
            'thin': len(pool) < THIN_BELOW, 'very_thin': len(pool) < VERY_THIN_BELOW,
            'local_4k': [k for k in pool if entries[k]['local_4k']],
            'time_of_day': dict(Counter(str(e['time_of_day']) for e in es).most_common()),
            'contrast': dict(Counter(str(e['contrast']) for e in es).most_common()),
            'light_type': dict(Counter(str(e['light_type']) for e in es).most_common()),
            'weather': dict(Counter(str(e['weather']) for e in es).most_common()),
            'environment': dict(Counter(e['environment'] for e in es).most_common()),
            'whitebalance_k': summary([e['whitebalance_k'] for e in es]),
            'max_width_px': summary(widths),
            'width_at_least': {f'{k}K': sum(1 for w in widths if w >= k * 1024) for k in (8, 16, 20, 24)},
            'categories': dict(Counter(e['category'] for e in es).most_common()),
            'people_tagged': [k for k in pool if 'people_tagged' in entries[k]['info_flags']],
            'night_indoor': [k for k in pool if 'night_indoor' in entries[k]['info_flags']],
        }
    excl = Counter()
    for e in entries.values():
        for w in e['excluded']:
            excl[w.split(':')[0] + ':' + w.split(':')[1]] += 1
    return {
        'rules_version': RULES_VERSION, 'source': 'api.polyhaven.com/assets?t=hdris (saved listing)',
        'licence': 'CC0 (polyhaven.com/license, read 2026-11-11)',
        'n_listing': len(listing), 'n_classed': sum(1 for e in entries.values() if e['class']),
        'n_pool': sum(1 for e in entries.values() if e['pool']),
        'n_excluded': sum(1 for e in entries.values() if e['excluded']),
        'n_soft_flagged': sum(1 for e in entries.values() if e['class'] and e['soft_flags']),
        'exclusion_reasons': dict(excl.most_common()),
        'word_rule_kept': sorted(k for k, e in entries.items() if e['word_rule'] and not any(
            w.startswith('word:') for w in e['excluded'])),
        'vaults': {'released': RELEASED_VAULTS, 'counts': dict(Counter(str(e['vault']) for e in entries.values())),
                   'pooled': dict(Counter(str(e['vault']) for e in entries.values() if e['pool']))},
        'thin_classes': [c for c in CLASSES if classes[c]['thin']],
        'very_thin_classes': [c for c in CLASSES if classes[c]['very_thin']],
        'thin_below': THIN_BELOW, 'very_thin_below': VERY_THIN_BELOW,
        'rules': {'category_rules': CATEGORY_RULES, 'exclude_category': EXCLUDE_CATEGORY, 'exclude_leaf': EXCLUDE_LEAF,
                  'exclude_words': EXCLUDE_WORDS, 'word_signals_needed': WORD_SIGNALS_NEEDED,
                  'description_allow': DESCRIPTION_ALLOW, 'released_vaults': RELEASED_VAULTS,
                  'soft_flags': SOFT_FLAGS, 'night': 'outdoor and (time_of_day night '
                  "or category 'night'); indoor night keeps its place class (flag night_indoor)"},
        'classes': classes, 'entries': entries,
    }


def local_ids_in(folder):
    out = []
    for f in sorted(os.listdir(folder)) if folder and os.path.isdir(folder) else []:
        m = re.match(r'(.+)_(\d+)k\.(hdr|exr)$', f)
        if m:
            out.append(m.group(1))
    return out


def upgrade_flags(cat):
    """fix5: the catalogue `cat` (a dict, changed in place and returned) with its info flags under today's names
    (INFO_FLAGS_RENAMED: 'people_visible' -> 'people_tagged'), in every entry's info_flags (sorted, as build writes them)
    and in every class summary's list. A catalogue that already uses today's names comes back unchanged."""
    for e in (cat.get('entries') or {}).values():
        flags = e.get('info_flags')
        if flags and any(f in INFO_FLAGS_RENAMED for f in flags):
            e['info_flags'] = sorted({INFO_FLAGS_RENAMED.get(f, f) for f in flags})
    classes = cat.get('classes') or {}
    for name, c in list(classes.items()):
        if any(old in c for old in INFO_FLAGS_RENAMED):
            new_c = {}
            for k, v in c.items():                     # the key keeps its place (a rebuild writes it there)
                k2 = INFO_FLAGS_RENAMED.get(k, k)
                new_c[k2] = sorted(set(new_c[k2]) | set(v)) if k2 in new_c else v
            classes[name] = new_c
    return cat


def load(path):
    """A catalogue file, its info flags under today's names (upgrade_flags; the file is not changed)."""
    with open(path) as f:
        return upgrade_flags(json.load(f))


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    src, out = argv[0], argv[1]
    local = argv[argv.index('--local') + 1] if '--local' in argv else ''
    raw = open(src, 'rb').read()
    listing = json.loads(raw)
    cat = build(listing, local_ids_in(local))
    cat['listing_sha256'] = hashlib.sha256(raw).hexdigest()
    cat['local_folder'] = local or None
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, 'w') as f:
        json.dump(cat, f, indent=1, sort_keys=False)
    print(f"{cat['n_listing']} HDRIs: {cat['n_pool']} in the pool, {cat['n_excluded']} excluded")
    for c in CLASSES:
        k = cat['classes'][c]
        print(f"  {c:15s} {k['count']:4d} (all {k['count_all']:3d}, local {len(k['local_4k'])})"
              f"{'  THIN' if k['thin'] else ''}{' (very)' if k['very_thin'] else ''}")
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
