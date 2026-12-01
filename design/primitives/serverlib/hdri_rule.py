"""The HDRI people rule (SPEC S63, S71; the coordinator's ruling 3 of 11 Nov 2026; G17 of R2 plan v2):
would find() offer this HDRI? One function for coverage_check.py, dataengine/exporter.py, the e10 tools, telemetry and
every R2 draw; the scene server's find() and env.set_hdri must apply the same rule on the agent endpoint (a §9
requirement). Claude-written tooling code.

G17 (package TS1): the people detector's flag is in force. The user accepted the filter on 13 Nov 2026 (deck14 F4:
"It cuts the backgrounds (HDRIs) we offer from 530 to 352. -> Yes"). An id is offered only when every check passes, in
this order (the first check that fails gives the reason):
  1. pool      a pooled id of the catalogue: mh_env's hdri_catalogue.json (CATALOGUE), read as JSON. That file is not
               edited here: its rules_version and listing_sha256 pin the frozen stats and the records' provenance.
  2. tag       no people tag: 'people_tagged' (Poly Haven's own tag; mh_env's catalogue file still names it
               'people_visible', so both names count) or 'people_detected' among the info flags of the catalogue entry
               or of the detector record (which copied the 11 Nov catalogue's flags). Nothing lifts a tag.
  3. detector  the HDRI's record in the pinned detector file says people_detected False. The file is PEOPLE_DETECT,
               sha256 PEOPLE_DETECT_SHA256, made under the pre-registered rule (prereg sha256 PEOPLE_PREREG_SHA256;
               never a post hoc variant). The record is keyed by id plus md5: its md5 must equal every md5 recorded for
               the HDRI elsewhere, namely the frozen stats' md5 for the id (FROZEN_STATS, sha256 FROZEN_STATS_SHA256 =
               mh_env env_stats.FROZEN_SHA256: the file each env_draw record pins), the caller's md5= (as an env.hdri
               call or a box's file list holds it) and the catalogue entry's own 'md5' if it has one; the record's
               class and place_class must be the entry's. Fail closed: a missing or unreadable file, a sha256 (or
               prereg, or count) mismatch, a missing or null record, a flag that is not a bool, a missing or ambiguous
               frozen md5 or an md5 mismatch refuses the id. An id of a wholly made-up catalogue (entries=, below)
               has no record and names no file, so any md5= given with it refuses it.
  4. interim   not an interim street-like class: street, public_indoor, cafe_shop, and night HDRIs whose place class is
               one of those. They stay out until the user's look B (deck14 F5; decision U5), whatever the detector
               says. Wired literally, v3.1's "until people_detected exists" would offer 429, not the 352 the user
               accepted.
USER_CLEARED is the user's own record of the F5 looks, pinned by USER_CLEARED_SHA256, and empty today. An entry
{'hdri_id', 'md5', 'list', 'answered', 'source'} re-admits one HDRI the user viewed, for that id and the md5 of the
file the user viewed (the detector record's): list 'A' lifts check 3's flag (records, md5s and classes are still
checked), list 'B' lifts check 4. Nothing lifts check 1 or 2. Only the user views those HDRIs, and only the user's
answer adds an entry; the same reviewed commit changes USER_CLEARED_SHA256 (sha256 of json.dumps(list(USER_CLEARED),
sort_keys=True, separators=(',', ':'))). A list that does not match its pin, or that holds a malformed or repeated
(id, list) entry, refuses every id.

Measured over the pinned files (JSON only): 750 pooled, 352 offered: park_nature 192, beach_mountain 94,
studio 40, night 16, home 9, office 1 (the v3.1 rule offered 530; the same set as e10/e10_plan.ok_hdris()).

entries= (an injected catalogue): a real one gets every check; that is any catalogue with an id of the pinned listing
(mh_env's catalogue, the detector file or the frozen stats) or with an entry that carries a Poly Haven file field
(FILE_KEYS), such as coverage_check's own load of mh_env's catalogue. A wholly made-up catalogue (a self-test's, like
dataengine/exporter.py's 'open_field') names no image and no file, so check 3 has no record to read for its ids. In its
place check 3 refuses, fail closed, an md5= given with such an id, an entry whose pool is not exactly True, and an
entry whose class or place_class is not a str (a night entry must give a place_class, since check 4 reads it there;
an entry of another class may leave it out, as exporter.py's do). Checks 1, 2 and 4 apply as to any id. When the pinned
listing cannot be read, made-up ids are refused too (fail closed).
JSON only: no HDRI is opened or viewed.

The H3 held-out reserve (package P2, 16:23 and 16:56 of 15 Nov 2026): reserved(),
drawable(), drawable_ids(), reserve_lights(), view_zone() and band_margin_deg(). They read the registration and its
computed list from data/ beside this file, pinned by H3_REGISTRATION_SHA256 and H3_LIST_SHA256, and TS12's three JSONs
there, pinned by the registration. The files are read and checked once per process: the list must name the
registration's sha256, TS12's table must hold the registration's 750 pool ids, each reserved group's ids and pure-sky
variants must be TS12's members of that group and the report's variants mapped to it, and the counted ids must be pool
ids of the reserved groups. Anything that cannot be checked refuses: every id is reserved, nothing is drawable, every
view is in the band and band_margin_deg raises ValueError. The reserve wins over USER_CLEARED. A reserved
group is held out whole, offered or not, with the pure-sky variants TS12 maps to it; drawable = not reserved, one of
TS12's 750 pool ids, and offered. view_zone reads the view in the head's frame: until turn_head is built (M6), any head
turn other than the identity (head yaw, pitch and roll all 0) is refused as 'band'.

    python -I -B serverlib/hdri_rule.py      # counts over the pool (JSON only; no image is read)
"""
import collections
import hashlib
import json
import math
import os
import re

CATALOGUE = '/data/chargen_data/env_2026-11-11/hdri_catalogue.json'
PEOPLE_DETECT = '/data/chargen_data/people_detect_2026-11-11/people_detect.json'
PEOPLE_DETECT_SHA256 = 'de3dc2dbc6629e9d3dafb6bc4bfa40a8d38416b487bdee9b85c4353789594db5'   # 12 Nov: 750 records
PEOPLE_PREREG_SHA256 = 'b49c50618f618cba40bde2333c2c8ac31731be87aad40190b61a156b6456b024'   # prereg.json, 11 Nov
FROZEN_STATS = '/data/chargen_data/env_2026-11-11/hdri_frozen/hdri_stats_frozen.json'
FROZEN_STATS_SHA256 = '84052ee12b11c19049ffe04d252beb99f594eaad04f3c4bf77ea75a56ccd02b6'    # = env_stats.FROZEN_SHA256
FROZEN_VERSION = 'v3'                    # env_meter.STATS_VERSION: the frozen entries' key prefix
INTERIM = ('street', 'public_indoor', 'cafe_shop')
PEOPLE_FLAGS = ('people_tagged', 'people_visible', 'people_detected')
FILE_KEYS = ('files_hash', 'local_4k', 'img_version', 'max_resolution', 'date_published', 'md5')
# The user's F5 answers (decision U5): none yet. See the module docstring for the entry form and the pin.
USER_CLEARED = []
USER_CLEARED_SHA256 = '4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945'   # sha256 of '[]'
CLEARED_KEYS = ('answered', 'hdri_id', 'list', 'md5', 'source')
MD5_RE = re.compile(r'[0-9a-f]{32}')
# The H3 reserve's files. The two pins are set in P2's reviewed code commit, after the data commit puts
# the registration, its list and TS12's three JSONs in data/. While either pin is None, every H3 function refuses.
H3_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
H3_REGISTRATION = os.path.join(H3_DIR, 'h3_reserve_registration.json')
H3_LIST = os.path.join(H3_DIR, 'h3_reserve_list.json')
H3_REGISTRATION_SHA256 = '9f089303a3b33b9f3b79a43a4e2cda407c792546a1161650c9f30dc787a83426'
H3_LIST_SHA256 = 'd9e3b5931251a194a58fa27eaf2b1517508903b4e9f602ed2fbda156b0a2c925'
H3_REGISTRATION_SCHEMA = 'h3_reserve_registration v1 (R2 ruling C1)'
H3_LIST_SCHEMA = 'h3_reserve_list v1 (R2 ruling C1)'
H3_DATA_PREFIX = 'design/primitives/serverlib/data/'     # the registration's repo paths of TS12's files
H3_TS12 = ('ts12_table', 'ts12_links', 'ts12_report')
SHA256_RE = re.compile(r'[0-9a-f]{64}')
_CACHE = {}


def clear_caches():
    """Forget every file read so far (for tests that point the paths elsewhere)."""
    _CACHE.clear()


def _read_pinned(path, sha256):
    """(bytes, why): the file's bytes when its sha256 is the pinned one; (None, why) otherwise."""
    try:
        with open(path, 'rb') as f:
            raw = f.read()
    except OSError as e:
        return None, f'{path} not readable ({type(e).__name__})'
    got = hashlib.sha256(raw).hexdigest()
    if got != sha256:
        return None, f'{path} has sha256 {got[:16]}..., not the pinned {str(sha256)[:16]}...'
    return raw, ''


def catalogue(path=None):
    """The catalogue's entries ({id: entry}) of path (default: CATALOGUE as it is when called); None when the file
    cannot be read (callers then fail closed)."""
    p = CATALOGUE if path is None else path
    key = ('catalogue', p)
    if key not in _CACHE:
        try:
            with open(p, encoding='utf-8') as f:
                entries = json.load(f)['entries']
            _CACHE[key] = entries if isinstance(entries, dict) else None
        except (OSError, ValueError, KeyError, TypeError):
            _CACHE[key] = None
    return _CACHE[key]


def people():
    """(records, why): {hdri_id: record} of the detector file PEOPLE_DETECT, checked against PEOPLE_DETECT_SHA256 and
    PEOPLE_PREREG_SHA256 and for its own counts; (None, why) when it cannot be used (every id is then refused)."""
    key = ('people', PEOPLE_DETECT, PEOPLE_DETECT_SHA256, PEOPLE_PREREG_SHA256)
    if key not in _CACHE:
        _CACHE[key] = _load_people()
    return _CACHE[key]


def _load_people():
    raw, why = _read_pinned(PEOPLE_DETECT, PEOPLE_DETECT_SHA256)
    if raw is None:
        return None, 'people_detect.json: ' + why
    try:
        d = json.loads(raw)
        prereg = d['provenance']['prereg']['sha256']
        rows, n, n_flagged = d['hdris'], d['n'], d['n_flagged']
        if prereg != PEOPLE_PREREG_SHA256:
            return None, 'people_detect.json was not made under the pre-registered rule'
        if not isinstance(rows, list) or len(rows) != n:
            return None, 'people_detect.json: the number of records is not its n'
        out = {}
        for r in rows:
            hid = r.get('hdri_id') if isinstance(r, dict) else None
            if not isinstance(hid, str) or hid in out:
                return None, 'people_detect.json: a record without an id, or two records for one id'
            out[hid] = r
        if sum(1 for r in rows if r.get('people_detected') is True) != n_flagged:
            return None, 'people_detect.json: the number of flagged records is not its n_flagged'
    except (ValueError, KeyError, TypeError, AttributeError):
        return None, "people_detect.json does not parse as the detector's file"
    return out, ''


def frozen_md5s():
    """(md5 by id, why): the md5 the frozen stats FROZEN_STATS (pinned by FROZEN_STATS_SHA256) hold for each HDRI id,
    None for an id with two md5s (ambiguous, as env_meter.stats_by_id); (None, why) when the file cannot be used."""
    key = ('frozen', FROZEN_STATS, FROZEN_STATS_SHA256, FROZEN_VERSION)
    if key not in _CACHE:
        _CACHE[key] = _load_frozen()
    return _CACHE[key]


def _load_frozen():
    raw, why = _read_pinned(FROZEN_STATS, FROZEN_STATS_SHA256)
    if raw is None:
        return None, 'frozen HDRI stats: ' + why
    try:
        seen = {}
        for k, s in json.loads(raw)['stats'].items():
            if k.startswith(FROZEN_VERSION + '|'):
                seen.setdefault(s['hdri_id'], set()).add(s['md5'])
    except (ValueError, KeyError, TypeError, AttributeError):
        return None, 'frozen HDRI stats do not parse'
    return {h: (next(iter(m)) if len(m) == 1 else None) for h, m in seen.items()}, ''


def cleared():
    """(entries by (id, list), why): USER_CLEARED, checked against its pin and its form; (None, why) when either
    fails (every id is then refused)."""
    lst = USER_CLEARED
    try:
        canon = json.dumps(list(lst), sort_keys=True, separators=(',', ':'))
    except (TypeError, ValueError):
        return None, 'the user-cleared list is not JSON'
    if hashlib.sha256(canon.encode('utf-8')).hexdigest() != USER_CLEARED_SHA256:
        return None, 'the user-cleared list does not match its pin'
    out = {}
    for c in lst:
        ok = (isinstance(c, dict) and tuple(sorted(c)) == CLEARED_KEYS and isinstance(c['hdri_id'], str)
              and isinstance(c['md5'], str) and MD5_RE.fullmatch(c['md5']) is not None and c['list'] in ('A', 'B')
              and isinstance(c['answered'], str) and c['answered'].strip() != ''
              and isinstance(c['source'], str) and c['source'].strip() != '')
        if not ok or (c['hdri_id'], c['list']) in out:
            return None, 'the user-cleared list holds a malformed or repeated entry'
        out[(c['hdri_id'], c['list'])] = c
    return out, ''


def _listing():
    """Every id the pinned files name (mh_env's catalogue, pooled or not, the detector file and the frozen stats);
    None when one of them cannot be used."""
    cat, (recs, _), (fz, _) = catalogue(), people(), frozen_md5s()
    if cat is None or recs is None or fz is None:
        return None
    return set(cat) | set(recs) | set(fz)


def made_up(entries):
    """True when an injected catalogue names no image: none of its ids is in the pinned listing and none of its
    entries carries a Poly Haven file field (FILE_KEYS); False when it names one; None when the listing cannot be read."""
    real = _listing()
    if real is None:
        return None
    return not any(k in real or (isinstance(e, dict) and any(f in e for f in FILE_KEYS)) for k, e in entries.items())


def interim(e):
    """True for an interim street-like class, or a night HDRI whose place class is one."""
    return e.get('class') in INTERIM or (e.get('class') == 'night' and e.get('place_class') in INTERIM)


def _tagged(*entries):
    for x in entries:
        flags = (x or {}).get('info_flags') or []
        try:
            if any(f in flags for f in PEOPLE_FLAGS):
                return True
        except TypeError:
            return True                       # flags that cannot be read count as a tag (fail closed)
    return False


def offered(hdri_id, entries=None, md5=None):
    """(ok, why): would find() offer this HDRI under the people rule (G17)? entries: an injected catalogue (None: mh_env's
    catalogue); md5: the md5 the caller holds for the HDRI's file (None: none recorded; any md5 refuses an id of a
    made-up catalogue, which names no file). Anything that cannot be checked refuses (fail closed)."""
    cat = catalogue() if entries is None else entries
    if cat is None:
        return False, 'no HDRI catalogue to check against (fail closed)'
    if not isinstance(cat, dict):
        return False, 'the HDRI catalogue is not a mapping (fail closed)'
    e = cat.get(hdri_id) if isinstance(hdri_id, str) else None
    if not isinstance(e, dict) or not e.get('pool'):
        return False, 'not a pooled id'
    recs, why = people()
    if recs is None:
        return False, why + ' (fail closed)'
    clr, why = cleared()
    if clr is None:
        return False, why + ' (fail closed)'
    rec = recs.get(hdri_id)
    if _tagged(e, rec if isinstance(rec, dict) else None):
        return False, 'people flag'
    if rec is None and hdri_id not in recs and entries is not None and made_up(cat) is True:
        # a made-up catalogue's id names no image and no file: no detector verdict to check and nothing an md5 could
        # name; its entry must still be well formed (fail closed)
        if md5 is not None:
            return False, 'md5= given for an id of a made-up catalogue (fail closed)'
        if e.get('pool') is not True:
            return False, 'pool other than True for an id of a made-up catalogue (fail closed)'
        place = e.get('place_class') if ('place_class' in e or e.get('class') == 'night') else ''
        if not (isinstance(e.get('class'), str) and isinstance(place, str)):
            return False, 'class or place_class not a str for an id of a made-up catalogue (fail closed)'
        r5 = None
    else:
        if not isinstance(rec, dict):
            return False, 'no people detector record (fail closed)'
        r5 = rec.get('md5')
        if not (isinstance(r5, str) and MD5_RE.fullmatch(r5)):
            return False, 'the people detector record has no md5 (fail closed)'
        fz, why = frozen_md5s()
        if fz is None:
            return False, why + ' (fail closed)'
        if fz.get(hdri_id) is None:
            return False, 'no single frozen-stats md5 for this id to match the detector record (fail closed)'
        for got in (fz[hdri_id], md5, e.get('md5')):
            if got is not None and got != r5:
                return False, 'md5 differs from the people detector record (fail closed)'
        if (e.get('class'), e.get('place_class')) != (rec.get('class'), rec.get('place_class')):
            return False, "class differs from the people detector record's (fail closed)"
        flag = rec.get('people_detected')
        if flag is True:
            a = clr.get((hdri_id, 'A'))
            if not (a is not None and a['md5'] == r5):
                return False, 'people detected'
        elif flag is not False:
            return False, 'people detector flag missing, null or not a bool (fail closed)'
    if interim(e):
        b = clr.get((hdri_id, 'B'))
        if not (b is not None and r5 is not None and b['md5'] == r5):
            return False, 'interim class ' + str(e.get('class')) + ('/' + str(e.get('place_class'))
                                                                    if e.get('class') == 'night' else '')
    return True, ''


def offered_ids(entries=None):
    """{id: class} of every offered HDRI of the catalogue, in id order (a draw's `available` list)."""
    cat = catalogue() if entries is None else entries
    if not isinstance(cat, dict):
        return {}
    return {k: cat[k].get('class') for k in sorted(cat) if offered(k, entries)[0]}


def counts(entries=None):
    """{'pooled', 'offered', 'why': {reason or 'offered': n}, 'offered_by_class': {class: n}} over the pool."""
    cat = catalogue() if entries is None else entries
    cat = cat if isinstance(cat, dict) else {}
    pool = sorted(k for k, e in cat.items() if isinstance(e, dict) and e.get('pool'))
    res = {k: offered(k, entries) for k in pool}
    why = collections.Counter(w or 'offered' for _, w in res.values())
    cls = collections.Counter(cat[k].get('class') for k in pool if res[k][0])
    return {'pooled': len(pool), 'offered': sum(1 for ok, _ in res.values() if ok), 'why': dict(why),
            'offered_by_class': dict(sorted(cls.items()))}


def _h3():
    """(state, why): the H3 registration and its list, read once per process and checked; (None, why) when
    anything cannot be checked (every H3 function then refuses)."""
    key = ('h3', H3_DIR, H3_REGISTRATION, H3_REGISTRATION_SHA256, H3_LIST, H3_LIST_SHA256, H3_REGISTRATION_SCHEMA,
           H3_LIST_SCHEMA, H3_DATA_PREFIX, H3_TS12)
    if key not in _CACHE:
        try:
            _CACHE[key] = _load_h3()
        except (ValueError, KeyError, TypeError, AttributeError, IndexError) as e:
            _CACHE[key] = None, f'the H3 files do not parse as the registration and its list ({type(e).__name__})'
    return _CACHE[key]


def _load_h3():
    for name, pin in (('H3_REGISTRATION_SHA256', H3_REGISTRATION_SHA256), ('H3_LIST_SHA256', H3_LIST_SHA256)):
        if not (isinstance(pin, str) and SHA256_RE.fullmatch(pin)):
            return None, f'{name} is not set: the H3 registration has not landed'
    raw, why = _read_pinned(H3_REGISTRATION, H3_REGISTRATION_SHA256)
    if raw is None:
        return None, 'H3 registration: ' + why
    reg = json.loads(raw)
    raw, why = _read_pinned(H3_LIST, H3_LIST_SHA256)
    if raw is None:
        return None, 'H3 list: ' + why
    lst = json.loads(raw)
    if reg['schema'] != H3_REGISTRATION_SCHEMA or lst['schema'] != H3_LIST_SCHEMA:
        return None, 'the H3 files do not carry their schema strings'
    if lst['registration_sha256'] != H3_REGISTRATION_SHA256:
        return None, 'the H3 list was not computed from the pinned registration'
    ts12 = {}
    for k in H3_TS12:
        pin = reg['inputs'][k]
        path = pin['path']
        name = path[len(H3_DATA_PREFIX):] if isinstance(path, str) and path.startswith(H3_DATA_PREFIX) else ''
        if name in ('', '.', '..') or '/' in name or '\\' in name:
            return None, f'the registration does not place {k} in serverlib/data/'
        raw, why = _read_pinned(os.path.join(H3_DIR, name), pin['sha256'])
        if raw is None:
            return None, f'TS12 {k}: ' + why
        if k != 'ts12_links':
            ts12[k] = json.loads(raw)
    table, report = ts12['ts12_table'], ts12['ts12_report']
    pool, n_ids = table['ids'], reg['hdri']['pool']['n_ids']
    if not (isinstance(pool, dict) and type(n_ids) is int and len(pool) == n_ids):
        return None, "TS12's table does not hold the registration's pool ids"
    lo, hi = reg['hdri']['pick']['min_count'], reg['hdri']['pick']['max_count']
    if not all(type(v) is int for v in (lo, hi)) or not 1 <= lo <= hi:
        return None, "the registration's pick bounds are not counts"
    groups, ids_of = lst['reserved_groups'], lst['reserved_ids']
    if not (isinstance(groups, list) and groups and isinstance(ids_of, dict) and len(set(groups)) == len(groups)
            and sorted(groups) == sorted(ids_of)):
        return None, "the H3 list's reserved groups and its ids by group differ"
    held = {}
    for g in groups:
        ids = ids_of[g]
        if not (isinstance(ids, list) and all(isinstance(h, str) for h in ids) and len(set(ids)) == len(ids)
                and sorted(ids) == sorted(table['groups'][g]['members'])):
            return None, f"the H3 list's ids of {g} are not TS12's members of that group"
        for h in ids:
            if h in held:
                return None, f'{h} is in two reserved groups of the H3 list'
            held[h] = g
    variants, twin_of = lst['reserved_variants'], report['puresky_variants_not_pooled']
    if not (isinstance(variants, dict) and isinstance(twin_of, dict) and sorted(variants) == sorted(groups)):
        return None, "the H3 list's reserved groups and its variants by group differ"
    for g in groups:
        want = sorted(v for v, tg in twin_of.items() if tg == g)
        if not (isinstance(variants[g], list) and all(isinstance(v, str) for v in variants[g]) and variants[g] == want):
            return None, f"the H3 list's variants of {g} are not the ones TS12's report maps to it"
        for v in variants[g]:
            if v in held or v in pool:
                return None, f'{v} is held twice by the H3 list, or is a pool id the report calls unpooled'
            held[v] = g
    counted = lst['counted_ids']
    if not (isinstance(counted, list) and all(isinstance(h, str) and h in held and h in pool for h in counted)
            and len(set(counted)) == len(counted) and lo <= len(counted) <= hi
            and type(lst['total_counted']) is int and lst['total_counted'] == len(counted)):
        return None, f"the H3 list's counted ids are not {lo}-{hi} distinct pool ids of its reserved groups"
    cam, why = _camera_band(reg)
    if cam is None:
        return None, why
    return dict(cam, held=held, counted=sorted(counted), groups=sorted(groups), pool=frozenset(pool)), ''


def _h3_camera():
    """(state, why): the registration's camera band and margin alone, read once per process and checked; (None, why)
    when the registration cannot be checked (camera_zone then refuses every view). The list is never read here."""
    key = ('h3_camera', H3_REGISTRATION, H3_REGISTRATION_SHA256, H3_REGISTRATION_SCHEMA)
    if key not in _CACHE:
        try:
            _CACHE[key] = _load_h3_camera()
        except (ValueError, KeyError, TypeError, AttributeError, IndexError) as e:
            _CACHE[key] = None, f'the H3 registration does not parse ({type(e).__name__})'
    return _CACHE[key]


def _load_h3_camera():
    if not (isinstance(H3_REGISTRATION_SHA256, str) and SHA256_RE.fullmatch(H3_REGISTRATION_SHA256)):
        return None, 'H3_REGISTRATION_SHA256 is not set: the H3 registration has not landed'
    raw, why = _read_pinned(H3_REGISTRATION, H3_REGISTRATION_SHA256)
    if raw is None:
        return None, 'H3 registration: ' + why
    reg = json.loads(raw)
    if reg['schema'] != H3_REGISTRATION_SCHEMA:
        return None, 'the H3 registration does not carry its schema string'
    return _camera_band(reg)


def _camera_band(reg):
    """({'band', 'min_margin'}, '') from a parsed registration's camera block, or (None, why) when it is not of the
    registered form (shared by _load_h3 and _load_h3_camera)."""
    band, mg = reg['camera']['band'], reg['camera']['margin']
    yaws, pm, mm = band['yaw_abs_deg'], band['pitch_abs_max_deg'], mg['min_deg']
    if not (isinstance(yaws, list) and len(yaws) == 2 and all(_finite(v) for v in yaws + [pm, mm])):
        return None, 'the H3 band or margin is not made of finite numbers'
    if not (_band_form((yaws[0], yaws[1], pm)) and mm > 0.0 and band['mirrored'] is True
            and band['closed'] is True and mg['metric'] == 'great_circle'):
        return None, 'the H3 band or margin is not of the registered form'
    return {'band': (float(yaws[0]), float(yaws[1]), float(pm)), 'min_margin': float(mm)}, ''


def reserved(hdri_id):
    """(held, why): is this HDRI in the H3 held-out reserve, a member of a reserved TS12 location group (the whole
    group over the 750 pool, offered or not) or a pure-sky variant TS12's report maps to one (16:56 ruling 13)? Fail
    closed: an id that is not a str, and every id while the registration, its list or TS12's files cannot be checked,
    count as reserved."""
    st, why = _h3()
    if st is None:
        return True, why + ' (fail closed)'
    if not isinstance(hdri_id, str):
        return True, 'an HDRI id that is not a str (fail closed)'
    if hdri_id in st['held']:
        return True, 'H3 held-out reserve'
    return False, ''


def drawable(hdri_id, md5=None, entries=None):
    """(ok, why): may an R2 path draw this HDRI (find('hdri'), env.set_hdri, the target builder, dataset mode,
    calibration and tuning runs)? Not reserved, one of TS12's 750 pool ids (16:56 ruling 13: an id outside them needs a
    later registration), and offered; the reserve is checked first and wins. md5= and entries= are offered()'s."""
    held, why = reserved(hdri_id)
    if held:
        return False, why
    if hdri_id not in _h3()[0]['pool']:
        return False, "not one of TS12's 750 pool ids (H3 registration)"
    return offered(hdri_id, entries=entries, md5=md5)


def drawable_ids(entries=None):
    """{id: class} of every drawable HDRI, in id order: offered_ids() less the H3 reserve and less any id outside
    TS12's 750 pool ids ({} while the reserve cannot be checked)."""
    st = _h3()[0]
    if st is None:
        return {}
    return {k: c for k, c in offered_ids(entries).items() if not reserved(k)[0] and k in st['pool']}


def reserve_lights():
    """The H3 shadow lights: the list's counted ids that offered() accepts now, sorted ([] while the reserve cannot be
    checked). For the trusted-side H3 read builder only. An empty list means the shadow table's
    computation stops and asks (NIT 17)."""
    st = _h3()[0]
    if st is None:
        return []
    return [h for h in st['counted'] if offered(h)[0]]


def view_zone(yaw_deg, pitch_deg, head_yaw_deg=0.0, head_pitch_deg=0.0, head_roll_deg=0.0):
    """(zone, margin_deg, why) of a resolved camera direction against the registered H3 band, read in the head's frame
    (16:56 ruling 7): 'band' (in the closed, mirrored band: refused everywhere), 'margin' (outside it, nearer than the
    registered margin: allowed and logged for the agent's own live choices, refused for builder-written views) or
    'clear'. Yaw is normalised to (-180, 180]; camera roll is ignored (it leaves the view direction unchanged).
    Fail closed ('band', None): a yaw or pitch that is missing (None), a str, a bool or not a finite number (a render
    with no resolved camera is checked as view_zone(None, None)); a pitch outside [-90, 90]; a head turn other than the
    identity (head yaw, pitch and roll all 0; 17:27 ruling 3: head roll moves the view direction in the head's frame),
    which nothing composes with the camera until expr.turn_head is built (M6), or one that is not a finite number; and
    every view while the registration cannot be checked."""
    return _zone(_h3(), yaw_deg, pitch_deg, head_yaw_deg, head_pitch_deg, head_roll_deg)


def camera_zone(yaw_deg, pitch_deg, head_yaw_deg=0.0, head_pitch_deg=0.0, head_roll_deg=0.0):
    """view_zone's answer from the registration ALONE (P4; R2 ruling P4 Q4: boxes get the sha-checked registration
    and never the list). The same checks, band and margin as view_zone, through the same _zone body; the H3 list and
    TS12's files play no part. Fail closed ('band', None) on every view while the registration cannot be checked: the
    pin unset or not matched, the file missing, its schema string, or a camera block not of the registered form."""
    return _zone(_h3_camera(), yaw_deg, pitch_deg, head_yaw_deg, head_pitch_deg, head_roll_deg)


def _zone(state_why, yaw_deg, pitch_deg, head_yaw_deg, head_pitch_deg, head_roll_deg):
    """view_zone's and camera_zone's one body; state_why = (state with 'band' and 'min_margin', why)."""
    st, why = state_why
    if st is None:
        return 'band', None, why + ' (fail closed)'
    if not (_finite(yaw_deg) and _finite(pitch_deg)):
        return 'band', None, 'yaw or pitch is missing or not a finite number (fail closed)'
    if not -90.0 <= pitch_deg <= 90.0:
        return 'band', None, 'pitch outside [-90, 90] (fail closed)'
    if not (_finite(head_yaw_deg) and _finite(head_pitch_deg) and _finite(head_roll_deg)):
        return 'band', None, 'a head turn that is not a finite number (fail closed)'
    if head_yaw_deg != 0 or head_pitch_deg != 0 or head_roll_deg != 0:
        return 'band', None, 'a head turn is not composed with the camera until expr.turn_head is built (fail closed)'
    m = _band_margin_deg(yaw_deg, pitch_deg, st['band'])       # the input and the band are checked above
    if m == 0.0:
        return 'band', 0.0, 'inside the H3 band'
    if m < st['min_margin']:
        return 'margin', m, 'within the H3 margin'
    return 'clear', m, ''


def band_margin_deg(yaw_deg, pitch_deg, band):
    """The great-circle angle in degrees (float64) from the direction (yaw, pitch) to the nearest direction of the
    closed band band = (yaw_lo, yaw_hi, pitch_max), mirrored: yaw_lo <= |yaw| <= yaw_hi at |pitch| <= pitch_max; 0.0
    inside (_band_margin_deg). It checks first, as the registration's camera.normalisation says, and raises ValueError
    (fail closed) on: a yaw or pitch that is a bool, not a number (int or float) or not finite; a pitch outside
    [-90, 90]; a band that is not of the registered form (a tuple or list of three finite numbers, not bools, with
    0 <= yaw_lo < yaw_hi <= 180 and 0 < pitch_max < 90); and any input while the registration, its list or TS12's
    files cannot be checked (_load_h3). Yaw is normalised to (-180, 180]."""
    st, why = _h3()
    if st is None:
        raise ValueError(why + ' (fail closed)')
    if not (_finite(yaw_deg) and _finite(pitch_deg)):
        raise ValueError('yaw or pitch is missing or not a finite number (fail closed)')
    if not -90.0 <= pitch_deg <= 90.0:
        raise ValueError('pitch outside [-90, 90] (fail closed)')
    if not _band_form(band):
        raise ValueError('the band is not (yaw_lo, yaw_hi, pitch_max) of the registered form (fail closed)')
    return _band_margin_deg(yaw_deg, pitch_deg, band)


def _band_form(band):
    """Is band = (yaw_lo, yaw_hi, pitch_max) of the registered form: a tuple or list of three finite numbers (not
    bools), 0 <= yaw_lo < yaw_hi <= 180 and 0 < pitch_max < 90?"""
    return (isinstance(band, (tuple, list)) and len(band) == 3 and all(_finite(v) for v in band)
            and 0.0 <= band[0] < band[1] <= 180.0 and 0.0 < band[2] < 90.0)


def _band_margin_deg(yaw_deg, pitch_deg, band):
    """band_margin_deg's geometry, unchecked: callers check the input first (band_margin_deg, view_zone). Yaw is
    normalised to (-180, 180]; pitch is an elevation in [-90, 90]. A direction is (cos p cos y, cos p sin y, sin p); the
    nearest point of the band lies at a corner, on a parallel edge at the view's own yaw, or at the foot of the
    perpendicular on a meridian edge (registration, camera.margin)."""
    ylo, yhi, pm = (float(v) for v in band)
    y, p = _norm_yaw(float(yaw_deg)), float(pitch_deg)
    return min(_side_margin(y, p, ylo, yhi, pm), _side_margin(y, p, -yhi, -ylo, pm))


def _side_margin(y, p, ylo, yhi, pm):
    if ylo <= y <= yhi and -pm <= p <= pm:
        return 0.0
    x = _unit(y, p)
    cands = [_angle(x, _unit(yc, pc)) for yc in (ylo, yhi) for pc in (-pm, pm)]
    if ylo <= y <= yhi:
        cands += [abs(p - pm), abs(p + pm)]
    for ym in (ylo, yhi):
        s = math.cos(math.radians(p)) * math.cos(math.radians(y - ym))
        if s > 0.0:
            e = math.degrees(math.atan2(math.sin(math.radians(p)), s))
            if -pm <= e <= pm:
                cands.append(_angle(x, _unit(ym, e)))
    return min(cands)


def _norm_yaw(y):
    y = math.fmod(y, 360.0)
    if y > 180.0:
        y -= 360.0
    elif y <= -180.0:
        y += 360.0
    return y


def _unit(y, p):
    y, p = math.radians(y), math.radians(p)
    return math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)


def _angle(a, b):
    cx, cy, cz = a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]
    return math.degrees(math.atan2(math.sqrt(cx * cx + cy * cy + cz * cz), a[0] * b[0] + a[1] * b[1] + a[2] * b[2]))


def _finite(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return False
    try:
        return math.isfinite(x)
    except OverflowError:
        return False


if __name__ == '__main__':
    n = counts()
    recs, why_p = people()
    fz, why_f = frozen_md5s()
    clr, why_c = cleared()
    print('pooled', n['pooled'], n['why'])
    print('offered', n['offered'], 'by class', n['offered_by_class'])
    print('people_detect.json', PEOPLE_DETECT, 'sha256', PEOPLE_DETECT_SHA256[:16] + '...',
          f'{len(recs)} records' if recs is not None else why_p)
    print('frozen stats', FROZEN_STATS, 'sha256', FROZEN_STATS_SHA256[:16] + '...',
          f'{len(fz)} ids' if fz is not None else why_f)
    print('user-cleared entries', len(clr) if clr is not None else why_c)
    st, why_h = _h3()
    print('H3 reserve', f"{len(st['held'])} ids in {len(st['groups'])} groups, {len(st['counted'])} counted"
          if st is not None else why_h)
