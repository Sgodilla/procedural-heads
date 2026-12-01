"""G17 (R2 plan v2, package TS1): the people detector's flag in the one HDRI rule, serverlib/hdri_rule.py.

- offered() refuses people_detected True from the pinned people_detect.json (sha256 de3dc2db...), keyed by id plus md5
  (the frozen stats' md5 for the id, the caller's md5= and a catalogue entry's md5), and fails closed on a missing
  file, a sha256 mismatch, a missing or null record, a flag that is not a bool, a missing or ambiguous frozen md5, or
  an md5 mismatch. The record's class and place class are each compared with the entry's, and the record's own copy
  of a tag refuses its id whatever an injected catalogue says.
- 352 offered: park_nature 192, beach_mountain 94, studio 40, night 16, home 9, office 1. The interim classes stay out
  explicitly: wired literally ("until people_detected exists"), the count would be 429.
- The offered set equals e10/e10_plan.ok_hdris() id for id, and an independent re-derivation from the JSON files.
- USER_CLEARED is pinned and empty; an entry re-admits exactly its id and md5 (list A the detector flag, list B the
  interim class), never a tag; a list off its pin, or a malformed one, refuses every id.
- Mutants of the rule (MUTANTS: the flag ignored, the interim classes wired literally, no md5, sha256, prereg, class
  or pin check, a missing record or a null flag let through, a real catalogue taken for a made-up one, the tag
  ignored; the round-1 review's eleven, ids r_*, with its exact texts; the fix round's six on the made-up branch)
  each fail every check listed for them.
- dataengine/exporter.check_hdris refuses a record that sets, or whose task names, a detector-flagged HDRI.
- A wholly made-up catalogue (the exporter self-test's 'open_field') is judged by the catalogue checks, and refuses
  an md5= (a made-up id names no file), a pool other than True, and a class or place_class that is not a str (only a
  night entry must give a place_class). A catalogue holding any id the pinned files name (a real id the pool leaves
  out, an id only the detector file or the frozen stats name) is real. offered_ids() and counts() judge the
  catalogue they are given.
Every path global of the rule (CATALOGUE, PEOPLE_DETECT, FROZEN_STATS), of e10_plan (PEOPLE, PV2, HDRI_DIR) and of the
mh_env modules e10_plan imports (env_draw.DEFAULT_CATALOGUE, env_stats.FROZEN_DIR and CACHE_DIR) points into the test's
own temp dir, and each setUp asserts it. The pinned files are read once per process, read-only: their bytes are copied
into each test's temp dir and parsed for the test's own re-derivation. No image is opened. A copy of the prototype
without serverlib/ (tests/mutate.py's snapshot) skips this module; a machine without the D: data skips its tests.

    nice -n 19 ~/venvs/chargen-model/bin/python -I -B proto/tests/run_tests.py -k test_hdri_people_rule
"""
import collections
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import types
import unittest

TESTS = os.path.dirname(os.path.abspath(__file__))
PROTO = os.path.realpath(os.environ.get('PROTO_DIR') or os.path.dirname(TESTS))
PRIM = os.path.dirname(PROTO)
REPO = os.path.dirname(os.path.dirname(PRIM))
RULE = os.path.join(PRIM, 'serverlib', 'hdri_rule.py')
E10_PLAN = os.path.join(PRIM, 'e10', 'e10_plan.py')
EXPORTER = os.path.join(PRIM, 'dataengine', 'exporter.py')
if not os.path.isfile(RULE) and os.environ.get('PROTO_DIR'):
    raise unittest.SkipTest(f'{RULE} is not in this copy of the prototype (tests/mutate.py copies proto and '
                            'dataengine only)')

REAL = {'CATALOGUE': '/data/chargen_data/env_2026-11-11/hdri_catalogue.json',
        'PEOPLE_DETECT': '/data/chargen_data/people_detect_2026-11-11/people_detect.json',
        'FROZEN_STATS': '/data/chargen_data/env_2026-11-11/hdri_frozen/hdri_stats_frozen.json'}
WHAT = {'CATALOGUE': 'the HDRI catalogue', 'PEOPLE_DETECT': 'the people-detector record of the HDRIs',
        'FROZEN_STATS': 'the frozen HDRI statistics'}
PINS = {'PEOPLE_DETECT': 'de3dc2dbc6629e9d3dafb6bc4bfa40a8d38416b487bdee9b85c4353789594db5',
        'FROZEN_STATS': '84052ee12b11c19049ffe04d252beb99f594eaad04f3c4bf77ea75a56ccd02b6'}
PREREG = 'b49c50618f618cba40bde2333c2c8ac31731be87aad40190b61a156b6456b024'
EXPECT_BY_CLASS = {'beach_mountain': 94, 'home': 9, 'night': 16, 'office': 1, 'park_nature': 192, 'studio': 40}
EXPECT_WHY = {'offered': 352, 'people detected': 319, 'people flag': 2, 'interim class street': 40,
              'interim class public_indoor': 24, 'interim class cafe_shop': 7, 'interim class night/street': 6}
OFFERED_SHA256 = '33796274c260d2094878ff88f77079d6e39495b11a3627b037f400575ffdccc9'   # the sorted ids, '\n'-joined
EMPTY_SHA256 = hashlib.sha256(b'[]').hexdigest()
TAGS = ('people_tagged', 'people_visible', 'people_detected')    # the test's own copies: a mutant of the rule's
INTERIM = ('street', 'public_indoor', 'cafe_shop')                 # constants cannot move them
PATHS = ('CATALOGUE', 'PEOPLE_DETECT', 'FROZEN_STATS')
SELFTEST_CAT = {'open_field': {'pool': True, 'class': 'park_nature', 'info_flags': []},      # exporter.py's own
                'tagged_hall': {'pool': True, 'class': 'office', 'info_flags': ['people_tagged']},
                'main_street': {'pool': True, 'class': 'street', 'info_flags': []},
                'night_shop': {'pool': True, 'class': 'night', 'place_class': 'cafe_shop', 'info_flags': []},
                'not_pooled': {'pool': False, 'class': 'park_nature', 'info_flags': []}}
NO_RECORD = 'no people detector record (fail closed)'                  # the test's own copies of the rule's reasons
NO_FROZEN = 'no single frozen-stats md5 for this id to match the detector record (fail closed)'
NO_CATALOGUE = 'no HDRI catalogue to check against (fail closed)'
CLASS_DIFFERS = "class differs from the people detector record's (fail closed)"
MADE_UP_MD5 = 'md5= given for an id of a made-up catalogue (fail closed)'
MADE_UP_POOL = 'pool other than True for an id of a made-up catalogue (fail closed)'
MADE_UP_TYPES = 'class or place_class not a str for an id of a made-up catalogue (fail closed)'
_DATA = {}


def real(name):
    """The bytes of a pinned file, read once per process (read-only); SkipTest when it is not readable here."""
    if name not in _DATA:
        try:
            with open(REAL[name], 'rb') as f:
                _DATA[name] = f.read()
        except OSError as e:
            _DATA[name] = e
    v = _DATA[name]
    if isinstance(v, OSError):
        raise unittest.SkipTest(f'needs {WHAT[name]} (sha256-pinned): {REAL[name]} is not readable here '
                                f'({type(v).__name__}; fixed path)')
    return v


def parsed():
    """(catalogue entries, detector records by id, frozen md5 sets by id): the test's own parse of the pinned files."""
    if 'parsed' not in _DATA:
        cat = json.loads(real('CATALOGUE'))['entries']
        pd = {r['hdri_id']: r for r in json.loads(real('PEOPLE_DETECT'))['hdris']}
        fz = collections.defaultdict(set)
        for k, s in json.loads(real('FROZEN_STATS'))['stats'].items():
            if k.startswith('v3|'):
                fz[s['hdri_id']].add(s['md5'])
        _DATA['parsed'] = (cat, pd, dict(fz))
    return _DATA['parsed']


def header():
    """The detector file's own fields other than its records (n, n_flagged, provenance), parsed once."""
    if 'header' not in _DATA:
        _DATA['header'] = {k: v for k, v in json.loads(real('PEOPLE_DETECT')).items() if k != 'hdris'}
    return _DATA['header']


def tagged(e):
    return any(f in (e.get('info_flags') or []) for f in TAGS)


def is_interim(e):
    return e['class'] in INTERIM or (e['class'] == 'night' and e.get('place_class') in INTERIM)


def derive(interim=True):
    """{id: class} the rule should offer, re-derived from the three JSON files without the rule's code."""
    cat, pd, fz = parsed()
    out = {}
    for k in sorted(cat):
        e, r = cat[k], pd.get(k)
        if not e.get('pool') or tagged(e) or r is None or r.get('people_detected') is not False:
            continue
        if fz.get(k) != {r.get('md5')} or (interim and is_interim(e)):
            continue
        out[k] = e['class']
    return out


def pick(pred):
    """The first pooled id (in id order) with pred(entry, record): chosen by code from the JSON, never opened."""
    cat, pd, _ = parsed()
    for k in sorted(cat):
        if cat[k].get('pool') and isinstance(pd.get(k), dict) and pred(cat[k], pd[k]):
            return k
    raise AssertionError('no such HDRI in the pool')


def flagged_plain(cls=None):
    """A detector-flagged pooled id with no tag and no interim class (of class cls when given)."""
    return pick(lambda e, r: r['people_detected'] is True and not tagged(e) and not is_interim(e)
                and (cls is None or e['class'] == cls))


def offered_id(n=0):
    return sorted(derive())[n]


def sha256_of(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def under(path, root):
    try:
        path, root = os.path.realpath(path), os.path.realpath(root)
        return os.path.commonpath([path, root]) == root
    except (TypeError, ValueError):
        return False


def load_rule(source=None):
    """A fresh module object of serverlib/hdri_rule.py (or of a mutated source of it): its own globals and caches."""
    if source is None:
        with open(RULE, encoding='utf-8') as f:
            source = f.read()
    mod = types.ModuleType('ts01_hdri_rule')
    mod.__file__ = RULE
    exec(compile(source, RULE, 'exec'), mod.__dict__)
    return mod


def load_path(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def set_cleared(R, entries):
    """USER_CLEARED with its pin updated, as a reviewed commit of a user answer would set it."""
    R.USER_CLEARED = list(entries)
    R.USER_CLEARED_SHA256 = hashlib.sha256(json.dumps(list(entries), sort_keys=True, separators=(',', ':'))
                                           .encode('utf-8')).hexdigest()


def entry(hid, lst, md5=None):
    return {'hdri_id': hid, 'md5': md5 or parsed()[1][hid]['md5'], 'list': lst, 'answered': 'test, no user answer',
            'source': 'proto/tests/test_hdri_people_rule.py'}


def made_up_entry(**kw):
    """A well-formed entry of a made-up catalogue (no file field), changed by kw."""
    return dict({'pool': True, 'class': 'park_nature', 'place_class': 'park_nature', 'info_flags': []}, **kw)


def without(e, key):
    return {k: v for k, v in e.items() if k != key}


def _record(d, hid):
    return next(r for r in d['hdris'] if isinstance(r, dict) and r['hdri_id'] == hid)


def _variant(tc, R, name, edit, fname):
    """A copy of pinned file `name` changed by edit(dict) in the test's temp dir, pinned in R (the sha256 the change
    gives), so that only the change is tested. Each variant has its own file name, and the rule keys its caches by
    path and pin, so the other files stay read (no clear_caches: it would read them all again; a cache that ignored the
    path would serve the old file, and the variant checks would fail)."""
    d = json.loads(real(name))
    edit(d)
    raw = json.dumps(d).encode('utf-8')
    p = os.path.join(tc.tmp, fname)
    with open(p, 'wb') as f:
        f.write(raw)
    setattr(R, name, p)
    setattr(R, name + '_SHA256', hashlib.sha256(raw).hexdigest())
    tc.assertTrue(under(getattr(R, name), tc.tmp))


def _people_variant(tc, R, edit, fname):
    _variant(tc, R, 'PEOPLE_DETECT', edit, fname)


def _frozen_variant(tc, R, edit, fname):
    _variant(tc, R, 'FROZEN_STATS', edit, fname)


# ------------------------------------------------------------------------------------------------ checks
# Each check takes the test case and a rule module whose paths point at the test's copies; it raises AssertionError
# when the rule gets something wrong. The tests run every check on the real rule; the Mutants tests run them on
# mutants and require each mutant to fail every check listed for it.
def check_counts(tc, R):
    """352 offered, by class and by reason; the exact id set; equal to the independent re-derivation."""
    n = R.counts()
    tc.assertEqual((n['pooled'], n['offered']), (750, 352))
    tc.assertEqual(n['offered_by_class'], EXPECT_BY_CLASS)
    tc.assertEqual(n['why'], EXPECT_WHY)
    ids = R.offered_ids()
    tc.assertEqual(hashlib.sha256('\n'.join(sorted(ids)).encode()).hexdigest(), OFFERED_SHA256)
    tc.assertEqual(ids, derive())


def check_flag(tc, R):
    """Every detector-flagged pooled id is refused; every untagged, non-interim id the detector cleared is offered."""
    cat, pd, _ = parsed()
    n_flagged = 0
    for k, r in sorted(pd.items()):
        ok, why = R.offered(k)
        if r['people_detected'] is True:
            n_flagged += 1
            tc.assertFalse(ok, k)
            tc.assertIn(why, ('people detected', 'people flag'), k)
        elif not is_interim(cat[k]) and not tagged(cat[k]):
            tc.assertEqual((ok, why), (True, ''), k)
    tc.assertEqual(n_flagged, header()['n_flagged'])


def check_interim(tc, R):
    """The interim classes stay out explicitly: the 77 interim ids the detector cleared are refused for their class;
    without that rule (the literal 'until people_detected' wiring) the count would be 429."""
    lit = derive(interim=False)
    tc.assertEqual(len(lit), 429)
    extra = sorted(set(lit) - set(derive()))
    tc.assertEqual(len(extra), 77)
    for k in extra:
        ok, why = R.offered(k)
        tc.assertFalse(ok, k)
        tc.assertTrue(why.startswith('interim class '), (k, why))
    tc.assertEqual(len(R.offered_ids()), 352)


def check_sha(tc, R):
    """A detector file or frozen stats file that is not the pinned one (one byte more) refuses every id."""
    good = offered_id()
    for name in ('PEOPLE_DETECT', 'FROZEN_STATS'):
        p = os.path.join(tc.tmp, name.lower() + '_plus_one_byte.json')
        with open(p, 'wb') as f:
            f.write(real(name) + b'\n')
        old = getattr(R, name)
        setattr(R, name, p)                  # a new path: a new cache key (see _variant)
        tc.assertTrue(under(getattr(R, name), tc.tmp))
        ok, why = R.offered(good)
        tc.assertFalse(ok, name)
        tc.assertIn('sha256', why)
        tc.assertEqual(R.offered_ids(), {}, name)
        setattr(R, name, old)
    tc.assertEqual(R.offered(good), (True, ''))


def check_prereg(tc, R):
    """A detector file made under another rule than the pre-registered one refuses every id."""
    def edit(d):
        d['provenance']['prereg']['sha256'] = '0' * 64
    _people_variant(tc, R, edit, 'people_other_prereg.json')
    ok, why = R.offered(offered_id())
    tc.assertFalse(ok)
    tc.assertIn('pre-registered', why)


def check_missing_record(tc, R):
    """An id whose record is missing from the (re-pinned) detector file is refused; the others are unchanged."""
    gone, kept = offered_id(0), offered_id(1)

    def drop(d):
        d['hdris'] = [r for r in d['hdris'] if r['hdri_id'] != gone]
        d['n'] = len(d['hdris'])
    _people_variant(tc, R, drop, 'people_without_one_record.json')
    ok, why = R.offered(gone)
    tc.assertFalse(ok)
    tc.assertIn('no people detector record', why)
    tc.assertEqual(R.offered(kept), (True, ''))
    tc.assertEqual(len(R.offered_ids()), 351)


def check_null_record(tc, R):
    """A record whose flag is null, missing, a string or a number is refused; a null record row refuses the file."""
    hid, other = offered_id(0), offered_id(1)
    for label, val in (('null', None), ('missing', KeyError), ('a string', 'false'), ('zero', 0)):
        def edit(d, val=val):
            r = _record(d, hid)
            if val is KeyError:
                del r['people_detected']
            else:
                r['people_detected'] = val
        _people_variant(tc, R, edit, f'people_flag_{label.replace(" ", "_")}.json')
        ok, why = R.offered(hid)
        tc.assertFalse(ok, label)
        tc.assertIn('fail closed', why, label)
        tc.assertEqual(R.offered(other), (True, ''), label)

    def null_row(d):
        d['hdris'] = [None if r['hdri_id'] == hid else r for r in d['hdris']]
    _people_variant(tc, R, null_row, 'people_null_row.json')
    tc.assertFalse(R.offered(hid)[0])
    tc.assertFalse(R.offered(other)[0])


def check_md5(tc, R):
    """Keyed by id plus md5: the caller's md5, the frozen stats' md5 and an entry's md5 must equal the record's."""
    hid = offered_id()
    m = parsed()[1][hid]['md5']
    tc.assertEqual(R.offered(hid, md5=m), (True, ''))
    ok, why = R.offered(hid, md5='0' * 32)
    tc.assertFalse(ok)
    tc.assertIn('md5 differs', why)
    cat = dict(R.catalogue())
    cat[hid] = dict(cat[hid], md5='f' * 32)
    tc.assertFalse(R.offered(hid, cat)[0], 'a catalogue entry md5 that differs')
    cat[hid] = dict(cat[hid], md5=m)
    tc.assertEqual(R.offered(hid, cat), (True, ''))

    def det_md5(d):
        _record(d, hid)['md5'] = 'e' * 32
    _people_variant(tc, R, det_md5, 'people_md5_changed.json')
    tc.assertFalse(R.offered(hid)[0], 'detector md5 differs from the frozen md5')

    def no_md5(d):
        del _record(d, hid)['md5']
    _people_variant(tc, R, no_md5, 'people_md5_missing.json')
    ok, why = R.offered(hid)
    tc.assertFalse(ok)
    tc.assertIn('no md5', why)
    R.PEOPLE_DETECT, R.PEOPLE_DETECT_SHA256 = os.path.join(tc.tmp, 'people_detect.json'), PINS['PEOPLE_DETECT']
    tc.assertEqual(R.offered(hid), (True, ''))

    def fz_md5(d):
        for s in d['stats'].values():
            if s['hdri_id'] == hid:
                s['md5'] = 'd' * 32
    _frozen_variant(tc, R, fz_md5, 'frozen_md5_changed.json')
    ok, why = R.offered(hid)
    tc.assertFalse(ok)
    tc.assertIn('md5 differs', why)


def check_class(tc, R):
    """A catalogue entry whose class or place class is not the detector record's is refused."""
    hid = offered_id()
    cat = dict(R.catalogue())
    other = 'beach_mountain' if cat[hid]['class'] != 'beach_mountain' else 'park_nature'
    cat[hid] = dict(cat[hid], **{'class': other, 'place_class': other})
    ok, why = R.offered(hid, cat)
    tc.assertFalse(ok)
    tc.assertIn('class differs', why)


def check_cleared_pin(tc, R):
    """A user-cleared list that does not match its pin refuses every id, even with a well-formed entry."""
    flagged = flagged_plain()
    R.USER_CLEARED = [entry(flagged, 'A')]
    ok, why = R.offered(offered_id())
    tc.assertFalse(ok)
    tc.assertIn('does not match its pin', why)
    tc.assertFalse(R.offered(flagged)[0])
    tc.assertEqual(R.offered_ids(), {})


def check_made_up(tc, R):
    """A wholly made-up catalogue is judged by the catalogue checks alone; a catalogue that holds one real id, or an
    entry with a Poly Haven file field, gets every check (a made-up id there has no record: refused)."""
    cat, pd, fz = parsed()
    tc.assertFalse(set(SELFTEST_CAT) & (set(cat) | set(pd) | set(fz)), 'the self-test ids must be made up')
    sc = SELFTEST_CAT
    tc.assertEqual(R.offered('open_field', sc), (True, ''))
    tc.assertEqual(R.offered('tagged_hall', sc), (False, 'people flag'))
    tc.assertEqual(R.offered('main_street', sc), (False, 'interim class street'))
    tc.assertEqual(R.offered('night_shop', sc), (False, 'interim class night/cafe_shop'))
    tc.assertEqual(R.offered('not_pooled', sc), (False, 'not a pooled id'))
    real_id = offered_id()
    mixed = dict(sc, **{real_id: cat[real_id]})
    ok, why = R.offered('open_field', mixed)
    tc.assertFalse(ok)
    tc.assertIn('no people detector record', why)
    tc.assertEqual(R.offered(real_id, mixed), (True, ''))
    filed = dict(sc, open_field=dict(sc['open_field'], files_hash='0123abcd'))
    tc.assertFalse(R.offered('open_field', filed)[0])
    R.PEOPLE_DETECT = os.path.join(tc.tmp, 'no_such_people_detect.json')
    tc.assertFalse(R.offered('open_field', sc)[0], 'no detector file: made-up ids are refused too')


# The round-1 review's guards (F2; its cases in rev1/scripts/probe_survivors.py) and the fix round's (F1).
def check_list_B_md5(tc, R):
    """A list-B entry re-admits its interim id only for the detector record's md5 (the file the user viewed)."""
    b = pick(lambda e, r: r['people_detected'] is False and not tagged(e) and is_interim(e))
    tc.assertNotEqual(parsed()[1][b]['md5'], 'a' * 32)
    set_cleared(R, [entry(b, 'B', md5='a' * 32)])
    ok, why = R.offered(b)
    tc.assertFalse(ok, 'another md5: not the file the user saw')
    tc.assertTrue(why.startswith('interim class '), why)
    set_cleared(R, [entry(b, 'B')])
    tc.assertEqual(R.offered(b), (True, ''))


def check_place_class(tc, R):
    """The place class alone is compared with the record's: a night HDRI with a street place, re-labelled park_nature
    in an injected catalogue, is refused (else it would leave the interim classes), and so is an offered id whose place
    class alone is changed."""
    cat = parsed()[0]
    ns = pick(lambda e, r: r['people_detected'] is False and not tagged(e) and e['class'] == 'night'
              and e.get('place_class') in INTERIM)
    tc.assertTrue(R.offered(ns)[1].startswith('interim class night/'), ns)
    tc.assertEqual(R.offered(ns, {ns: dict(cat[ns], place_class='park_nature')}), (False, CLASS_DIFFERS))
    hid = next(k for k in sorted(derive()) if cat[k]['class'] != 'night')
    tc.assertEqual(R.offered(hid, {hid: dict(cat[hid], place_class='street')}), (False, CLASS_DIFFERS))


def check_made_up_listing(tc, R):
    """A catalogue injected with a real id the pool leaves out (pool set True, no file field) is not made up: the id is
    in mh_env's catalogue, so every check applies, and it has no detector record (refused). All 247 such ids."""
    cat, pd, _ = parsed()
    left_out = sorted(k for k in cat if not cat[k].get('pool'))
    tc.assertEqual(len(left_out), 247)
    for k in left_out:
        tc.assertNotIn(k, pd)
        tc.assertEqual(R.offered(k, {k: made_up_entry()}), (False, NO_RECORD), k)


def check_record_tags(tc, R):
    """Nothing lifts a tag: the detector record's own copy of it refuses a tagged id whose injected entry (alone, or
    in a copy of the whole catalogue) has its tags stripped, even with list A and list B entries for the id."""
    cat = parsed()[0]
    tg = pick(lambda e, r: tagged(e) and tagged(r))
    set_cleared(R, [entry(tg, 'A'), entry(tg, 'B')])
    tc.assertEqual(R.offered(tg, {tg: dict(cat[tg], info_flags=[])}), (False, 'people flag'))
    tc.assertEqual(R.offered(tg, {k: dict(v, info_flags=[]) for k, v in cat.items()}), (False, 'people flag'))


def check_frozen_ambiguous(tc, R):
    """An id with two md5s in a (re-pinned) frozen-stats copy is ambiguous: refused (fail closed); the others stay."""
    hid, other = offered_id(0), offered_id(1)
    tc.assertLess(parsed()[1][hid]['md5'], 'f' * 32)    # so a rule that took the smaller md5 would match the record

    def two_md5s(d):
        k0 = next(k for k, s in d['stats'].items() if k.startswith('v3|') and s.get('hdri_id') == hid)
        d['stats'][k0 + '|second'] = dict(d['stats'][k0], md5='f' * 32)
    _frozen_variant(tc, R, two_md5s, 'frozen_two_md5s.json')
    tc.assertEqual(R.offered(hid), (False, NO_FROZEN))
    tc.assertEqual(R.offered(other), (True, ''))
    tc.assertEqual(len(R.offered_ids()), 351)


def check_frozen_missing(tc, R):
    """An id that a (re-pinned) frozen-stats copy does not hold is refused (fail closed), never looked up; the others
    stay."""
    hid, other = offered_id(0), offered_id(1)

    def drop(d):
        d['stats'] = {k: s for k, s in d['stats'].items() if s.get('hdri_id') != hid}
    _frozen_variant(tc, R, drop, 'frozen_without_one_id.json')
    tc.assertEqual(R.offered(hid), (False, NO_FROZEN))
    tc.assertEqual(R.offered(other), (True, ''))
    tc.assertEqual(len(R.offered_ids()), 351)


def check_unreadable_tags(tc, R):
    """Info flags that cannot be read (a number) count as a tag (fail closed): on a made-up entry, and on an offered
    id in an injected copy."""
    tc.assertEqual(R.offered('made_up_x', {'made_up_x': made_up_entry(info_flags=5)}), (False, 'people flag'))
    hid = offered_id()
    tc.assertEqual(R.offered(hid, {hid: dict(parsed()[0][hid], info_flags=5)}), (False, 'people flag'))


def check_offered_ids_entries(tc, R):
    """offered_ids(entries) judges each id against the catalogue it is given: a made-up one, and a copy of mh_env's
    with one offered id re-classed as street."""
    tc.assertEqual(R.offered_ids(SELFTEST_CAT), {'open_field': 'park_nature'})
    hid = offered_id()
    cat = dict(R.catalogue())
    cat[hid] = dict(cat[hid], **{'class': 'street', 'place_class': 'street'})
    want = derive()
    del want[hid]
    tc.assertEqual(R.offered_ids(cat), want)


def check_counts_entries(tc, R):
    """counts(entries) counts over the catalogue it is given (exporter.py's made-up one)."""
    tc.assertEqual(R.counts(SELFTEST_CAT), {
        'pooled': 4, 'offered': 1, 'offered_by_class': {'park_nature': 1},
        'why': {'offered': 1, 'people flag': 1, 'interim class street': 1, 'interim class night/cafe_shop': 1}})


def check_listing(tc, R):
    """The pinned listing is every id the three files name: an id that only a (re-pinned) frozen-stats copy names, or
    only a (re-pinned) detector file, makes an injected catalogue that holds it real (every check applies)."""
    cat, pd, fz = parsed()
    tc.assertFalse({'ts01_frozen_only', 'ts01_detector_only'} & (set(cat) | set(pd) | set(fz)))

    def one_more_frozen(d):
        s0 = next(s for k, s in d['stats'].items() if k.startswith('v3|'))
        d['stats']['v3|ts01_frozen_only'] = dict(s0, hdri_id='ts01_frozen_only')
    _frozen_variant(tc, R, one_more_frozen, 'frozen_one_more_id.json')
    tc.assertEqual(R.offered('ts01_frozen_only', {'ts01_frozen_only': made_up_entry()}), (False, NO_RECORD))

    def one_more_record(d):
        d['hdris'].append({'hdri_id': 'ts01_detector_only', 'md5': '0' * 32, 'people_detected': False,
                           'class': 'park_nature', 'place_class': 'park_nature', 'info_flags': []})
        d['n'] += 1
    _people_variant(tc, R, one_more_record, 'people_one_more_id.json')
    mixed = {'ts01_detector_only': made_up_entry(), 'open_field': SELFTEST_CAT['open_field']}
    tc.assertEqual(R.offered('open_field', mixed), (False, NO_RECORD))
    tc.assertEqual(R.offered('open_field', SELFTEST_CAT), (True, ''), 'a wholly made-up catalogue is still made up')


def check_catalogue_not_mapping(tc, R):
    """A catalogue file whose entries is not a mapping (a list of the ids) cannot be read as one: every id is refused
    for want of a catalogue, and made-up ids too (the pinned listing cannot be read)."""
    p = os.path.join(tc.tmp, 'catalogue_entries_a_list.json')
    with open(p, 'w', encoding='utf-8') as f:
        json.dump({'entries': sorted(parsed()[0])}, f)
    R.CATALOGUE = p                                       # a new path: a new cache key
    tc.assertTrue(under(R.CATALOGUE, tc.tmp))
    tc.assertIsNone(R.catalogue())
    tc.assertEqual(R.offered(offered_id()), (False, NO_CATALOGUE))
    tc.assertEqual(R.offered('open_field', SELFTEST_CAT), (False, NO_RECORD))
    tc.assertEqual((R.offered_ids(), R.counts()['offered']), ({}, 0))


def check_made_up_md5(tc, R):
    """An id of a made-up catalogue names no file: md5= given with it refuses it, whatever the md5 (a flagged file's,
    an offered file's, not an md5, empty); without md5= the same id is offered."""
    pd = parsed()[1]
    for label, m in (('a flagged file', pd[flagged_plain()]['md5']), ('an offered file', pd[offered_id()]['md5']),
                     ('not an md5', 'nothex'), ('empty', '')):
        tc.assertEqual(R.offered('open_field', SELFTEST_CAT, md5=m), (False, MADE_UP_MD5), label)
    tc.assertEqual(R.offered('open_field', SELFTEST_CAT), (True, ''))


def check_made_up_pool(tc, R):
    """A made-up catalogue's entry is pooled only with pool exactly True: 'yes', 1 or [True] refuse it; a false pool is
    not pooled at all."""
    for v in ('yes', 1, [True]):
        tc.assertEqual(R.offered('made_up_x', {'made_up_x': made_up_entry(pool=v)}), (False, MADE_UP_POOL), repr(v))
    for v in (False, 0, None):
        tc.assertEqual(R.offered('made_up_x', {'made_up_x': made_up_entry(pool=v)}), (False, 'not a pooled id'))
    tc.assertEqual(R.offered('made_up_x', {'made_up_x': made_up_entry()}), (True, ''))


def check_made_up_types(tc, R):
    """A made-up catalogue's entry needs a str class and a str place_class; only an entry of another class than night
    may leave place_class out (check 4 reads it for night alone; exporter.py's entries leave it out)."""
    bad = {'class a list': made_up_entry(**{'class': ['street']}), 'class None': made_up_entry(**{'class': None}),
           'no class': without(made_up_entry(), 'class'),
           'night, place_class a list': made_up_entry(**{'class': 'night', 'place_class': ['street']}),
           'place_class a number': made_up_entry(place_class=5), 'place_class None': made_up_entry(place_class=None),
           'night, no place_class': without(made_up_entry(**{'class': 'night'}), 'place_class')}
    for label, e in bad.items():
        tc.assertEqual(R.offered('made_up_x', {'made_up_x': e}), (False, MADE_UP_TYPES), label)
    good = {"no place_class (exporter.py's open_field)": SELFTEST_CAT['open_field'],
            'night, park_nature place': made_up_entry(**{'class': 'night'})}
    for label, e in good.items():
        tc.assertEqual(R.offered('made_up_x', {'made_up_x': e}), (True, ''), label)


# ------------------------------------------------------------------------------------------------ mutants
# Literal replacements in serverlib/hdri_rule.py, each applied exactly once (else the mutant is stale and the test
# fails), and the checks each must fail. Ids r_* are the round-1 review's (rev1/scripts/mutants.py, exact texts); the
# made_up_* ones are the fix round's (F1).
_MADE_UP_PLACE = "        place = e.get('place_class') if ('place_class' in e or e.get('class') == 'night') else ''\n"
_MADE_UP_TYPES = "        if not (isinstance(e.get('class'), str) and isinstance(place, str)):\n"
MUTANTS = [
    ('flag_ignored', 'the people_detected flag is ignored', "        flag = rec.get('people_detected')\n",
     "        flag = False\n", (check_counts, check_flag)),
    ('interim_literal', "the interim classes wired 'until people_detected exists' (429)", "    if interim(e):\n",
     "    if False:\n", (check_counts, check_interim)),
    ('night_place_ignored', "a night HDRI's interim place class is ignored",
     "    return e.get('class') in INTERIM or (e.get('class') == 'night' and e.get('place_class') in INTERIM)\n",
     "    return e.get('class') in INTERIM\n", (check_counts, check_interim)),
    ('md5_unchecked', 'no md5 is compared', "            if got is not None and got != r5:\n",
     "            if False:\n", (check_md5,)),
    ('sha_unchecked', 'the sha256 pins are not compared', "    if got != sha256:\n", "    if False:\n", (check_sha,)),
    ('prereg_unchecked', "the detector file's prereg is not compared", "        if prereg != PEOPLE_PREREG_SHA256:\n",
     "        if False:\n", (check_prereg,)),
    ('missing_record_passes', 'a missing record is taken for a made-up id',
     "    if rec is None and hdri_id not in recs and entries is not None and made_up(cat) is True:\n",
     "    if rec is None:\n", (check_missing_record,)),
    ('null_flag_passes', 'a null or missing flag counts as cleared', "        elif flag is not False:\n",
     "        elif flag is not False and flag is not None:\n", (check_null_record,)),
    ('class_unchecked', "the entry's class is not compared with the record's",
     "        if (e.get('class'), e.get('place_class')) != (rec.get('class'), rec.get('place_class')):\n",
     "        if False:\n", (check_class,)),
    ('cleared_unpinned', "the user-cleared list's pin is not compared",
     "    if hashlib.sha256(canon.encode('utf-8')).hexdigest() != USER_CLEARED_SHA256:\n", "    if False:\n",
     (check_cleared_pin,)),
    ('any_injected_is_made_up', 'every injected catalogue counts as made up',
     "    return not any(k in real or (isinstance(e, dict) and any(f in e for f in FILE_KEYS)) for k, e in "
     "entries.items())\n", "    return True\n", (check_made_up,)),
    ('tag_ignored', "Poly Haven's people tag is ignored", "    if _tagged(e, rec if isinstance(rec, dict) else None):\n",
     "    if False:\n", (check_counts,)),
    ('r_tag_record_ignored', "the detector record's copy of the tags is ignored (catalogue tags only)",
     "    if _tagged(e, rec if isinstance(rec, dict) else None):\n", "    if _tagged(e):\n", (check_record_tags,)),
    ('r_listB_md5_unchecked', 'a list-B entry re-admits its id whatever the md5',
     "        if not (b is not None and r5 is not None and b['md5'] == r5):\n",
     "        if not (b is not None and r5 is not None):\n", (check_list_B_md5,)),
    ('r_madeup_listing_ignored', "made_up() ignores the pinned listing (file fields only)",
     "    return not any(k in real or (isinstance(e, dict) and any(f in e for f in FILE_KEYS)) for k, e in "
     "entries.items())\n",
     "    return not any((isinstance(e, dict) and any(f in e for f in FILE_KEYS)) for k, e in entries.items())\n",
     (check_made_up_listing,)),
    ('r_frozen_ambiguity_ignored', 'an id with two frozen md5s takes one of them',
     "    return {h: (next(iter(m)) if len(m) == 1 else None) for h, m in seen.items()}, ''\n",
     "    return {h: sorted(m)[0] for h, m in seen.items()}, ''\n", (check_frozen_ambiguous,)),
    ('r_frozen_missing_unchecked', 'an id without a frozen md5 is not refused first',
     "        if fz.get(hdri_id) is None:\n", "        if False:\n", (check_frozen_missing, check_frozen_ambiguous)),
    ('r_offered_ids_ignores_entries', 'offered_ids() judges against the real catalogue whatever entries is',
     "    return {k: cat[k].get('class') for k in sorted(cat) if offered(k, entries)[0]}\n",
     "    return {k: cat[k].get('class') for k in sorted(cat) if offered(k)[0]}\n", (check_offered_ids_entries,)),
    ('r_counts_ignores_entries', 'counts() judges against the real catalogue whatever entries is',
     "    res = {k: offered(k, entries) for k in pool}\n", "    res = {k: offered(k) for k in pool}\n",
     (check_counts_entries,)),
    ('r_place_class_not_compared', "only the class, not the place class, is compared with the record's",
     "        if (e.get('class'), e.get('place_class')) != (rec.get('class'), rec.get('place_class')):\n",
     "        if e.get('class') != rec.get('class'):\n", (check_place_class,)),
    ('r_unreadable_tags_pass', 'info flags that cannot be read count as no tag',
     "            return True                       # flags that cannot be read count as a tag (fail closed)\n",
     "            return False\n", (check_unreadable_tags,)),
    ('r_catalogue_any_type', "a catalogue file whose entries is not a mapping is used anyway",
     "            _CACHE[key] = entries if isinstance(entries, dict) else None\n",
     "            _CACHE[key] = entries\n", (check_catalogue_not_mapping,)),
    ('r_listing_cat_only', "the pinned listing is the catalogue only (detector and frozen ids not counted)",
     "    return set(cat) | set(recs) | set(fz)\n", "    return set(cat)\n", (check_listing,)),
    ('made_up_md5_ignored', 'md5= given for an id of a made-up catalogue is ignored', "        if md5 is not None:\n",
     "        if False:\n", (check_made_up_md5,)),
    ('made_up_pool_truthy', "a made-up catalogue's entry with a truthy pool other than True counts as pooled",
     "        if e.get('pool') is not True:\n", "        if False:\n", (check_made_up_pool,)),
    ('made_up_types_unchecked', "a made-up catalogue's class and place_class are not checked for type", _MADE_UP_TYPES,
     "        if False:\n", (check_made_up_types,)),
    ('made_up_place_type_unchecked', "only a made-up catalogue's class is checked for type", _MADE_UP_TYPES,
     "        if not isinstance(e.get('class'), str):\n", (check_made_up_types,)),
    ('made_up_class_type_unchecked', "only a made-up catalogue's place_class is checked for type", _MADE_UP_TYPES,
     "        if not isinstance(place, str):\n", (check_made_up_types,)),
    ('made_up_night_place_optional', 'a made-up night entry may leave out its place_class', _MADE_UP_PLACE,
     "        place = e.get('place_class') if 'place_class' in e else ''\n", (check_made_up_types,)),
]


class RuleCase(unittest.TestCase):
    """setUp: a fresh rule module whose every path global points at a copy of its pinned file in this test's own temp
    dir (asserted here, in every test's setUp); the real files are only read."""

    def setUp(self):
        self.tmp = os.path.realpath(tempfile.mkdtemp(prefix='cg-ts01-hdri-'))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.R = self.fresh()

    def fresh(self, source=None):
        R = load_rule(source)
        for name in PATHS:
            self.assertEqual(getattr(R, name), REAL[name], f'{name}: the rule reads another file than the pinned one')
            p = os.path.join(self.tmp, os.path.basename(REAL[name]))
            if not os.path.exists(p):
                with open(p, 'wb') as f:
                    f.write(real(name))
            setattr(R, name, p)
        R.clear_caches()
        for name in PATHS:
            self.assertTrue(under(getattr(R, name), self.tmp), (name, getattr(R, name), self.tmp))
        return R


class PinnedFiles(RuleCase):
    def test_the_rule_reads_the_pinned_files(self):
        R = load_rule()
        self.assertEqual({n: getattr(R, n) for n in PATHS}, REAL)
        self.assertEqual((R.PEOPLE_DETECT_SHA256, R.FROZEN_STATS_SHA256, R.PEOPLE_PREREG_SHA256),
                         (PINS['PEOPLE_DETECT'], PINS['FROZEN_STATS'], PREREG))
        for name, pin in PINS.items():
            self.assertEqual(sha256_of(getattr(self.R, name)), pin, f'{REAL[name]} is not the pinned file')
        self.assertEqual(header()['provenance']['prereg']['sha256'], PREREG)

    def test_352_offered_by_class_and_reason(self):
        check_counts(self, self.R)

    def test_every_flagged_id_is_refused(self):
        check_flag(self, self.R)

    def test_interim_classes_stay_out_explicitly(self):
        check_interim(self, self.R)


class E10PlanParity(RuleCase):
    """e10/e10_plan.ok_hdris() (offered AND people_detected False, E10's own reading of the detector file), run with
    the rule under test and the test's copies, gives the same ids and classes as offered_ids()."""

    def setUp(self):
        super().setUp()
        saved_path, saved = list(sys.path), dict(sys.modules)
        self.addCleanup(self.restore, saved_path, saved)
        sys.modules['hdri_rule'] = self.R                # e10_plan's `import hdri_rule` gets the rule under test
        try:
            self.E = load_path(E10_PLAN, 'ts01_e10_plan')
        except ImportError as e:
            self.skipTest(f'e10_plan does not import here ({e})')
        self.assertIs(self.E.hdri_rule, self.R)
        for name in ('PEOPLE', 'PV2', 'HDRI_DIR'):
            self.assertTrue(getattr(self.E, name).startswith('/data/chargen_data/'), name)
        self.E.PEOPLE = self.R.PEOPLE_DETECT
        self.E.PV2 = os.path.join(self.tmp, 'pv2_not_used')
        self.E.HDRI_DIR = os.path.join(self.tmp, 'hdri_4k_not_used')
        for name in ('PEOPLE', 'PV2', 'HDRI_DIR'):
            self.assertTrue(under(getattr(self.E, name), self.tmp), name)
        D = self.E.D                                     # env_draw and its env_stats: ok_hdris() reads neither, but
        for mod, name, path in ((D, 'DEFAULT_CATALOGUE', self.R.CATALOGUE), (D.S, 'FROZEN_DIR', self.tmp),
                                (D.S, 'CACHE_DIR', os.path.join(self.tmp, 'hdri_cache_not_used'))):
            self.addCleanup(setattr, mod, name, getattr(mod, name))     # they may outlive this test in sys.modules
            setattr(mod, name, path)
            self.assertTrue(under(getattr(mod, name), self.tmp), name)

    @staticmethod
    def restore(saved_path, saved):
        sys.path[:] = saved_path
        for k in list(sys.modules):                  # the repo's modules only (numpy cannot load twice in a process)
            f = getattr(sys.modules[k], '__file__', None) or ''
            if k not in saved and (k == 'hdri_rule' or (f and under(f, REPO))):
                del sys.modules[k]
        sys.modules.update(saved)

    def test_offered_equals_e10_plan_ok_hdris(self):
        ok = self.E.ok_hdris()
        self.assertEqual(dict(sorted(ok.items())), self.R.offered_ids())
        self.assertEqual(collections.Counter(ok.values()), collections.Counter(EXPECT_BY_CLASS))
        self.assertEqual(hashlib.sha256('\n'.join(sorted(ok)).encode()).hexdigest(), OFFERED_SHA256)


class ExporterUsesTheRule(RuleCase):
    """dataengine/exporter.check_hdris calls this rule: a logged set_hdri or a task reference that names a
    detector-flagged HDRI drops the record; an offered one keeps it."""

    def setUp(self):
        super().setUp()
        self.E = load_path(EXPORTER, 'ts01_exporter')    # a private copy: test_exporter's module is untouched
        for k, v in vars(self.E).items():                # no data path of its own: code paths of this tree only
            if isinstance(v, str) and v.startswith('/'):
                self.assertTrue(under(v, REPO), (k, v))
        self.E._RULE[:] = [self.R]
        self.assertIs(self.E.hdri_rule(), self.R)
        for name in PATHS:
            self.assertTrue(under(getattr(self.E.hdri_rule(), name), self.tmp), name)

    @staticmethod
    def rec(h, task=None):
        return {'provenance': {'model': 'qwen3.8-27b', 'run_id': 'ts01', 'seed': 1}, 'task': task or {},
                'turns': [{'role': 'assistant', 'content': 'cg.env.set_hdri(...)'}],
                'server_calls': [{'turn': 0, 'name': 'env.set_hdri', 'args': {'hdri_id': h}}] if h else []}

    def test_the_exporter_loads_this_rule_file(self):
        E2 = load_path(EXPORTER, 'ts01_exporter_unpatched')
        R2 = E2.hdri_rule()                              # loads the module only; nothing is read
        self.assertIsNotNone(R2)
        self.assertEqual(os.path.realpath(R2.__file__), os.path.realpath(RULE))
        self.assertEqual({n: getattr(R2, n) for n in PATHS}, REAL)

    def test_flagged_hdri_drops_the_record(self):
        good, flagged = offered_id(), flagged_plain()
        self.assertEqual(self.E.check_hdris(self.rec(good)), (True, ''))
        ok, why = self.E.check_hdris(self.rec(flagged))
        self.assertFalse(ok)
        self.assertIn('people detected', why)
        ok, why = self.E.check_hdris(self.rec(None, task={'ref': {'env': {'class': 'home', 'hdri_id': flagged}}}))
        self.assertFalse(ok)
        self.assertIn('people detected', why)

    def test_no_detector_file_drops_every_hdri_record(self):
        self.R.PEOPLE_DETECT = os.path.join(self.tmp, 'no_such_people_detect.json')
        self.R.clear_caches()
        self.assertFalse(self.E.check_hdris(self.rec(offered_id()))[0])
        self.assertEqual(self.E.check_hdris(self.rec(None)), (True, ''), 'a record that sets no HDRI is not judged')


class FailClosed(RuleCase):
    def test_missing_detector_file_refuses_every_id(self):
        self.R.PEOPLE_DETECT = os.path.join(self.tmp, 'no_such_people_detect.json')
        self.R.clear_caches()
        ok, why = self.R.offered(offered_id())
        self.assertFalse(ok)
        self.assertIn('not readable', why)
        self.assertIn('fail closed', why)
        self.assertEqual(self.R.offered_ids(), {})
        self.assertEqual(self.R.counts()['offered'], 0)

    def test_missing_frozen_stats_refuse_every_id(self):
        self.R.FROZEN_STATS = os.path.join(self.tmp, 'no_such_frozen.json')
        self.R.clear_caches()
        self.assertFalse(self.R.offered(offered_id())[0])
        self.assertEqual(self.R.offered_ids(), {})

    def test_missing_catalogue_refuses_every_id(self):
        self.R.CATALOGUE = os.path.join(self.tmp, 'no_such_catalogue.json')
        self.R.clear_caches()
        self.assertEqual(self.R.offered(offered_id()), (False, 'no HDRI catalogue to check against (fail closed)'))
        self.assertEqual(self.R.offered_ids(), {})

    def test_files_off_their_sha256_refuse_every_id(self):
        check_sha(self, self.R)

    def test_detector_file_not_made_under_the_prereg_is_refused(self):
        check_prereg(self, self.R)

    def test_detector_file_whose_counts_do_not_add_up_is_refused(self):
        def repeated(d):
            d['hdris'].append(dict(d['hdris'][0]))
            d['n'] += 1
        for label, edit in (('n', lambda d: d.__setitem__('n', d['n'] + 1)),
                            ('n_flagged', lambda d: d.__setitem__('n_flagged', d['n_flagged'] - 1)),
                            ('a repeated id', repeated)):
            _people_variant(self, self.R, edit, f'people_bad_{label.replace(" ", "_")}.json')
            self.assertFalse(self.R.offered(offered_id())[0], label)

    def test_missing_record_refuses_that_id(self):
        check_missing_record(self, self.R)

    def test_null_record_or_flag_refuses(self):
        check_null_record(self, self.R)

    def test_keyed_by_id_plus_md5(self):
        check_md5(self, self.R)

    def test_class_that_differs_from_the_record_is_refused(self):
        check_class(self, self.R)

    def test_an_injected_catalogue_cannot_bring_a_flagged_id_back(self):
        """A copy of the catalogue with every tag cleared, or a one-entry catalogue of a flagged id, is a real
        catalogue: every check applies (the detector records keep their own copy of the tags)."""
        flagged = flagged_plain()
        cat = {k: dict(v, info_flags=[]) for k, v in self.R.catalogue().items()}
        self.assertEqual(self.R.offered(flagged, cat), (False, 'people detected'))
        self.assertEqual(self.R.offered(flagged, {flagged: cat[flagged]}), (False, 'people detected'))
        self.assertEqual(self.R.offered_ids(cat), derive())

    def test_made_up_catalogue_is_judged_by_the_catalogue_checks(self):
        check_made_up(self, self.R)

    def test_a_non_mapping_catalogue_or_id_is_refused(self):
        self.assertFalse(self.R.offered(offered_id(), [offered_id()])[0])
        self.assertEqual(self.R.offered(None), (False, 'not a pooled id'))
        self.assertEqual(self.R.offered(['x']), (False, 'not a pooled id'))

    def test_a_catalogue_file_whose_entries_is_not_a_mapping_refuses_every_id(self):
        check_catalogue_not_mapping(self, self.R)

    def test_place_class_alone_that_differs_from_the_record_is_refused(self):
        check_place_class(self, self.R)

    def test_an_id_with_two_frozen_md5s_is_refused(self):
        check_frozen_ambiguous(self, self.R)

    def test_an_id_without_a_frozen_md5_is_refused(self):
        check_frozen_missing(self, self.R)

    def test_unreadable_info_flags_count_as_a_tag(self):
        check_unreadable_tags(self, self.R)

    def test_the_record_keeps_a_tag_that_an_injected_catalogue_strips(self):
        check_record_tags(self, self.R)

    def test_a_real_id_the_pool_leaves_out_makes_an_injected_catalogue_real(self):
        check_made_up_listing(self, self.R)

    def test_ids_only_the_detector_file_or_the_frozen_stats_name_are_real(self):
        check_listing(self, self.R)

    def test_md5_given_for_an_id_of_a_made_up_catalogue_is_refused(self):
        check_made_up_md5(self, self.R)

    def test_made_up_entry_whose_pool_is_not_true_is_refused(self):
        check_made_up_pool(self, self.R)

    def test_made_up_entry_whose_class_or_place_class_is_not_a_str_is_refused(self):
        check_made_up_types(self, self.R)

    def test_offered_ids_judges_the_catalogue_it_is_given(self):
        check_offered_ids_entries(self, self.R)

    def test_counts_count_the_catalogue_they_are_given(self):
        check_counts_entries(self, self.R)


class UserCleared(RuleCase):
    def test_the_list_is_pinned_and_empty(self):
        R = load_rule()
        self.assertEqual(list(R.USER_CLEARED), [])
        self.assertEqual(R.USER_CLEARED_SHA256, EMPTY_SHA256)
        self.assertEqual(self.R.cleared(), ({}, ''))

    def test_a_list_off_its_pin_refuses_every_id(self):
        check_cleared_pin(self, self.R)

    def test_list_A_readmits_exactly_its_flagged_id_and_md5(self):
        flagged, other = flagged_plain('home'), flagged_plain('office')
        set_cleared(self.R, [entry(flagged, 'A', md5='a' * 32)])
        self.assertEqual(self.R.offered(flagged), (False, 'people detected'), 'another md5: not the file the user saw')
        set_cleared(self.R, [entry(flagged, 'A')])
        self.assertEqual(self.R.offered(flagged), (True, ''))
        self.assertEqual(self.R.offered(other), (False, 'people detected'))
        self.assertFalse(self.R.offered(flagged, md5='0' * 32)[0], 'a caller md5 that differs')
        ids = self.R.offered_ids()
        self.assertEqual(len(ids), 353)
        self.assertEqual(set(ids) - set(derive()), {flagged})

    def test_list_B_readmits_exactly_its_interim_id(self):
        b = pick(lambda e, r: r['people_detected'] is False and not tagged(e) and is_interim(e))
        other = sorted(k for k in derive(interim=False) if k not in derive() and k != b)[0]
        set_cleared(self.R, [entry(b, 'B')])
        self.assertEqual(self.R.offered(b), (True, ''))
        self.assertFalse(self.R.offered(other)[0])
        ids = self.R.offered_ids()
        self.assertEqual(len(ids), 353)
        self.assertEqual(set(ids) - set(derive()), {b})

    def test_list_B_needs_the_md5_of_the_record(self):
        check_list_B_md5(self, self.R)

    def test_entries_lift_only_their_own_check(self):
        """List A does not lift the interim class, list B does not lift the detector flag, and neither lifts a tag
        or a bad record."""
        flagged_interim = pick(lambda e, r: r['people_detected'] is True and not tagged(e) and is_interim(e))
        tag = pick(lambda e, r: tagged(e))
        for lst in ('A', 'B'):
            set_cleared(self.R, [entry(flagged_interim, lst)])
            self.assertFalse(self.R.offered(flagged_interim)[0], lst)
        set_cleared(self.R, [entry(flagged_interim, 'A'), entry(flagged_interim, 'B')])
        self.assertEqual(self.R.offered(flagged_interim), (True, ''), 'both lists: the user cleared both')
        set_cleared(self.R, [entry(tag, 'A'), entry(tag, 'B')])
        self.assertEqual(self.R.offered(tag), (False, 'people flag'))
        hid = flagged_plain()

        def null_flag(d):
            _record(d, hid)['people_detected'] = None
            d['n_flagged'] -= 1
        _people_variant(self, self.R, null_flag, 'people_null_flag.json')
        set_cleared(self.R, [entry(hid, 'A')])
        self.assertFalse(self.R.offered(hid)[0], 'list A never lifts a null flag')

    def test_malformed_lists_refuse_every_id(self):
        good = entry(flagged_plain(), 'A')
        bad = {'a missing key': {k: v for k, v in good.items() if k != 'source'},
               'an extra key': dict(good, note='x'), 'list C': dict(good, list='C'),
               'an md5 that is not hex': dict(good, md5='Z' * 32), 'an empty answer': dict(good, answered=' '),
               'not an object': 'x'}
        for label, e in bad.items():
            set_cleared(self.R, [e])
            ok, why = self.R.offered(offered_id())
            self.assertFalse(ok, label)
            self.assertIn('malformed', why, label)
        set_cleared(self.R, [good, dict(good)])
        self.assertFalse(self.R.offered(offered_id())[0], 'a repeated (id, list) entry')


def rule_source():
    with open(RULE, encoding='utf-8') as f:
        return f.read()


class Mutants(RuleCase):
    """One test per mutant (test_mutant_<id>, made below from MUTANTS): the mutated rule must fail every check listed
    for it. A mutant whose text does not occur exactly once in the rule is stale and fails its test."""

    def test_mutant_list_is_current(self):
        src = rule_source()
        self.assertEqual(len({m[0] for m in MUTANTS}), len(MUTANTS))
        for mid, _, old, new, checks in MUTANTS:
            self.assertEqual(src.count(old), 1, f'{mid}: stale mutant (its text must occur exactly once)')
            self.assertNotEqual(old, new, mid)
            self.assertTrue(checks, mid)

    def run_mutant(self, mid, what, old, new, checks):
        src = rule_source()
        self.assertEqual(src.count(old), 1, f'{mid}: stale mutant (its text must occur exactly once)')
        for check in checks:
            M = self.fresh(src.replace(old, new))
            try:
                check(self, M)
            except unittest.SkipTest:
                raise
            except Exception:                    # noqa: BLE001 - any failure of the check catches the mutant
                continue
            self.fail(f'mutant {mid} ({what}) passes {check.__name__}')

    def test_the_flag_mutant_offers_the_v31_set(self):
        """The mutant that ignores the flag offers v3.1's 530 again (178 detector-flagged ids among them)."""
        M = self.fresh(rule_source().replace(MUTANTS[0][2], MUTANTS[0][3]))
        ids = M.offered_ids()
        self.assertEqual(len(ids), 530)
        self.assertEqual(sum(1 for k in ids if parsed()[1][k]['people_detected'] is True), 178)


def _mutant_test(m):
    def test(self):
        self.run_mutant(*m)
    test.__name__ = f'test_mutant_{m[0]}'
    test.__doc__ = f'mutant {m[0]}: {m[1]}; must fail {", ".join(c.__name__ for c in m[4])}'
    return test


for _m in MUTANTS:
    setattr(Mutants, f'test_mutant_{_m[0]}', _mutant_test(_m))
del _m


if __name__ == '__main__':
    unittest.main()
