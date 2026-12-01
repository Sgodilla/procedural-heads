"""M1 exit 9, P2's part: the H3 held-out reserve in serverlib/hdri_rule.py and the one-run compute
script serverlib/tools/compute_h3_reserve.py (package P2, 15 Nov 2026; rulings Q1-Q32, 16:23, 16:56, 17:15, 17:27 and
17:32).

    cd procedural-heads && nice -n 19 <a Python 3.12 with numpy> -I -B scene_server/tests/m1_h3_reserve_test.py

Run it under unittest's own runner (this command): proto/tests/run_tests.py drops failed subTests (R2_RULINGS 16:09,
AW13 item 9). Every fixture id and group key here is made up ('zz' names): no real group is hashed with the salt.
What each class checks:
  Margin          band_margin_deg: the great-circle margin against a brute-force haversine search of the band's edge,
                  the known views' margins, closed edges, mirroring, yaw normalisation; the public wrapper
                  returns _band_margin_deg's value unchanged
  MarginEntry     band_margin_deg checks its input first (18:29 ruling 1): a bool, non-number or non-finite yaw or
                  pitch, a pitch outside [-90, 90], a band not of the registered form, and a registration that cannot
                  be checked raise ValueError
  ViewZone        view_zone: the band, margin and clear zones on a fixture registration; fail-closed inputs (D2),
                  a missing camera, and any head turn but the identity (yaw, pitch and roll 0; 16:56, 17:27)
  FailClosed      the pins unset, or any file, pin or cross-check wrong: every id reserved, nothing drawable, no
                  lights, every view in the band
  Reserve         reserved, drawable, drawable_ids and reserve_lights on a fixture registration and list,
                  with TS12's pure-sky twins and the 750 pool (16:56 ruling 13)
  OncePerProcess  the files are read and checked once per process; the cache key holds every pin, path and
                  constant, so a change without clear_caches() refuses (18:29 ruling 2)
  ComputePure     the compute script's salt, rank, pick, percentile band and extremes
  ComputeRun      the compute script end to end on a made-up world, against an independent recomputation, and each of
                  its stops, the fixed log and the home-path stops (needs numpy; Python 3.14 here has none, so these
                  skip there)
  EnvironmentReader  S3's readings in a fresh interpreter with and without the three variables (x86-64 with
                  scipy-openblas only)
  HomePaths       D9: the scanner, and the committed registration with the text and schema it pins
  Committed       before P2's code commit sets the pins, everything refuses; after it, the committed registration and
                  list check out against TS12's table and the ruled band. Counts and sha256s only: no reserved id or
                  group key reaches a failure message (18:29 ruling 3)
"""
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import math
import os
import platform
import random
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import types
import unittest
import warnings
from unittest import mock

for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):    # one BLAS thread before numpy (S55)
    os.environ[_k] = '1'
try:
    import numpy
except ImportError:
    numpy = None

TESTS = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(TESTS))
if REPO not in sys.path:
    sys.path.append(REPO)
from testneeds import file_reason, needs_file  # noqa: E402
SERVERLIB = os.path.join(REPO, 'design', 'primitives', 'serverlib')
RULE = os.path.join(SERVERLIB, 'hdri_rule.py')
SCRIPT = os.path.join(SERVERLIB, 'tools', 'compute_h3_reserve.py')
DATA_PREFIX = 'design/primitives/serverlib/data/'
BAND = (50.0, 60.0, 10.0)            # option (i), the ruled band: this test's own copy
MIN_MARGIN = 10.0
REG_SCHEMA = 'h3_reserve_registration v1 (R2 ruling C1)'
LIST_SCHEMA = 'h3_reserve_list v1 (R2 ruling C1)'
SALT_PREFIX = 'chargen H3 reserve C1 '
TS12_TABLE_SHA256 = 'c5b6dd0ef725fa5b76fefb73b07b8dd752a92b953f393def508fc948a4079ced'
SALT_SHA256 = '3f6bb95d3328d7c59cb5f8d93bacdc63517633d155d420a945a29700819a20f4'   # sha256(salt): ruling (a)'s check
NAMES = {'ts12_table': 'hdri_location_groups.json', 'ts12_links': 'hdri_location_groups_links.json',
         'ts12_report': 'hdri_location_groups_report.json'}
# Published views and their great-circle margins (draft 2 §3.3, the registration's camera.views), degrees
KNOWN = [(0.0, 3.0, 49.907), (35.0, 5.0, 14.942), (-35.0, 4.0, 14.963), (78.0, 2.0, 17.989), (-78.0, 2.0, 17.989),
         (20.0, 24.0, 31.814), (-20.0, 24.0, 31.814), (28.0, -12.0, 21.682), (-28.0, -12.0, 21.682),
         (18.0, 5.0, 31.864), (-18.0, 5.0, 31.864), (0.0, 0.0, 50.0), (35.0, 0.0, 15.0), (-35.0, 0.0, 15.0),
         (90.0, 0.0, 30.0), (-90.0, 0.0, 30.0), (35.0, 3.0, 14.979), (-35.0, 3.0, 14.979), (0.0, 15.0, 48.974),
         (0.0, -10.0, 49.190)]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def digest(ids):
    """sha256 of the sorted ids, one per line: a set compared without printing a single id (18:29 ruling 3)."""
    return sha('\n'.join(sorted(ids)).encode('utf-8'))


def load_rule():
    """A fresh module of serverlib/hdri_rule.py: its own globals and caches."""
    with open(RULE, encoding='utf-8') as f:
        src = f.read()
    mod = types.ModuleType('m1_h3_hdri_rule')
    mod.__file__ = RULE
    exec(compile(src, RULE, 'exec'), mod.__dict__)
    return mod


def load_script():
    spec = importlib.util.spec_from_file_location('m1_h3_compute', SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write(path, obj):
    raw = obj if isinstance(obj, bytes) else (json.dumps(obj, indent=1) + '\n').encode('utf-8')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(raw)
    return sha(raw)


def haversine(y1, p1, y2, p2):
    p1, p2, dy = math.radians(p1), math.radians(p2), math.radians(y2 - y1)
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dy / 2) ** 2
    return math.degrees(2 * math.asin(min(1.0, math.sqrt(h))))


def brute_margin(y, p, band=BAND, step=0.02):
    """0 inside the closed mirrored band; otherwise the least haversine angle to a sampling of its edge."""
    lo, hi, pm = band
    yy = ((y + 180.0) % 360.0) - 180.0
    if lo <= abs(yy) <= hi and abs(p) <= pm:
        return 0.0
    best = 180.0
    ny, npch = int(round((hi - lo) / step)), int(round(2 * pm / step))
    for s in (1.0, -1.0):
        for i in range(ny + 1):
            yv = s * (lo + i * step)
            best = min(best, haversine(y, p, yv, pm), haversine(y, p, yv, -pm))
        for j in range(npch + 1):
            pv = -pm + j * step
            best = min(best, haversine(y, p, s * lo, pv), haversine(y, p, s * hi, pv))
    return best


# ---- the runtime fixture: TS12's three files, a registration and its list in one data/ folder ----------------------

RT_GROUPS = {'loc:zz_alpha': ['zza_1', 'zza_2', 'zza_3', 'zza_4'], 'loc:zz_beta': ['zzb_1', 'zzb_2', 'zzb_3'],
             'loc:zz_gamma': ['zzg_1', 'zzg_2']}
RT_RESERVED = ['loc:zz_alpha', 'loc:zz_beta']
RT_COUNTED = ['zza_1', 'zza_2', 'zza_3', 'zzb_1', 'zzb_2', 'zzb_3']      # zza_4: reserved with its group, not counted
RT_TWINS = {'zza_1_puresky': 'loc:zz_alpha', 'zzg_1_puresky': 'loc:zz_gamma'}  # TS12's report: unpooled variants
POOL_WHY = "not one of TS12's 750 pool ids (H3 registration)"


def runtime_registration(shas, band=None, margin=None, pick=None, paths=None, n_ids=9):
    return {'schema': REG_SCHEMA,
            'inputs': {k: {'path': (paths or {}).get(k, DATA_PREFIX + NAMES[k]), 'sha256': shas[k], 'runtime': True}
                       for k in NAMES},
            'hdri': {'pick': pick or {'min_count': 6, 'max_count': 10}, 'pool': {'n_ids': n_ids}},
            'camera': {'band': band or {'yaw_abs_deg': [50.0, 60.0], 'pitch_abs_max_deg': 10.0, 'mirrored': True,
                                        'closed': True},
                       'margin': margin or {'min_deg': 10.0, 'metric': 'great_circle', 'float': 'float64'}}}


def runtime_list(reg_sha, groups=None, ids=None, counted=None, total=None):
    groups = list(RT_RESERVED if groups is None else groups)        # copies: an edit never reaches the constants
    ids = {g: sorted(RT_GROUPS[g]) for g in groups} if ids is None else ids
    counted = list(RT_COUNTED if counted is None else counted)
    variants = {g: sorted(v for v, tg in RT_TWINS.items() if tg == g) for g in groups}
    return {'schema': LIST_SCHEMA, 'registration_sha256': reg_sha, 'reserved_groups': groups, 'reserved_ids': ids,
            'reserved_variants': variants, 'counted_ids': counted,
            'total_counted': len(counted) if total is None else total}


def build_runtime(d, table=None, reg_edit=None, list_edit=None, raw_list=None, report=None):
    """Write the fixture into d; returns (registration sha256, list sha256). The table's ids default to its groups'
    members, and the registration's pool size to their number."""
    table = table or {'groups': {g: {'members': m, 'eligible': True} for g, m in RT_GROUPS.items()}}
    if 'ids' not in table:
        table['ids'] = {h: {'class': 'park_nature', 'group': g} for g, gd in table['groups'].items()
                        for h in gd['members']}
    report = {'fixture': 'report', 'puresky_variants_not_pooled': dict(RT_TWINS)} if report is None else report
    shas = {'ts12_table': write(os.path.join(d, NAMES['ts12_table']), table),
            'ts12_links': write(os.path.join(d, NAMES['ts12_links']), {'fixture': 'links'}),
            'ts12_report': write(os.path.join(d, NAMES['ts12_report']), report)}
    reg = runtime_registration(shas, n_ids=len(table['ids']) if isinstance(table['ids'], dict) else 9)
    if reg_edit:
        reg_edit(reg)
    reg_sha = write(os.path.join(d, 'h3_reserve_registration.json'), reg)
    lst = runtime_list(reg_sha)
    if list_edit:
        list_edit(lst)
    list_sha = write(os.path.join(d, 'h3_reserve_list.json'), raw_list if raw_list is not None else lst)
    return reg_sha, list_sha


def point(R, d, reg_sha, list_sha):
    R.H3_DIR = d
    R.H3_REGISTRATION = os.path.join(d, 'h3_reserve_registration.json')
    R.H3_LIST = os.path.join(d, 'h3_reserve_list.json')
    R.H3_REGISTRATION_SHA256, R.H3_LIST_SHA256 = reg_sha, list_sha
    R.clear_caches()


class TmpCase(unittest.TestCase):
    def setUp(self):
        self.tmp = os.path.realpath(tempfile.mkdtemp(prefix='cg-m1-h3-'))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def ready(self, **kw):
        """A fresh rule module pointed at a fixture written by build_runtime(**kw)."""
        d = os.path.join(self.tmp, 'data')
        R = load_rule()
        point(R, d, *build_runtime(d, **kw))
        return R, d

    def assertRefusesAll(self, R, ids=('zza_1', 'zzg_1', 'not_an_id', '')):
        for h in ids + (None, 3, b'zzg_1'):
            held, why = R.reserved(h)
            self.assertTrue(held, h)
            self.assertIn('fail closed', why)
            self.assertEqual(R.drawable(h), (False, why))
        self.assertEqual(R.drawable_ids(), {})
        self.assertEqual(R.reserve_lights(), [])
        for y, p in ((0.0, 0.0), (55.0, 0.0), (180.0, 45.0), (-120.0, -80.0)):
            zone, m, why = R.view_zone(y, p)
            self.assertEqual((zone, m), ('band', None), (y, p))
            self.assertIn('fail closed', why)
            with self.assertRaises(ValueError, msg=(y, p)) as cm:
                R.band_margin_deg(y, p, BAND)
            self.assertIn('fail closed', str(cm.exception))


class Margin(unittest.TestCase):
    """band_margin_deg is the great-circle angle to the nearest direction of the closed, mirrored band. It
    answers only while the registration checks, so the module is pointed at the fixture."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = os.path.realpath(tempfile.mkdtemp(prefix='cg-m1-h3-'))
        cls.addClassCleanup(shutil.rmtree, cls.tmp, True)
        d = os.path.join(cls.tmp, 'data')
        cls.R = load_rule()
        point(cls.R, d, *build_runtime(d))

    def m(self, y, p, band=BAND):
        try:
            got = self.R.band_margin_deg(y, p, band)
        except ValueError as e:                                         # a valid view refused is a failure
            self.fail(f'band_margin_deg refused a valid view: {e}')
        self.assertEqual(got, self.R._band_margin_deg(y, p, band))     # the checking wrapper changes no value
        return got

    def test_matches_a_brute_force_search(self):
        rng = random.Random(20261115)
        views = [(rng.uniform(-180.0, 180.0), rng.uniform(-90.0, 90.0)) for _ in range(40)]
        views += [(s * rng.uniform(35.0, 75.0), rng.uniform(-30.0, 30.0)) for s in (1, -1) for _ in range(20)]
        views += [(y, p) for y in (-180.0, -55.0, 0.0, 45.0, 55.0, 65.0, 90.0, 180.0) for p in (-90.0, -15.0, 15.0,
                                                                                                   90.0)]
        for y, p in views:
            with self.subTest(y=y, p=p):
                got, ref = self.m(y, p), brute_margin(y, p)
                self.assertGreaterEqual(ref - got, -1e-9)      # never more than any point of the edge
                self.assertLessEqual(ref - got, 0.01)          # and within the sampling's error of the nearest

    def test_known_views(self):
        for y, p, want in KNOWN:
            with self.subTest(y=y, p=p):
                self.assertAlmostEqual(self.m(y, p), want, delta=0.0006)
                self.assertGreaterEqual(self.m(y, p), 14.9)    # every known view keeps 14.9 deg

    def test_inside_and_closed_edges(self):
        for y, p in ((55.0, 0.0), (50.0, 0.0), (60.0, 0.0), (50.0, 10.0), (60.0, -10.0), (-55.0, 10.0),
                     (-50.0, -10.0), (-60.0, 5.0), (52.5, -7.5)):
            with self.subTest(y=y, p=p):
                self.assertEqual(self.m(y, p), 0.0)
        for y, p in ((49.999, 0.0), (60.001, 0.0), (55.0, 10.001), (-55.0, -10.001), (-49.999, 3.0)):
            with self.subTest(y=y, p=p):
                self.assertGreater(self.m(y, p), 0.0)

    def test_parallel_edge_is_exact(self):
        self.assertEqual(self.m(55.0, 20.0), 10.0)            # straight up the view's own meridian
        self.assertEqual(self.m(-52.0, -30.0), 20.0)
        self.assertAlmostEqual(self.m(57.0, 90.0), 80.0, places=9)   # at the pole a corner ties, to rounding

    def test_mirrored_and_symmetric(self):
        rng = random.Random(7)
        for _ in range(50):
            y, p = rng.uniform(-180.0, 180.0), rng.uniform(-90.0, 90.0)
            with self.subTest(y=y, p=p):
                self.assertAlmostEqual(self.m(y, p), self.m(-y, p), places=9)
                self.assertAlmostEqual(self.m(y, p), self.m(y, -p), places=9)

    def test_yaw_is_normalised(self):
        for y, same in ((415.0, 55.0), (-305.0, 55.0), (-415.0, -55.0), (760.0, 40.0), (-180.0, 180.0),
                        (540.0, 180.0), (1e6, -80.0), (-1e6, 80.0)):
            with self.subTest(y=y):
                self.assertEqual(self.m(y, 4.0), self.m(same, 4.0))
        self.assertEqual(self.R._norm_yaw(180.0), 180.0)
        self.assertEqual(self.R._norm_yaw(-180.0), 180.0)
        self.assertEqual(self.R._norm_yaw(-540.0), 180.0)

    def test_other_band(self):
        band = (20.0, 30.0, 5.0)
        for y, p in ((25.0, 0.0), (-21.0, 4.0)):
            self.assertEqual(self.m(y, p, band), 0.0)
        for y, p in ((0.0, 0.0), (45.0, 12.0), (-90.0, 30.0)):
            with self.subTest(y=y, p=p):
                ref = brute_margin(y, p, band)
                self.assertTrue(-1e-9 <= ref - self.m(y, p, band) <= 0.01)


class MarginEntry(TmpCase):
    """band_margin_deg checks its input before the geometry (18:29 ruling 1; the registration's camera.normalisation):
    ValueError (fail closed) on a bool, non-number or non-finite yaw or pitch, a pitch outside [-90, 90], a band not of
    the registered form, and any input while the registration cannot be checked (_load_h3)."""

    def refused(self, R, y, p, band=BAND, why='fail closed'):
        with self.assertRaises(ValueError) as cm:
            R.band_margin_deg(y, p, band)
        self.assertIn(why, str(cm.exception))
        self.assertIn('fail closed', str(cm.exception))

    def answered(self, R, y, p, band=BAND):
        """A valid view and band: the wrapper answers, with the geometry's own value (a refusal is a failure)."""
        try:
            got = R.band_margin_deg(y, p, band)
        except ValueError as e:
            self.fail(f'band_margin_deg refused a valid view or band: {e}')
        self.assertEqual(got, R._band_margin_deg(y, p, band))

    def test_bad_yaw_or_pitch(self):
        R, _ = self.ready()
        bad = (float('nan'), -float('nan'), float('inf'), -float('inf'), True, False, '55', '', None, b'0', [55.0],
               (55.0,), {}, 10 ** 400, -10 ** 400, complex(55.0, 0.0))
        for v in bad:
            for y, p in ((v, 0.0), (0.0, v)):
                with self.subTest(y=repr(y), p=repr(p)):
                    self.refused(R, y, p, why='not a finite number')

    def test_pitch_outside_the_sphere(self):
        R, _ = self.ready()
        for p in (90.0001, -90.5, 91, 180.0, -1e9, 1e300):
            with self.subTest(p=p):
                self.refused(R, 0.0, p, why='pitch outside [-90, 90]')
        for y, p in ((55.0, 90), (55.0, -90), (0.0, 90.0), (-1e6, -90.0), (415, 0), (1e300, 4.0)):
            with self.subTest(y=y, p=p):                      # ints, the poles and any finite yaw are fine
                self.answered(R, y, p)

    def test_band_form(self):
        R, _ = self.ready()
        bad = {'reversed': (60.0, 50.0, 10.0), 'equal yaws': (50.0, 50.0, 10.0), 'two items': (50.0, 60.0),
               'four items': (50.0, 60.0, 10.0, 0.0), 'yaw over 180': (50.0, 181.0, 10.0),
               'yaw below 0': (-1.0, 60.0, 10.0), 'pitch 90': (50.0, 60.0, 90.0), 'pitch 0': (50.0, 60.0, 0.0),
               'pitch below 0': (50.0, 60.0, -10.0), 'a str bound': ('50', 60.0, 10.0),
               'a bool bound': (50.0, 60.0, True), 'a bool yaw': (False, 60.0, 10.0),
               'NaN': (float('nan'), 60.0, 10.0), 'inf': (50.0, float('inf'), 10.0), 'a huge int': (50, 10 ** 400, 10),
               'None': None, 'a str': '506', 'bytes': b'\x32\x3c\x0a', 'a dict': {0: 50.0, 1: 60.0, 2: 10.0},
               'a set': {50.0, 60.0, 10.0}, 'an iterator': iter((50.0, 60.0, 10.0)), 'the registration form':
               {'yaw_abs_deg': [50.0, 60.0], 'pitch_abs_max_deg': 10.0}, 'nested': ([50.0, 60.0], 10.0, 1.0)}
        for label, band in bad.items():
            with self.subTest(label):
                self.refused(R, 0.0, 0.0, band, why='registered form')
        for band in (BAND, list(BAND), (50, 60, 10), (0.0, 180.0, 89.9), (20.0, 30.0, 5.0), R._h3()[0]['band']):
            with self.subTest(band=band):
                self.answered(R, 35.0, 5.0, band)

    def test_refused_while_the_registration_cannot_be_checked(self):
        spoils = {'registration pin unset': lambda R, d: setattr(R, 'H3_REGISTRATION_SHA256', None),
                  'list pin unset': lambda R, d: setattr(R, 'H3_LIST_SHA256', None),
                  'registration pin mismatch': lambda R, d: setattr(R, 'H3_REGISTRATION_SHA256', '0' * 64),
                  'list missing': lambda R, d: os.remove(os.path.join(d, 'h3_reserve_list.json')),
                  'a TS12 file changed': lambda R, d: write(os.path.join(d, NAMES['ts12_report']), {'changed': 1})}
        for label, spoil in spoils.items():
            with self.subTest(label):
                R, d = self.ready()
                self.assertAlmostEqual(R.band_margin_deg(0.0, 0.0, BAND), 50.0, places=9)    # checkable: it answers
                spoil(R, d)
                R.clear_caches()
                for y, p, band in ((0.0, 0.0, BAND), (55.0, 0.0, BAND), (35.0, 5.0, (20.0, 30.0, 5.0))):
                    self.refused(R, y, p, band)
        R, _ = self.ready(list_edit=lambda lst: lst.__setitem__('registration_sha256', 'f' * 64))
        self.refused(R, 0.0, 0.0, why='not computed from the pinned registration')

    def test_view_zone_agrees(self):
        """view_zone checks the same input itself and then reads the same geometry."""
        R, _ = self.ready()
        rng = random.Random(1829)
        for _ in range(200):
            y, p = rng.uniform(-400.0, 400.0), rng.uniform(-90.0, 90.0)
            self.assertEqual(R.view_zone(y, p)[1], R.band_margin_deg(y, p, R._h3()[0]['band']))


class ViewZone(TmpCase):
    """view_zone reads the registered band and margin: band, margin or clear; fail closed on bad input (D2)."""

    def test_zones(self):
        R, _ = self.ready()
        cases = [((55.0, 0.0), 'band'), ((50.0, 10.0), 'band'), ((-60.0, -10.0), 'band'), ((415.0, 0.0), 'band'),
                 ((45.0, 0.0), 'margin'), ((55.0, 19.99), 'margin'), ((-62.0, 3.0), 'margin'),
                 ((55.0, 20.0), 'clear'), ((0.0, 0.0), 'clear'), ((35.0, 5.0), 'clear'), ((90.0, 0.0), 'clear'),
                 ((180.0, 0.0), 'clear'), ((-180.0, -90.0), 'clear'), ((39.0, 0.0), 'clear')]
        for (y, p), want in cases:
            with self.subTest(y=y, p=p):
                zone, m, why = R.view_zone(y, p)
                self.assertEqual(zone, want)
                self.assertEqual(m, R.band_margin_deg(y, p, BAND))
                if want == 'band':
                    self.assertEqual(m, 0.0)
                    self.assertIn('band', why)
                elif want == 'margin':
                    self.assertTrue(0.0 < m < MIN_MARGIN)
                else:
                    self.assertGreaterEqual(m, MIN_MARGIN)
                    self.assertEqual(why, '')

    def test_margin_is_exactly_ten_is_clear(self):
        R, _ = self.ready()
        self.assertEqual(R.view_zone(55.0, 20.0)[:2], ('clear', 10.0))
        self.assertEqual(R.view_zone(-57.0, -20.0)[:2], ('clear', 10.0))

    def test_known_views_are_clear(self):
        R, _ = self.ready()
        for y, p, want in KNOWN:
            with self.subTest(y=y, p=p):
                self.assertEqual(R.view_zone(y, p)[0], 'clear')

    def test_bad_input_is_refused(self):
        R, _ = self.ready()
        bad = [(float('nan'), 0.0), (0.0, float('nan')), (float('inf'), 0.0), (0.0, -float('inf')), (True, 0.0),
               (0.0, False), ('55', 0.0), (None, 0.0), (0.0, None), (10 ** 400, 0.0), ([55.0], 0.0),
               (0.0, 90.0001), (0.0, -90.5), (0.0, 180.0)]
        for y, p in bad:
            with self.subTest(y=y, p=p):
                zone, m, why = R.view_zone(y, p)
                self.assertEqual((zone, m), ('band', None))
                self.assertIn('fail closed', why)
        self.assertEqual(R.view_zone(0, 90)[0], 'clear')        # ints and the poles are fine
        self.assertEqual(R.view_zone(-1e6, -90.0)[0], 'clear')

    def test_head_turn(self):
        """Any head turn but the identity (yaw, pitch and roll all 0) is refused until turn_head composes it."""
        R, _ = self.ready()
        self.assertEqual(R.view_zone(0.0, 0.0, 0.0, 0.0, 0.0)[0], 'clear')
        self.assertEqual(R.view_zone(0.0, 0.0, head_yaw_deg=0, head_pitch_deg=-0.0, head_roll_deg=0)[0], 'clear')
        self.assertEqual(R.view_zone(45.0, 0.0, 0.0, 0.0, 0.0)[0], 'margin')
        turns = [(-30.0, 0.0, 0.0), (0.0, 20.0, 0.0), (0.0, 0.0, 15.0), (0.0, 0.0, -1e-9), (1e-9, 0.0, 0.0),
                 (float('nan'), 0.0, 0.0), (0.0, None, 0.0), (0.0, 0.0, None), ('0', 0.0, 0.0), (True, 0.0, 0.0),
                 (0.0, False, 0.0), (0.0, 0.0, True), (0.0, 0.0, False), (False, 0.0, 0.0),
                 (float('inf'), 0.0, 0.0), (0.0, 0.0, float('-inf')), (0.0, 0.0, '0')]
        for hy, hp, hr in turns:
            with self.subTest(hy=hy, hp=hp, hr=hr):
                zone, m, why = R.view_zone(55.0, 22.0, hy, hp, hr)     # clear (margin 12) with the identity
                self.assertEqual((zone, m), ('band', None))
                self.assertIn('fail closed', why)
        self.assertEqual(R.view_zone(55.0, 22.0)[:2], ('clear', R.band_margin_deg(55.0, 22.0, BAND)))

    def test_no_resolved_camera(self):
        """A render whose shot record has no resolved camera is checked as view_zone(None, None): 'band'."""
        R, _ = self.ready()
        for y, p in ((None, None), ('', ''), ('55', '0'), ({}, []), (b'0', 0.0), (0.0, b'0')):
            with self.subTest(y=y, p=p):
                zone, m, why = R.view_zone(y, p)
                self.assertEqual((zone, m), ('band', None))
                self.assertIn('fail closed', why)

    def test_band_is_read_from_the_registration(self):
        def wider(reg):
            reg['camera']['band']['yaw_abs_deg'] = [40.0, 60.0]
            reg['camera']['margin']['min_deg'] = 3.0
        R, _ = self.ready(reg_edit=wider)
        self.assertEqual(R.view_zone(45.0, 0.0)[0], 'band')
        self.assertEqual(R.view_zone(38.0, 0.0)[0], 'margin')
        self.assertEqual(R.view_zone(36.0, 0.0)[0], 'clear')


class FailClosed(TmpCase):
    """Anything that cannot be checked refuses everything."""

    def test_pins_unset_in_this_file(self):
        R = load_rule()
        self.assertTrue(R.H3_DIR.endswith(os.path.join('serverlib', 'data')))
        if R.H3_REGISTRATION_SHA256 is None or R.H3_LIST_SHA256 is None:
            self.assertRefusesAll(R)
            self.assertIn('not set', R.reserved('zza_1')[1])

    def test_one_pin_unset(self):
        for name in ('H3_REGISTRATION_SHA256', 'H3_LIST_SHA256'):
            with self.subTest(name=name):
                R, _ = self.ready()
                setattr(R, name, None)
                R.clear_caches()
                self.assertRefusesAll(R)

    def test_pin_mismatch(self):
        for name in ('H3_REGISTRATION_SHA256', 'H3_LIST_SHA256'):
            with self.subTest(name=name):
                R, _ = self.ready()
                setattr(R, name, '0' * 64)
                R.clear_caches()
                self.assertRefusesAll(R)

    def test_missing_files(self):
        for name in ('h3_reserve_registration.json', 'h3_reserve_list.json') + tuple(NAMES.values()):
            with self.subTest(name=name):
                R, d = self.ready()
                os.remove(os.path.join(d, name))
                R.clear_caches()
                self.assertRefusesAll(R)

    def test_ts12_file_changed(self):
        for name in NAMES.values():
            with self.subTest(name=name):
                R, d = self.ready()
                with open(os.path.join(d, name), 'ab') as f:
                    f.write(b' ')
                R.clear_caches()
                self.assertRefusesAll(R)

    def test_list_names_another_registration(self):
        R, _ = self.ready(list_edit=lambda lst: lst.__setitem__('registration_sha256', 'f' * 64))
        self.assertRefusesAll(R)

    def test_schema_strings(self):
        for edit in (lambda r: r.__setitem__('schema', 'h3_reserve_registration v0'),):
            R, _ = self.ready(reg_edit=edit)
            self.assertRefusesAll(R)
        R, _ = self.ready(list_edit=lambda lst: lst.__setitem__('schema', 'h3_reserve_list v0'))
        self.assertRefusesAll(R)

    def test_ts12_path_outside_data(self):
        name = NAMES['ts12_table']
        for path in (DATA_PREFIX + '../' + name, DATA_PREFIX + 'sub/' + name, DATA_PREFIX, DATA_PREFIX + '..',
                     'design/other/' + name, '/' + DATA_PREFIX + name, DATA_PREFIX + 'sub\\' + name, None):
            with self.subTest(path=path):
                R, d = self.ready(reg_edit=lambda r: r['inputs']['ts12_table'].__setitem__('path', path))
                with open(os.path.join(d, name), 'rb') as f:
                    raw = f.read()
                for target in (os.path.join(os.path.dirname(d), name), os.path.join(d, 'sub', name),
                               os.path.join(d, 'sub\\' + name)):
                    write(target, raw)               # the pinned bytes wherever a bad path could lead
                self.assertRefusesAll(R)

    def test_list_against_the_table(self):
        edits = {
            'a reserved group lacks a member': lambda lst: lst['reserved_ids']['loc:zz_alpha'].remove('zza_4'),
            'a reserved group gains an id': lambda lst: lst['reserved_ids']['loc:zz_beta'].append('zzg_1'),
            'an id twice in a group': lambda lst: lst['reserved_ids']['loc:zz_beta'].append('zzb_1'),
            'a group not in the table': lambda lst: (lst['reserved_groups'].append('loc:zz_delta'),
                                                     lst['reserved_ids'].__setitem__('loc:zz_delta', ['zzd_1'])),
            'groups and ids by group differ': lambda lst: lst['reserved_groups'].remove('loc:zz_beta'),
            'a group listed twice': lambda lst: lst['reserved_groups'].append('loc:zz_alpha'),
            'no reserved group': lambda lst: (lst.__setitem__('reserved_groups', []),
                                              lst.__setitem__('reserved_ids', {})),
            'a counted id outside the reserve': lambda lst: lst['counted_ids'].__setitem__(0, 'zzg_1'),
            'a counted id that is a pure-sky variant': lambda lst: lst['counted_ids'].__setitem__(0, 'zza_1_puresky'),
            'a counted id twice': lambda lst: lst['counted_ids'].__setitem__(1, 'zza_1'),
            'five counted ids': lambda lst: (lst['counted_ids'].pop(), lst.__setitem__('total_counted', 5)),
            'total_counted differs': lambda lst: lst.__setitem__('total_counted', 7),
            'total_counted a float': lambda lst: lst.__setitem__('total_counted', 6.0),
            'counted ids not a list': lambda lst: lst.__setitem__('counted_ids', 'zza_1'),
        }
        for label, edit in edits.items():
            with self.subTest(label):
                R, _ = self.ready(list_edit=edit)
                self.assertRefusesAll(R)

    def test_counted_bounds(self):
        big = ['zza_%02d' % i for i in range(12)]
        table = {'groups': {'loc:zz_alpha': {'members': big}, 'loc:zz_beta': {'members': ['zzb_1']}}}
        for n, ok in ((5, False), (6, True), (10, True), (11, False)):
            with self.subTest(n=n):
                def edit(lst, n=n):
                    lst.update(reserved_groups=['loc:zz_alpha'], reserved_ids={'loc:zz_alpha': big},
                               reserved_variants={'loc:zz_alpha': ['zza_1_puresky']},
                               counted_ids=big[:n], total_counted=n)
                R, _ = self.ready(table=table, list_edit=edit)
                if ok:
                    self.assertIsNotNone(R._h3()[0], R._h3()[1])
                    self.assertTrue(R.reserved('zza_11')[0])
                else:
                    self.assertRefusesAll(R)

    def test_pool_against_the_registration(self):
        """TS12's table must hold exactly the registration's pool size (16:56 ruling 13)."""
        for label, edit in {'one fewer': lambda r: r['hdri']['pool'].__setitem__('n_ids', 8),
                            'one more': lambda r: r['hdri']['pool'].__setitem__('n_ids', 10),
                            'a bool': lambda r: r['hdri']['pool'].__setitem__('n_ids', True),
                            'a str': lambda r: r['hdri']['pool'].__setitem__('n_ids', '9'),
                            'a float': lambda r: r['hdri']['pool'].__setitem__('n_ids', 9.0),
                            'no pool': lambda r: r['hdri'].pop('pool')}.items():
            with self.subTest(label):
                R, _ = self.ready(reg_edit=edit)
                self.assertRefusesAll(R)
        table = {'groups': {g: {'members': m, 'eligible': True} for g, m in RT_GROUPS.items()},
                 'ids': sorted(h for m in RT_GROUPS.values() for h in m)}             # a list, not {id: ...}
        R, _ = self.ready(table=table)
        self.assertRefusesAll(R)
        R, _ = self.ready()
        self.assertEqual(len(R._h3()[0]['pool']), 9)

    def test_variants_against_the_report(self):
        """Each reserved group's variants are exactly the ids TS12's report maps to it (16:56 ruling 13)."""
        edits = {
            'a twin missing': lambda lst: lst['reserved_variants'].__setitem__('loc:zz_alpha', []),
            'an extra variant': lambda lst: lst['reserved_variants']['loc:zz_beta'].append('zzb_1_puresky'),
            'a twin under another group': lambda lst: lst['reserved_variants'].update(
                {'loc:zz_alpha': [], 'loc:zz_beta': ['zza_1_puresky']}),
            'a group key missing': lambda lst: lst['reserved_variants'].pop('loc:zz_beta'),
            'a group key extra': lambda lst: lst['reserved_variants'].__setitem__('loc:zz_gamma', ['zzg_1_puresky']),
            'not a dict': lambda lst: lst.__setitem__('reserved_variants', [['loc:zz_alpha', ['zza_1_puresky']]]),
            'a str for a list': lambda lst: lst['reserved_variants'].__setitem__('loc:zz_alpha', 'zza_1_puresky'),
            'no variants': lambda lst: lst.pop('reserved_variants'),
        }
        for label, edit in edits.items():
            with self.subTest(label):
                R, _ = self.ready(list_edit=edit)
                self.assertRefusesAll(R)
        for label, report in {'no map': {'fixture': 'report'},
                              'a list map': {'puresky_variants_not_pooled': [['zza_1_puresky', 'loc:zz_alpha']]}
                              }.items():
            with self.subTest(label):
                R, _ = self.ready(report=report)
                self.assertRefusesAll(R)
        # a pool id the report calls unpooled: of a reserved group (held twice) or of another group
        for twin in ('zzb_1', 'zzg_2'):
            with self.subTest(twin=twin):
                rep = {'puresky_variants_not_pooled': dict(RT_TWINS, **{twin: 'loc:zz_alpha'})}
                R, _ = self.ready(report=rep, list_edit=lambda lst, twin=twin: lst['reserved_variants'].__setitem__(
                    'loc:zz_alpha', sorted(['zza_1_puresky', twin])))
                self.assertRefusesAll(R)

    def test_an_id_in_two_reserved_groups(self):
        table = {'groups': {'loc:zz_alpha': {'members': ['zza_1', 'zza_2', 'zza_3', 'zzb_1']},
                            'loc:zz_beta': {'members': ['zzb_1', 'zzb_2', 'zzb_3']}}}
        R, _ = self.ready(table=table, list_edit=lambda lst: lst['reserved_ids'].__setitem__(
            'loc:zz_alpha', ['zza_1', 'zza_2', 'zza_3', 'zzb_1']))
        self.assertRefusesAll(R)

    def test_band_and_margin_form(self):
        edits = {
            'yaw bounds reversed': lambda c: c['band'].__setitem__('yaw_abs_deg', [60.0, 50.0]),
            'one yaw bound': lambda c: c['band'].__setitem__('yaw_abs_deg', [50.0]),
            'yaw bound a str': lambda c: c['band'].__setitem__('yaw_abs_deg', ['50', 60.0]),
            'yaw bound NaN': lambda c: c['band'].__setitem__('yaw_abs_deg', [float('nan'), 60.0]),
            'yaw over 180': lambda c: c['band'].__setitem__('yaw_abs_deg', [50.0, 181.0]),
            'pitch 90': lambda c: c['band'].__setitem__('pitch_abs_max_deg', 90.0),
            'pitch 0': lambda c: c['band'].__setitem__('pitch_abs_max_deg', 0.0),
            'pitch a bool': lambda c: c['band'].__setitem__('pitch_abs_max_deg', True),
            'not mirrored': lambda c: c['band'].__setitem__('mirrored', False),
            'not closed': lambda c: c['band'].__setitem__('closed', 1),
            'margin 0': lambda c: c['margin'].__setitem__('min_deg', 0.0),
            'margin infinite': lambda c: c['margin'].__setitem__('min_deg', float('inf')),
            'margin metric': lambda c: c['margin'].__setitem__('metric', 'euclidean'),
            'no margin': lambda c: c.pop('margin'),
        }
        for label, edit in edits.items():
            with self.subTest(label):
                R, _ = self.ready(reg_edit=lambda r: edit(r['camera']))
                self.assertRefusesAll(R)

    def test_pick_bounds(self):
        for pick in ({'min_count': 6.0, 'max_count': 10}, {'min_count': 6, 'max_count': True},
                     {'min_count': 11, 'max_count': 10}, {'min_count': 0, 'max_count': 10}, {}):
            with self.subTest(pick=pick):
                R, _ = self.ready(reg_edit=lambda r: r['hdri'].__setitem__('pick', pick))
                self.assertRefusesAll(R)

    def test_unparseable_list_with_a_matching_pin(self):
        R, _ = self.ready(raw_list=b'{"schema": "h3_reserve_list v1 (R2 ruling C1)", ')
        self.assertRefusesAll(R)
        self.assertIn('do not parse', R.reserved('zza_1')[1])


class Reserve(TmpCase):
    """reserved, drawable, drawable_ids and reserve_lights on the fixture."""

    def stub(self, R, offered):
        """offered() and offered_ids() of R stand in for the people rule: the ids in offered, recording each call."""
        calls = []

        def fake_offered(hdri_id, entries=None, md5=None):
            calls.append((hdri_id, entries, md5))
            return (hdri_id in offered, '' if hdri_id in offered else 'not offered (stub)')

        R.offered = fake_offered
        R.offered_ids = lambda entries=None: {k: offered[k] for k in sorted(offered)
                                               if fake_offered(k, entries)[0]}
        return calls

    def test_reserved(self):
        R, _ = self.ready()
        for h in RT_GROUPS['loc:zz_alpha'] + RT_GROUPS['loc:zz_beta']:
            self.assertEqual(R.reserved(h), (True, 'H3 held-out reserve'), h)
        for h in RT_GROUPS['loc:zz_gamma'] + ['not_an_id', '', 'ZZA_1', 'zza_1 ']:
            self.assertEqual(R.reserved(h), (False, ''), h)
        for h in (None, 3, b'zza_1', ['zza_1'], ('zzg_1',)):
            held, why = R.reserved(h)
            self.assertTrue(held, h)
            self.assertIn('fail closed', why)

    def test_whole_group_is_held(self):
        R, _ = self.ready()
        self.assertNotIn('zza_4', RT_COUNTED)
        self.assertTrue(R.reserved('zza_4')[0])

    def test_drawable_is_offered_and_not_reserved(self):
        R, _ = self.ready()
        calls = self.stub(R, {'zza_1': 'park_nature', 'zza_4': 'park_nature', 'zzg_1': 'park_nature',
                              'zzg_2': 'beach_mountain'})
        self.assertEqual(R.drawable('zza_1'), (False, 'H3 held-out reserve'))      # offered, reserved: refused
        self.assertEqual(R.drawable('zza_4'), (False, 'H3 held-out reserve'))
        self.assertEqual(R.drawable('zzg_1'), (True, ''))
        self.assertEqual(R.drawable('zzb_9'), (False, POOL_WHY))                   # outside TS12's pool
        self.assertNotIn('zza_1', [c[0] for c in calls])                           # the reserve is checked first
        self.assertNotIn('zzb_9', [c[0] for c in calls])                           # then the pool
        cat = {'zzg_1': {}}
        self.assertEqual(R.drawable('zzg_2', md5='0' * 32, entries=cat), (True, ''))
        self.assertEqual(calls[-1], ('zzg_2', cat, '0' * 32))

    def test_drawable_ids(self):
        R, _ = self.ready()
        self.stub(R, {'zza_1': 'park_nature', 'zzb_2': 'beach_mountain', 'zzg_1': 'park_nature',
                      'zzg_2': 'beach_mountain', 'zzq_1': 'studio'})
        self.assertEqual(R.drawable_ids(), {'zzg_1': 'park_nature', 'zzg_2': 'beach_mountain'})   # zzq_1: not pooled
        self.assertEqual(list(R.drawable_ids()), ['zzg_1', 'zzg_2'])

    def test_in_the_pool_but_not_offered(self):
        R, _ = self.ready()
        self.stub(R, {'zzg_1': 'park_nature'})
        self.assertEqual(R.drawable('zzg_2'), (False, 'not offered (stub)'))

    def test_puresky_twins(self):
        """A twin TS12's report maps to a reserved group is reserved; any other twin is outside the pool."""
        R, _ = self.ready()
        calls = self.stub(R, {'zza_1_puresky': 'park_nature', 'zzg_1_puresky': 'park_nature', 'zzg_1': 'x'})
        self.assertEqual(R.reserved('zza_1_puresky'), (True, 'H3 held-out reserve'))
        self.assertEqual(R.drawable('zza_1_puresky'), (False, 'H3 held-out reserve'))
        self.assertEqual(R.reserved('zzg_1_puresky'), (False, ''))
        self.assertEqual(R.drawable('zzg_1_puresky'), (False, POOL_WHY))
        self.assertEqual(calls, [])
        self.assertEqual(R.drawable_ids(), {'zzg_1': 'x'})

    def test_drawable_ids_passes_entries(self):
        R, _ = self.ready()
        seen = []
        R.offered_ids = lambda entries=None: (seen.append(entries), {'zzg_1': 'park_nature', 'zzb_1': 'x'})[1]
        cat = {'zzg_1': {'pool': True}}
        self.assertEqual(R.drawable_ids(cat), {'zzg_1': 'park_nature'})
        self.assertIs(seen[-1], cat)

    def test_reserve_lights(self):
        R, _ = self.ready()
        self.stub(R, {'zzb_1': 'park_nature', 'zza_2': 'park_nature', 'zza_4': 'park_nature', 'zzg_1': 'x'})
        self.assertEqual(R.reserve_lights(), ['zza_2', 'zzb_1'])        # counted and offered, sorted
        self.stub(R, {h: 'park_nature' for h in RT_COUNTED + ['zza_4']})
        self.assertEqual(R.reserve_lights(), sorted(RT_COUNTED))

    def test_with_the_people_rule(self):
        """drawable() over a made-up catalogue with the real people rule (it reads the pinned listing on D:)."""
        R, _ = self.ready()
        cat = {'zza_1': {'pool': True, 'class': 'park_nature', 'info_flags': []},
               'zzg_1': {'pool': True, 'class': 'park_nature', 'info_flags': []},
               'zzg_2': {'pool': True, 'class': 'street', 'info_flags': []}}
        if R.made_up(cat) is not True:
            self.skipTest(file_reason([R.CATALOGUE, R.PEOPLE_DETECT, R.FROZEN_STATS],
                                      "the people rule's pinned listing (the HDRI catalogue, the people-detector file "
                                      'and the frozen HDRI stats)') or "the people rule's pinned listing does not check")
        self.assertEqual(R.drawable('zza_1', entries=cat), (False, 'H3 held-out reserve'))
        self.assertEqual(R.drawable('zzg_1', entries=cat), (True, ''))
        self.assertEqual(R.drawable('zzg_2', entries=cat), (False, 'interim class street'))
        self.assertEqual(R.drawable_ids(cat), {'zzg_1': 'park_nature'})


class OncePerProcess(TmpCase):
    """The registration, the list and TS12's files are read and checked once per process."""

    def test_read_once(self):
        R, d = self.ready()
        reads = []
        real = R._read_pinned
        R._read_pinned = lambda path, sha256: (reads.append(os.path.basename(path)), real(path, sha256))[1]
        R.clear_caches()
        for _ in range(3):
            R.reserved('zza_1')
            R.view_zone(55.0, 0.0)
            R.drawable('zza_2')
        self.assertEqual(sorted(reads), sorted(['h3_reserve_registration.json', 'h3_reserve_list.json']
                                               + list(NAMES.values())))

    def test_state_kept_until_caches_cleared(self):
        R, d = self.ready()
        self.assertEqual(R.reserved('zzg_1'), (False, ''))
        write(os.path.join(d, 'h3_reserve_list.json'), {'changed': True})
        self.assertEqual(R.reserved('zzg_1'), (False, ''))            # the checked state stands for the process
        self.assertEqual(R.view_zone(0.0, 0.0)[0], 'clear')
        R.clear_caches()
        self.assertRefusesAll(R)                                      # a new check sees the changed file

    def test_cache_key_holds_every_pin(self):
        """18:29 ruling 2 (M12): each pin, path and constant changed without clear_caches() refuses everything, so the
        cache key holds each of them; put back, the first check answers again from the cache."""
        changes = [('H3_REGISTRATION_SHA256', '0' * 64), ('H3_REGISTRATION_SHA256', None),
                   ('H3_LIST_SHA256', '0' * 64), ('H3_LIST_SHA256', None),
                   ('H3_REGISTRATION', 'gone.json'), ('H3_LIST', 'gone.json'), ('H3_DIR', 'empty'),
                   ('H3_REGISTRATION_SCHEMA', 'h3_reserve_registration v0'), ('H3_LIST_SCHEMA', 'h3_reserve_list v0'),
                   ('H3_DATA_PREFIX', 'design/primitives/serverlib/other/'),
                   ('H3_TS12', ('ts12_table', 'ts12_links', 'ts12_report', 'ts12_other')),
                   ('H3_TS12', ('ts12_table', 'ts12_links'))]
        for name, value in changes:
            with self.subTest(name=name, value=value):
                R, d = self.ready()
                self.assertEqual(R.reserved('zzg_1'), (False, ''))            # checked and cached
                self.assertEqual(R.view_zone(0.0, 0.0)[0], 'clear')
                if value in ('gone.json', 'empty'):
                    value = os.path.join(self.tmp, value)
                    if value.endswith('empty'):
                        os.makedirs(value, exist_ok=True)
                keep = getattr(R, name)
                setattr(R, name, value)                                       # no clear_caches()
                self.assertRefusesAll(R)
                setattr(R, name, keep)
                self.assertEqual(R.reserved('zzg_1'), (False, ''))
                self.assertEqual(R.reserved('zza_1'), (True, 'H3 held-out reserve'))


class ComputePure(unittest.TestCase):
    """The compute script's pure parts: salt, rank, pick, percentile band and extremes."""

    @classmethod
    def setUpClass(cls):
        cls.S = load_script()

    def test_environment_constant(self):
        """The script's environment is the ruled one (16:56 ruling 1, D9, 17:27 ruling 2), and S3 reads every item of
        it (needs numpy for the reading)."""
        self.assertEqual(self.S.ENVIRONMENT, {
            'python': '3.12.7', 'numpy': '2.5.4',
            'numpy_function_base_impl_sha256': '6b892b2733cdd036443c360cbf5ff702f62e2b37affe7a541c424236d8f18a27',
            'blas': {'name': 'scipy-openblas', 'version': '0.3.34.106.0'},
            'openblas_runtime': {'corename': 'Haswell', 'num_threads': 1},
            'numpy_simd': {'baseline': ['X86_V2'], 'dispatch_enabled': ['X86_V3']},
            'env': {'OPENBLAS_NUM_THREADS': '1', 'OPENBLAS_CORETYPE': 'HASWELL',
                    'NPY_DISABLE_CPU_FEATURES': 'X86_V4 AVX512_ICL'}})
        self.assertEqual(self.S.SIMD_NEVER, {'names': ['X86_V4'], 'prefixes': ['AVX512_']})
        self.assertEqual(self.S.OPENBLAS_LIB, 'libscipy_openblas64_*.so')
        if numpy is not None:
            self.assertEqual(sorted(self.S.environment_now()), sorted(self.S.ENVIRONMENT))

    def test_salt_is_the_registered_one(self):
        salt = self.S.salt_of(TS12_TABLE_SHA256)
        self.assertEqual(salt, SALT_PREFIX + TS12_TABLE_SHA256)
        self.assertEqual(len(salt.encode('utf-8')), 86)
        self.assertEqual(sha(salt.encode('utf-8')), SALT_SHA256)

    def test_rank_hex(self):
        for g in ('loc:zz_alpha', 'loc:zz_café', 'loc:'):
            self.assertEqual(self.S.rank_hex('s', g), sha(b's' + g.encode('utf-8')))

    def test_ranked_order_and_ties(self):
        gs = ['loc:zz_%02d' % i for i in range(20)]
        got = self.S.ranked(gs, 'salt ')
        self.assertEqual(got, sorted((sha(('salt ' + g).encode()), g) for g in gs))
        S2 = load_script()
        S2.rank_hex = lambda salt, g: '0' * 64
        self.assertEqual([g for _, g in S2.ranked(['loc:zz_b', 'loc:zz_a', 'loc:zz_c'], 'x')],
                         ['loc:zz_a', 'loc:zz_b', 'loc:zz_c'])

    def test_pick(self):
        cases = [([6], ['take'], 6), ([3, 3], ['take', 'take'], 6), ([7, 3], ['take', 'not_reached'], 7),
                 ([4, 7, 2], ['take', 'skip_over_max', 'take'], 6),
                 ([9, 2, 1, 5], ['take', 'not_reached', 'not_reached', 'not_reached'], 9),
                 ([4, 7, 6, 2], ['take', 'skip_over_max', 'take', 'not_reached'], 10),
                 ([11, 6], ['skip_over_max', 'take'], 6), ([10], ['take'], 10),
                 ([5, 6, 1, 1], ['take', 'skip_over_max', 'take', 'not_reached'], 6),
                 ([2, 2, 1, 1, 9], ['take', 'take', 'take', 'take', 'not_reached'], 6),
                 ([1, 1, 1, 1, 1, 6, 1], ['take'] * 5 + ['skip_over_max', 'take'], 6)]
        for counts, actions, total in cases:
            with self.subTest(counts=counts):
                order = ['g%d' % i for i in range(len(counts))]
                self.assertEqual(self.S.pick(order, dict(zip(order, counts))), (actions, total))

    def test_pick_runs_out(self):
        for counts in ([5], [2, 2, 1], [11, 12], [], [4, 7, 8, 9]):
            with self.subTest(counts=counts):
                order = ['g%d' % i for i in range(len(counts))]
                with self.assertRaises(self.S.Stop):
                    self.S.pick(order, dict(zip(order, counts)))

    def test_extremes_closed_band(self):
        stats = {'a': {'dominance': 0.1, 'dominant_el_deg': 5.0}, 'b': {'dominance': 0.0999, 'dominant_el_deg': 5.0},
                 'c': {'dominance': 0.5, 'dominant_el_deg': 60.0}, 'd': {'dominance': 0.5, 'dominant_el_deg': 60.01},
                 'e': {'dominance': 0.51, 'dominant_el_deg': 4.9}}
        bands = {'dominance': (0.1, 0.5), 'dominant_el_deg': (5.0, 60.0)}
        self.assertEqual(self.S.extremes(stats, bands), {'b': ['dominance'], 'd': ['dominant_el_deg'],
                                                         'e': ['dominance', 'dominant_el_deg']})

    def test_finite_number(self):
        for x in (0, 1.5, -3, 1e308):
            self.assertTrue(self.S.finite_number(x), x)
        for x in (True, False, None, 'nan', float('nan'), float('inf'), -float('inf'), 10 ** 400, [1.0]):
            self.assertFalse(self.S.finite_number(x), x)

    @unittest.skipIf(numpy is None, 'no numpy in this Python')
    def test_percentile_band_n286(self):
        rng = random.Random(286)
        vals = [rng.uniform(-30.0, 90.0) for _ in range(286)]
        x = sorted(vals)
        p10 = x[29] - (x[29] - x[28]) * 0.5                   # h = 28.5: numpy's lerp for t >= 0.5
        p90 = x[257] - (x[257] - x[256]) * 0.5                # h = 256.5
        self.assertEqual(self.S.percentile_band(vals), (p10, p90))
        self.assertEqual(self.S.percentile_band(vals), tuple(float(v) for v in numpy.percentile(vals, [10, 90])))


# ---- the compute world: a made-up TS12, stand-in rule and D: files, and a registration that pins them -------------

RULE_STANDIN = '''"""A stand-in for hdri_rule.py@1e8c022 (made up for m1_h3_reserve_test): its pins and offered_ids()."""
CATALOGUE = {catalogue!r}
PEOPLE_DETECT = {people!r}
PEOPLE_DETECT_SHA256 = {people_sha!r}
FROZEN_STATS = {frozen!r}
FROZEN_STATS_SHA256 = {frozen_sha!r}
USER_CLEARED_SHA256 = {cleared_sha!r}
OFFERED = {offered!r}
FROZEN_MD5 = {fz!r}
TOUCH = {touch!r}


def offered_ids(entries=None):
    if TOUCH:                                       # a test's stand-in for a file changed while offered_ids() reads
        with open(TOUCH, 'ab') as f:
            f.write(b' ')
    return {{k: OFFERED[k] for k in sorted(OFFERED)}}


def frozen_md5s():
    return dict(FROZEN_MD5), ''
'''
ELIGIBLE_COUNTS = [4, 7, 1, 3, 2, 5]          # by rank: take 4, skip 7 (11 > 10), take 1, take 3 (8 >= 6), then stop


class World:
    """A made-up world for the compute script. Rows: six eligible groups whose counted members follow ELIGIBLE_COUNTS
    in rank order, and excluded groups for E2 (False and a non-bool 1), E3 (a counted member extreme in one statistic),
    E2 and E3 together, and E4 (no counted member). The population is 286 offered park_nature and beach_mountain ids;
    66 offered studio, night, home and office ids carry statistics far outside it, so including them would move the
    percentiles. edit(stage, obj) changes an object before it is written."""

    def __init__(self, root, edit=None, counts=ELIGIBLE_COUNTS, n_population=286, env=None):
        self.root, self.edit = root, edit or (lambda stage, obj: None)
        self.repo, self.dd = os.path.join(root, 'repo'), os.path.join(root, 'd')
        self.data = os.path.join(self.repo, *DATA_PREFIX.rstrip('/').split('/'))
        groups, table_ids = {}, {}

        def group(key, n, cls='park_nature'):
            members = ['%s_%02d' % (key[4:], i) for i in range(n)]
            groups[key] = {'members': members, 'eligible': True, 'n': n}
            for h in members:
                table_ids[h] = {'class': cls, 'group': key}
            return members

        self.eligible = ['loc:zz_ok_%d' % i for i in range(len(counts))]
        for g in self.eligible:
            group(g, 12, 'beach_mountain' if g.endswith(('1', '4')) else 'park_nature')
        specials = {'loc:zz_x_e2': (True, 2, False), 'loc:zz_x_e2int': (True, 2, 1), 'loc:zz_x_e3': (True, 3, True),
                    'loc:zz_x_e2e3': (True, 2, False), 'loc:zz_x_e4': (True, 0, True)}
        for g, (_, n_counted, _) in specials.items():
            group(g, max(n_counted, 1) + 1)
        group('loc:zz_not_a_row', 3)
        table = {'schema': 'fixture table', 'groups': groups, 'ids': table_ids}
        self.edit('table_before_sha', table)
        # the salt comes from the table's bytes, so the table is written first; links first of all (the table quotes it)
        links_sha = write(os.path.join(self.data, NAMES['ts12_links']), {'fixture': 'links'})
        table['evidence'] = {'file': 'links', 'sha256': links_sha}
        self.edit('table', table)
        table_sha = write(os.path.join(self.data, NAMES['ts12_table']), table)
        self.salt = SALT_PREFIX + table_sha
        order = [g for _, g in sorted((sha((self.salt + g).encode('utf-8')), g) for g in self.eligible)]
        self.count = dict(zip(order, counts))
        self.order = order
        counted = {g: groups[g]['members'][:self.count[g]] for g in order}
        counted.update({g: groups[g]['members'][:n] for g, (_, n, _) in specials.items()})
        offered = {}
        for g, hs in counted.items():
            for h in hs:
                offered[h] = table_ids[h]['class']
        fill = n_population - len(offered)
        for i in range(fill):
            offered['zzfill_%03d' % i] = 'park_nature' if i % 3 else 'beach_mountain'
        for cls, n in (('studio', 40), ('night', 16), ('home', 9), ('office', 1)):
            for i in range(n):
                offered['zz%s_%02d' % (cls, i)] = cls
        self.offered, self.counted = offered, counted
        # statistics: distinct values; the extreme slots (ranks 0-28 and 257-285) go to fill ids, except the designed
        # extreme members of the E3 rows
        pop = sorted(h for h, c in offered.items() if c in ('park_nature', 'beach_mountain'))
        e3_member, e2e3_member = counted['loc:zz_x_e3'][1], counted['loc:zz_x_e2e3'][0]
        fills = [h for h in pop if h.startswith('zzfill_')]
        middle = [h for h in pop if not h.startswith('zzfill_')]
        rng = random.Random(1115)
        stats = {}
        for field, first_low, scale in (('dominance', e3_member, 0.9), ('dominant_el_deg', e2e3_member, 80.0)):
            ext = list(fills)
            rng.shuffle(ext)
            low = [first_low] + [h for h in ext if h != first_low][:28]
            high = [h for h in ext if h not in low][:29]
            rest = [h for h in pop if h not in low and h not in high]
            rng.shuffle(rest)
            for r, h in enumerate(low + rest + high):
                stats.setdefault(h, {})[field] = round(scale * (r + 0.5) / len(pop) - (10.0 if field != 'dominance'
                                                                                       else 0.0), 6)
        for h, c in offered.items():
            if h not in stats:
                stats[h] = {'dominance': 5.0, 'dominant_el_deg': -60.0}         # indoor: far outside, not counted
        self.stats, self.population = stats, pop
        self.e3_member, self.e2e3_member = e3_member, e2e3_member
        self.fz = {h: hashlib.md5(h.encode()).hexdigest() for h in offered}
        frozen = {'meta': {'what': 'fixture'}, 'stats': {}}
        for h, s in stats.items():
            frozen['stats']['v3|md5:' + self.fz[h]] = dict(s, hdri_id=h, md5=self.fz[h], version='v3')
        frozen['stats']['v2|md5:' + self.fz[pop[0]]] = {'hdri_id': pop[0], 'md5': self.fz[pop[0]], 'version': 'v2',
                                                        'dominance': 99.0, 'dominant_el_deg': 99.0}
        self.edit('frozen', frozen)
        self.frozen_path = os.path.join(self.dd, 'hdri_stats_frozen.json')
        frozen_sha = write(self.frozen_path, frozen)
        rows = []
        for g in self.eligible + list(specials):
            flag = specials[g][2] if g in specials else True
            cset = set(counted[g])
            rows.append({'group': g, 'n': groups[g]['n'], 'n_offered_352': len(cset),
                         'passes_c1_recommended_pick_rule': flag,
                         'members': [{'id': h, 'class': table_ids[h]['class'], 'offered_352': h in cset,
                                      'contrast': 'low', 'time_of_day': 'night', 'name': h}   # not the catalogue's
                                     for h in groups[g]['members']]})
        by_class = {}
        for c in offered.values():
            by_class[c] = by_class.get(c, 0) + 1
        self.twins = {'zz_twin_a': order[0], 'zz_twin_b': order[1], 'zz_twin_c': 'loc:zz_x_e4'}
        report = {'schema': 'fixture report', 'table_sha256': table_sha, 'links_sha256': links_sha,
                  'puresky_variants_not_pooled': dict(self.twins),
                  'pool_check': {'offered_352_by_class': by_class},
                  'eligible_groups': {'c1_condition_5_variants': {'applied': 'general'}, 'groups': rows}}
        self.edit('report', report)
        report_sha = write(os.path.join(self.data, NAMES['ts12_report']), report)
        self.table, self.report = table, report
        files = {}
        self.labels = {h: {'contrast': 'high' if h.endswith('0') else 'medium',
                           'time_of_day': None if h.endswith('3') else 'midday'} for h in offered}
        for name in ('catalogue', 'people_detect', 'ph_api_hdris', 'ts12_builder', 'ts12_checker', 'ts12_probe_r1c',
                     'stats_code_precompute', 'stats_code_freeze', 'text', 'schema'):
            p = os.path.join(self.dd, name + '.json')
            content = {'fixture': name}
            if name == 'catalogue':
                content['entries'] = {h: dict(lab, pool=True) for h, lab in self.labels.items()}
            self.edit('file:' + name, content)
            files[name] = (p, write(p, content))
        env_meter_sha = write(os.path.join(self.repo, 'mh_env', 'env_meter.py'), b'# fixture env_meter\n')
        rule = {'catalogue': files['catalogue'][0], 'people': files['people_detect'][0],
                'people_sha': files['people_detect'][1], 'frozen': self.frozen_path, 'frozen_sha': frozen_sha,
                'cleared_sha': sha(b'[]'), 'offered': offered, 'fz': self.fz, 'touch': None}
        self.edit('rule', rule)
        self.rule_path = os.path.join(self.dd, 'hdri_rule_1e8c022.py')
        rule_sha = write(self.rule_path, RULE_STANDIN.format(**rule).encode('utf-8'))
        offered_sha = sha('\n'.join(sorted(offered)).encode('utf-8'))
        dpin = lambda name: {'d_path': files[name][0], 'sha256': files[name][1], 'runtime': False}  # noqa: E731
        reg = {
            'schema': REG_SCHEMA,
            'text': dict(dpin('text'), role='fixture'),
            'schema_file': dict(dpin('schema'), role='fixture'),
            'inputs': {
                'ts12_table': {'path': DATA_PREFIX + NAMES['ts12_table'], 'sha256': table_sha, 'runtime': True},
                'ts12_links': {'path': DATA_PREFIX + NAMES['ts12_links'], 'sha256': links_sha, 'runtime': True},
                'ts12_report': {'path': DATA_PREFIX + NAMES['ts12_report'], 'sha256': report_sha, 'runtime': True},
                'ts12_builder': dpin('ts12_builder'), 'ts12_checker': dpin('ts12_checker'),
                'ts12_probe_r1c': dpin('ts12_probe_r1c'),
                'hdri_rule_for_offered': {'path': 'design/primitives/serverlib/hdri_rule.py', 'git_commit': '1e8c022',
                                          'sha256': rule_sha, 'runtime': False},
                'people_detect': dpin('people_detect'), 'catalogue': dpin('catalogue'),
                'ph_api_hdris': dpin('ph_api_hdris'),
                'frozen_stats': {'d_path': self.frozen_path, 'sha256': frozen_sha, 'runtime': False},
                'stats_code_env_meter': {'path': 'mh_env/env_meter.py', 'git_commit': '0f51567',
                                         'sha256': env_meter_sha, 'runtime': False},
                'stats_code_precompute': dpin('stats_code_precompute'),
                'stats_code_freeze': dpin('stats_code_freeze'),
                'user_cleared_sha256': sha(b'[]'),
                'offered_ids_sha256': offered_sha},
            'hdri': {
                'classes': ['park_nature', 'beach_mountain'],
                'pool': {'n_ids': len(table_ids)},
                'eligibility': {
                    'E1': {'row_set': 'report.eligible_groups.groups'},
                    'E2': {'flag': 'passes_c1_recommended_pick_rule', 'must_be': True,
                           'condition_5_variant': 'general'},
                    'E3': {'kind': 'measured_filter', 'stats_file': 'inputs.frozen_stats',
                           'population': {'classes': ['park_nature', 'beach_mountain'], 'n': 286},
                           'statistics': [{'measures': 'contrast', 'field': 'dominance'},
                                          {'measures': 'time_of_day', 'field': 'dominant_el_deg'}],
                           'percentiles': [10, 90],
                           'method': "numpy.percentile(numpy.asarray(values, dtype=numpy.float64), [10, 90], "
                                     "method='linear')"},
                    'E4': {'min_count': 1}},
                'count': {'reading': 'offered_ids'},
                'salt': {'utf8': self.salt, 'n_bytes': len(self.salt.encode('utf-8')),
                         'sha256_of_salt': sha(self.salt.encode('utf-8'))},
                'rank': {'call': "hashlib.sha256(SALT + group_id.encode('utf-8')).hexdigest()",
                         'order': 'ascending by (rank_hex, group_id)'},
                'pick': {'min_count': 6, 'max_count': 10}},
            'camera': {'band': {'yaw_abs_deg': [50.0, 60.0], 'pitch_abs_max_deg': 10.0, 'mirrored': True,
                                'closed': True},
                       'margin': {'min_deg': 10.0, 'metric': 'great_circle', 'float': 'float64'}},
            'computation': {'script': 'design/primitives/serverlib/tools/compute_h3_reserve.py', 'runs': 1,
                            'output': DATA_PREFIX + 'h3_reserve_list.json',
                            'log': os.path.join(self.dd, 'compute.log'),
                            'environment': copy.deepcopy(env)}}
        self.edit('registration', reg)
        self.reg = reg
        self.reg_path = os.path.join(self.data, 'h3_reserve_registration.json')
        self.reg_sha = write(self.reg_path, reg)
        self.out = os.path.join(self.data, 'h3_reserve_list.json')
        self.log = os.path.join(self.dd, 'compute.log')

    def run(self, S, *extra, reg_sha=None):
        args = ['--registration-sha256', reg_sha or self.reg_sha, '--hdri-rule', self.rule_path,
                '--commit', '1e8c022', '--repo', self.repo, '--log', self.log] + list(extra)
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            status = S.main(args)
        return status, out.getvalue() + err.getvalue()


@unittest.skipIf(numpy is None, 'no numpy in this Python: the compute runs need it')
class ComputeRun(unittest.TestCase):
    """The compute script on a made-up world: the list against an independent recomputation, and every stop."""

    NEVER = {'names': ['ZZ_NO_TARGET'], 'prefixes': ['ZZ_NO_PREFIX_']}

    @classmethod
    def setUpClass(cls):
        """The script's ruled environment is replaced by this interpreter's own, so S3 passes here; each S3 test then
        changes one registered item (and the constant with it, so S2 passes)."""
        cls.S = load_script()
        cls.LIVE = cls.S.environment_now()
        cls.ENV = dict(copy.deepcopy(cls.LIVE), numpy_simd_never=copy.deepcopy(cls.NEVER))
        cls.S.ENVIRONMENT = copy.deepcopy(cls.LIVE)
        cls.S.SIMD_NEVER = copy.deepcopy(cls.NEVER)

    def setUp(self):
        self.tmp = os.path.realpath(tempfile.mkdtemp(prefix='cg-m1-h3c-'))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def world(self, edit=None, **kw):
        kw.setdefault('env', self.ENV)
        return World(os.path.join(self.tmp, 'w%d' % len(os.listdir(self.tmp))), edit, **kw)

    def expect(self, w):
        """The list's content recomputed here, from the world's design, without the script's code."""
        pop = w.population
        bands = {}
        for f in ('dominance', 'dominant_el_deg'):
            x = sorted(w.stats[h][f] for h in pop)
            bands[f] = (x[29] - (x[29] - x[28]) * 0.5, x[257] - (x[257] - x[256]) * 0.5)
        extreme = {}
        for h in pop:
            bad = [f for f in ('dominance', 'dominant_el_deg') if not bands[f][0] <= w.stats[h][f] <= bands[f][1]]
            if bad:
                extreme[h] = bad
        taken, total, actions = [], 0, []
        for g in w.order:
            if total >= 6:
                actions.append('not_reached')
            elif total + w.count[g] > 10:
                actions.append('skip_over_max')
            else:
                actions.append('take')
                taken.append(g)
                total += w.count[g]
        return bands, extreme, taken, total, actions

    def test_list_matches_an_independent_recomputation(self):
        w = self.world()
        status, out = w.run(self.S)
        self.assertEqual(status, 0, out)
        with open(w.out, 'rb') as f:
            raw = f.read()
        raw.decode('ascii')
        lst = json.loads(raw)
        bands, extreme, taken, total, actions = self.expect(w)
        self.assertEqual(lst['schema'], LIST_SCHEMA)
        self.assertEqual(lst['registration_sha256'], w.reg_sha)
        self.assertEqual(lst['computed']['script']['path'], 'design/primitives/serverlib/tools/compute_h3_reserve.py')
        with open(SCRIPT, 'rb') as f:
            self.assertEqual(lst['computed']['script']['sha256'], sha(f.read()))
        self.assertEqual(lst['computed']['hdri_rule_for_offered_sha256'],
                         w.reg['inputs']['hdri_rule_for_offered']['sha256'])
        self.assertEqual(lst['computed']['worktree_commit'], '1e8c022')
        self.assertEqual(sorted(lst['computed']), ['environment', 'hdri_rule_for_offered_sha256', 'script', 'time_est',
                                                   'worktree_commit'])
        self.assertEqual(lst['computed']['environment'], self.LIVE)           # the checked values, and no path
        self.assertNotIn(sys.executable.encode(), raw)
        self.assertEqual(self.S.home_paths(raw.decode('ascii')), [])
        self.assertEqual(lst['offered_cross_check'], {
            'offered_ids_sha256': sha('\n'.join(sorted(w.offered)).encode()), 'n_offered': 352,
            'user_cleared_sha256': w.reg['inputs']['user_cleared_sha256'],
            'report_flags_agree': True, 'class_counts_agree': True, 'catalogue_unchanged': True})
        self.assertEqual(lst['thresholds'], [
            {'measures': 'contrast', 'field': 'dominance', 'n': 286, 'p10': bands['dominance'][0],
             'p90': bands['dominance'][1]},
            {'measures': 'time_of_day', 'field': 'dominant_el_deg', 'n': 286, 'p10': bands['dominant_el_deg'][0],
             'p90': bands['dominant_el_deg'][1]}])
        self.assertEqual(lst['extreme_ids'], extreme)
        self.assertGreaterEqual(len(extreme), 58)             # 29 + 29 per statistic; the two sets may overlap
        self.assertEqual(lst['extreme_ids'][w.e3_member], ['dominance'])
        self.assertEqual(lst['extreme_ids'][w.e2e3_member], ['dominant_el_deg'])
        self.assertEqual(lst['excluded'], [
            {'group': 'loc:zz_x_e2', 'fails': ['E2']},
            {'group': 'loc:zz_x_e2e3', 'fails': ['E2', 'E3'], 'extreme_counted': [w.e2e3_member]},
            {'group': 'loc:zz_x_e2int', 'fails': ['E2']},
            {'group': 'loc:zz_x_e3', 'fails': ['E3'], 'extreme_counted': [w.e3_member]},
            {'group': 'loc:zz_x_e4', 'fails': ['E4']}])
        self.assertEqual([r['group'] for r in lst['ranked']], w.order)
        self.assertEqual([r['rank_hex'] for r in lst['ranked']],
                         [sha((w.salt + g).encode('utf-8')) for g in w.order])
        self.assertEqual([r['action'] for r in lst['ranked']], actions)
        self.assertEqual(actions, ['take', 'skip_over_max', 'take', 'take', 'not_reached', 'not_reached'])
        self.assertEqual([r['count'] for r in lst['ranked']], ELIGIBLE_COUNTS)
        self.assertEqual({r['n_pool'] for r in lst['ranked']}, {12})
        self.assertEqual(lst['reserved_groups'], taken)
        self.assertEqual(lst['reserved_ids'], {g: sorted(w.table['groups'][g]['members']) for g in taken})
        self.assertEqual(lst['reserved_variants'], {g: sorted(v for v, tg in w.twins.items() if tg == g)
                                                    for g in taken})
        self.assertEqual(lst['reserved_variants'][w.order[0]], ['zz_twin_a'])          # order[1] is skipped
        self.assertEqual(lst['counted_ids'], sorted(h for g in taken for h in w.counted[g]))
        self.assertEqual(lst['total_counted'], total)
        self.assertEqual(total, 8)
        for h in lst['counted_ids']:
            self.assertEqual(lst['report_only'][h], dict(w.labels[h], dominance=w.stats[h]['dominance'],
                                                         dominant_el_deg=w.stats[h]['dominant_el_deg']))
        self.assertTrue(any(lst['report_only'][h]['time_of_day'] is None for h in lst['report_only']))
        with open(w.log, encoding='utf-8') as f:
            log = f.read()
        self.assertTrue(log.startswith('interpreter ' + sys.executable + '; '), log[:200])   # only the log has it
        self.assertIn('-'.join(platform.libc_ver()), log.splitlines()[0])
        self.assertIn('wrote ' + w.out + ' sha256 ' + sha(raw), log)
        body = {k: v for k, v in lst.items() if k != 'computed'}
        canon = json.dumps(body, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False)
        self.assertIn('canonical sha256 (the list without computed; step 5): ' + sha(canon.encode('ascii')), log)
        # the runtime reads what the script wrote
        R = load_rule()
        point(R, w.data, w.reg_sha, sha(raw))
        self.assertIsNotNone(R._h3()[0], R._h3()[1])
        for g in taken:
            for h in w.table['groups'][g]['members']:
                self.assertTrue(R.reserved(h)[0], h)
        self.assertFalse(R.reserved(w.order[1][4:] + '_00')[0])          # the skipped group stays drawable

    def test_indoor_ids_are_outside_the_population(self):
        """With the 66 indoor ids in the population, both bands would move (their statistics are far outside)."""
        w = self.world()
        status, _ = w.run(self.S)
        self.assertEqual(status, 0)
        with open(w.out, encoding='ascii') as f:
            lst = json.load(f)
        all_offered = sorted(w.stats[h]['dominance'] for h in w.offered)
        self.assertNotEqual(lst['thresholds'][0]['p90'], float(numpy.percentile(all_offered, 90)))
        self.assertFalse(any(h.startswith(('zzstudio', 'zznight', 'zzhome', 'zzoffice')) for h in lst['extreme_ids']))

    def stops(self, w, *extra, reg_sha=None, why='', no_list=True):
        status, out = w.run(self.S, *extra, reg_sha=reg_sha)
        self.assertEqual(status, 3, out)
        self.assertIn('STOP: ', out)
        self.assertIn(why, out)
        if no_list:
            self.assertFalse(os.path.exists(w.out), 'a list was written by a stopped run')
        return out

    def test_stops_on_the_wrong_registration_sha(self):
        self.stops(self.world(), reg_sha='0' * 64, why='the registration')
        self.stops(self.world(), reg_sha='XYZ', why='64 hex digits')       # a fresh world: the log is made once

    def test_never_writes_over_a_list_or_a_log(self):
        w = self.world()
        write(w.out, {'earlier': True})
        self.stops(w, why='never written over', no_list=False)
        with open(w.out, encoding='utf-8') as f:
            self.assertEqual(json.load(f), {'earlier': True})
        w2 = self.world()
        write(w2.log, b'earlier\n')
        status, out = w2.run(self.S)
        self.assertEqual(status, 3)
        self.assertFalse(os.path.exists(w2.out))
        with open(w2.log, 'rb') as f:
            self.assertEqual(f.read(), b'earlier\n')

    def test_stops_on_registration_constants(self):
        edits = {
            'pick': (lambda r: r['hdri']['pick'].__setitem__('max_count', 11), 'pick'),
            'population n': (lambda r: r['hdri']['eligibility']['E3']['population'].__setitem__('n', 352),
                             'E3 population'),
            'population classes': (lambda r: r['hdri']['eligibility']['E3']['population'].__setitem__(
                'classes', ['park_nature', 'beach_mountain', 'studio']), 'E3 population'),
            'statistic': (lambda r: r['hdri']['eligibility']['E3']['statistics'][1].__setitem__(
                'field', 'peak_el_deg'), 'E3 statistics'),
            'method': (lambda r: r['hdri']['eligibility']['E3'].__setitem__('method', 'numpy.percentile(x)'),
                       'E3 percentiles and method'),
            'percentiles': (lambda r: r['hdri']['eligibility']['E3'].__setitem__('percentiles', [5, 95]),
                            'E3 percentiles and method'),
            'E4': (lambda r: r['hdri']['eligibility'].__setitem__('E4', {'min_count': 0}), 'E4'),
            'E2': (lambda r: r['hdri']['eligibility']['E2'].__setitem__('must_be', 1), 'E2'),
            'classes': (lambda r: r['hdri'].__setitem__('classes', ['park_nature']), 'classes'),
            'salt': (lambda r: r['hdri']['salt'].__setitem__('utf8', SALT_PREFIX + 'f' * 64), 'salt'),
            'salt sha': (lambda r: r['hdri']['salt'].__setitem__('sha256_of_salt', '0' * 64), 'salt'),
            'rank': (lambda r: r['hdri']['rank'].__setitem__('order', 'descending'), 'rank'),
            'script': (lambda r: r['computation'].__setitem__('runs', 2), 'computation'),
            'schema': (lambda r: r.__setitem__('schema', 'h3_reserve_registration v0'), 'schema string'),
            'environment item': (lambda r: r['computation']['environment'].__setitem__('numpy', '0.0'),
                                 'ruled constants: environment'),       # S2's stop, not S3's
            'environment item missing': (lambda r: r['computation']['environment'].pop('numpy_simd'),
                                         'ruled constants: environment'),
            'never-list': (lambda r: r['computation']['environment']['numpy_simd_never'].__setitem__('prefixes', []),
                           'ruled constants: environment'),
            'log path relative': (lambda r: r['computation'].__setitem__('log', 'compute.log'),
                                  'ruled constants: the log path'),
        }
        for label, (edit, why) in edits.items():
            with self.subTest(label):
                self.stops(self.world(lambda stage, obj: edit(obj) if stage == 'registration' else None), why=why)

    def env_stop(self, edit, why='not the registered one'):
        """S3: one registered item differs from the running one; the script's constant follows the registration, so
        S2 passes and S3 stops."""
        env = copy.deepcopy(self.ENV)
        edit(env)
        if why == 'not the registered one':                       # never vacuous: the registered item is not live
            self.assertNotEqual({k: env[k] for k in self.LIVE}, self.LIVE)
        self.S.ENVIRONMENT = {k: env[k] for k in self.LIVE}
        self.S.SIMD_NEVER = {k: env['numpy_simd_never'][k] for k in ('names', 'prefixes')}
        try:
            return self.stops(self.world(env=env), why=why)
        finally:
            self.S.ENVIRONMENT, self.S.SIMD_NEVER = copy.deepcopy(self.LIVE), copy.deepcopy(self.NEVER)

    def test_stops_on_the_environment(self):
        cases = {
            'python': lambda e: e.__setitem__('python', '2.7.18'),
            'numpy': lambda e: e.__setitem__('numpy', '0.0.1'),
            'numpy file': lambda e: e.__setitem__('numpy_function_base_impl_sha256', '6' * 64),
            'blas name': lambda e: e['blas'].__setitem__('name', 'zz-blas'),
            'blas version': lambda e: e['blas'].__setitem__('version', '0.0.0.0'),
            'core': lambda e: e['openblas_runtime'].__setitem__('corename', 'ZZ_CORE'),
            'threads': lambda e: e['openblas_runtime'].__setitem__('num_threads', 1000003),
            'baseline': lambda e: e['numpy_simd'].__setitem__('baseline', ['ZZ_TARGET']),
            'dispatch': lambda e: e['numpy_simd'].__setitem__('dispatch_enabled', ['AVX512F']),   # 17:32's example
            'dispatch, one more': lambda e: e['numpy_simd'].__setitem__(
                'dispatch_enabled', e['numpy_simd']['dispatch_enabled'] + ['ZZ_TARGET']),
            'a variable': lambda e: e['env'].__setitem__('NPY_DISABLE_CPU_FEATURES', 'ZZ_OTHER'),
            'a variable registered absent': lambda e: e['env'].__setitem__('OPENBLAS_NUM_THREADS', None),
        }
        for label, edit in cases.items():
            with self.subTest(label):
                self.env_stop(edit)
        targets = self.LIVE['numpy_simd']['baseline'] + self.LIVE['numpy_simd']['dispatch_enabled']
        if targets:
            with self.subTest('the never-list names a target numpy runs'):
                self.env_stop(lambda e: e['numpy_simd_never'].update(names=[targets[0]], prefixes=[]),
                              why="numpy's SIMD baseline or enabled dispatch has")
            with self.subTest('the never-list prefixes a target numpy runs'):
                self.env_stop(lambda e: e['numpy_simd_never'].update(names=[], prefixes=[targets[-1][:3]]),
                              why="numpy's SIMD baseline or enabled dispatch has")
        with self.subTest('a variable missing at run time'), mock.patch.dict(os.environ):
            os.environ.pop('OPENBLAS_NUM_THREADS', None)
            self.stops(self.world(), why="'OPENBLAS_NUM_THREADS': None")
        with self.subTest('a variable different at run time'), mock.patch.dict(os.environ, OPENBLAS_NUM_THREADS='7'):
            self.stops(self.world(), why="'OPENBLAS_NUM_THREADS': '7'")

    def test_the_log(self):
        """One fixed log (computation.log), created with mode 'x' before S1, kept on a stop; a re-run needs a ruling
        (17:27 ruling 6)."""
        w = self.world()
        out = self.stops(w, reg_sha='0' * 64, why='the registration')        # S1: after the log was created
        with open(w.log, encoding='utf-8') as f:
            kept = f.read()
        self.assertIn('STOP: the registration', kept)
        status, out = w.run(self.S)                                          # the right sha now: still refused
        self.assertEqual(status, 3)
        self.assertIn('cannot be created new', out)
        self.assertFalse(os.path.exists(w.out))
        with open(w.log, encoding='utf-8') as f:
            self.assertEqual(f.read(), kept)
        w2 = self.world()
        other = os.path.join(w2.dd, 'other.log')
        self.stops(w2, '--log', other, why="is not the registration's computation.log")
        self.assertFalse(os.path.exists(w2.log))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.S.main(['--registration-sha256', w2.reg_sha, '--hdri-rule', w2.rule_path, '--commit', '1e8c022',
                         '--repo', w2.repo])                                 # no --log: refused by argparse
        self.assertFalse(os.path.exists(w2.out))

    def test_stops_on_a_home_path(self):
        """D9: the registration, its text, its schema and the list hold no home path."""
        cases = {
            'registration': (lambda stage, obj: obj.__setitem__('note', 'copied from /home/u/x')
                             if stage == 'registration' else None, 'the registration holds a home path'),
            'text': (lambda stage, obj: obj.__setitem__('x', 'see ~/notes') if stage == 'file:text' else None,
                     "the registration's text holds a home path"),
            'schema': (lambda stage, obj: obj.__setitem__('x', 'C:\\Users\\u') if stage == 'file:schema' else None,
                       "the registration's schema holds a home path"),
            'the list (a catalogue label)': (
                lambda stage, obj: [e.__setitem__('contrast', '/Users/u') for e in obj['entries'].values()]
                if stage == 'file:catalogue' else None, 'the list holds a home path'),
        }
        for label, (edit, why) in cases.items():
            with self.subTest(label):
                self.stops(self.world(edit), why=why)

    def test_no_negative_zero_is_written(self):
        """Floats are written as x + 0.0 (17:27 NIT 9): a -0.0 statistic is written 0.0."""
        def neg_zero(stage, obj):
            if stage == 'frozen':
                for r in obj['stats'].values():
                    if r['hdri_id'].startswith('zz_ok_') and r['hdri_id'].endswith('_00'):
                        r['dominant_el_deg'] = -0.0
        w = self.world(neg_zero)
        status, out = w.run(self.S)
        self.assertEqual(status, 0, out)
        with open(w.out, 'rb') as f:
            raw = f.read()
        with open(w.frozen_path, 'rb') as f:
            self.assertIn(b'-0.0', f.read())
        self.assertNotIn(b'-0.0', raw)
        lst = json.loads(raw)
        zeros = [h for h in lst['report_only'] if h.endswith('_00')]
        self.assertTrue(zeros)
        for h in zeros:
            self.assertEqual(math.copysign(1.0, lst['report_only'][h]['dominant_el_deg']), 1.0)

    def test_stops_when_the_catalogue_changes_during_offered_ids(self):
        """The catalogue is read again after offered_ids() (D1): a change while it ran stops the compute."""
        def touch(stage, obj):
            if stage == 'rule':
                obj['touch'] = obj['catalogue']
        self.stops(self.world(touch), why='inputs.catalogue, after offered_ids()')

    def test_stops_on_a_changed_input(self):
        for target in ('table', 'links', 'report', 'frozen', 'catalogue', 'text', 'schema', 'env_meter', 'rule'):
            with self.subTest(target=target):
                w = self.world()
                path = {'table': os.path.join(w.data, NAMES['ts12_table']),
                        'links': os.path.join(w.data, NAMES['ts12_links']),
                        'report': os.path.join(w.data, NAMES['ts12_report']), 'frozen': w.frozen_path,
                        'catalogue': w.reg['inputs']['catalogue']['d_path'], 'text': w.reg['text']['d_path'],
                        'schema': w.reg['schema_file']['d_path'],
                        'env_meter': os.path.join(w.repo, 'mh_env', 'env_meter.py'), 'rule': w.rule_path}[target]
                with open(path, 'ab') as f:
                    f.write(b'\n')
                self.stops(w, why='not the pinned')

    def test_stops_on_ts12_cross_quotes(self):
        cases = {'report quotes another table': (lambda o: o.__setitem__('table_sha256', 'f' * 64), "each other's"),
                 'report quotes other links': (lambda o: o.__setitem__('links_sha256', 'f' * 64), "each other's"),
                 'variant': (lambda o: o['eligible_groups']['c1_condition_5_variants'].__setitem__(
                     'applied', 'strict'), 'condition 5 variant')}
        for label, (edit, why) in cases.items():
            with self.subTest(label):
                self.stops(self.world(lambda stage, obj: edit(obj) if stage == 'report' else None), why=why)
        self.stops(self.world(lambda stage, obj: obj['evidence'].__setitem__('sha256', 'f' * 64)
                              if stage == 'table' else None), why="each other's")

    def test_stops_on_the_offered_cross_check(self):
        def flip(stage, obj):
            if stage == 'report':
                m = obj['eligible_groups']['groups'][0]['members'][-1]
                m['offered_352'] = True                             # a member offered_ids() does not offer
        self.stops(self.world(flip), why='offered_352 flag')

        def flag_int(stage, obj):
            if stage == 'report':
                m = obj['eligible_groups']['groups'][0]['members'][0]
                m['offered_352'] = 1                                # true, but not the JSON boolean
        self.stops(self.world(flag_int), why='offered_352 flag')

        def extra(stage, obj):
            if stage == 'rule':
                obj['offered'] = dict(obj['offered'], zzextra='park_nature')     # the registration keeps the 352
        self.stops(self.world(extra), why='offered_ids() has sha256')

        def classes(stage, obj):
            if stage == 'report':
                obj['pool_check']['offered_352_by_class']['studio'] = 41
        self.stops(self.world(classes), why='class counts')

        def rule_pin(stage, obj):
            if stage == 'rule':
                obj['frozen_sha'] = 'e' * 64
        self.stops(self.world(rule_pin), why='hdri_rule.FROZEN_STATS_SHA256')

    def test_stops_unless_the_population_is_286(self):
        self.stops(self.world(n_population=285), why='the population has 285 ids')
        self.stops(self.world(n_population=287), why='the population has 287 ids')

    def test_stops_on_a_counted_member_outside_the_population(self):
        def studio(stage, obj):
            if stage == 'rule':
                obj['offered']['zz_x_e3_00'] = 'studio'             # a counted member, offered as studio
        def counts(stage, obj):
            if stage == 'report':
                obj['pool_check']['offered_352_by_class']['studio'] += 1
                obj['pool_check']['offered_352_by_class']['park_nature'] -= 1
        def both(stage, obj):
            studio(stage, obj)
            counts(stage, obj)
        self.stops(self.world(both, n_population=287), why='outside the population')

    def test_stops_on_statistics(self):
        cases = {'missing': lambda s: s.pop('dominance'), 'null': lambda s: s.__setitem__('dominance', None),
                 'bool': lambda s: s.__setitem__('dominant_el_deg', True),
                 'NaN': lambda s: s.__setitem__('dominant_el_deg', float('nan')),
                 'a str': lambda s: s.__setitem__('dominance', '0.5')}
        for label, edit in cases.items():
            with self.subTest(label):
                def e(stage, obj, edit=edit):
                    if stage == 'frozen':
                        rec = next(r for k, r in sorted(obj['stats'].items())
                                   if k.startswith('v3|') and r['hdri_id'].startswith('zzfill_'))
                        edit(rec)
                self.stops(self.world(e), why='not a finite number')

        def twice(stage, obj):
            if stage == 'frozen':
                k, r = next((k, r) for k, r in sorted(obj['stats'].items()) if r['hdri_id'].startswith('zzfill_'))
                obj['stats']['v3|md5:' + '0' * 32] = dict(r, md5='0' * 32)
        self.stops(self.world(twice), why='not exactly one v3 frozen-stats record')

    def test_stops_on_e1(self):
        def not_eligible(stage, obj):
            if stage == 'table':
                obj['groups']['loc:zz_x_e2']['eligible'] = 'yes'
        self.stops(self.world(not_eligible), why='E1')

        def studio_member(stage, obj):
            if stage == 'table':
                obj['ids']['zz_x_e4_00']['class'] = 'studio'
        self.stops(self.world(studio_member), why='E1')

        def other_members(stage, obj):
            if stage == 'report':
                obj['eligible_groups']['groups'][-1]['members'].pop()
        self.stops(self.world(other_members), why="the row's members")

        def n_offered(stage, obj):
            if stage == 'report':
                obj['eligible_groups']['groups'][0]['n_offered_352'] += 1
        self.stops(self.world(n_offered), why='n_offered_352')

        def two_rows(stage, obj):
            if stage == 'report':
                obj['eligible_groups']['groups'].append(obj['eligible_groups']['groups'][0])
        self.stops(self.world(two_rows), why='two rows')

    def test_stops_when_the_list_runs_out(self):
        self.stops(self.world(counts=[2, 2, 1, 7, 8, 9]), why='runs out at 5')

    def test_takes_up_to_ten(self):
        w = self.world(counts=[4, 7, 6, 2, 3, 3])
        status, out = w.run(self.S)
        self.assertEqual(status, 0, out)
        with open(w.out, encoding='ascii') as f:
            lst = json.load(f)
        self.assertEqual([r['action'] for r in lst['ranked']],
                         ['take', 'skip_over_max', 'take', 'not_reached', 'not_reached', 'not_reached'])
        self.assertEqual(lst['total_counted'], 10)
        self.assertEqual(len(lst['counted_ids']), 10)


@needs_file(DATA_PREFIX + 'h3_reserve_registration.json', 'the registration of the held-out view band')
@needs_file(DATA_PREFIX + 'h3_reserve_list.json', 'the held-out reserve list')
@needs_file([DATA_PREFIX + n for n in NAMES.values()], 'the location-group tables the registration pins')
class Committed(unittest.TestCase):
    """The committed state. Before P2's code commit sets the pins, every H3 function refuses. After it, the committed
    registration and list are read, and checked against TS12's table, the ruled band and the known views."""

    def test_committed_state(self):
        R = load_rule()
        if R.H3_REGISTRATION_SHA256 is None or R.H3_LIST_SHA256 is None:
            self.assertIsNone(R._h3()[0])
            for h in ('zz_any', ''):
                self.assertTrue(R.reserved(h)[0])
                self.assertFalse(R.drawable(h)[0])
            self.assertEqual((R.drawable_ids(), R.reserve_lights()), ({}, []))
            self.assertEqual(R.view_zone(0.0, 0.0)[:2], ('band', None))
            return
        st, why = R._h3()
        self.assertIsNotNone(st, 'the committed H3 files do not check; the reason is withheld here, since it may name '
                                 'a group or an id: read hdri_rule._h3() on the trusted side')
        with open(R.H3_REGISTRATION, 'rb') as f:
            reg = json.loads(f.read())
        with open(R.H3_LIST, 'rb') as f:
            lst = json.loads(f.read())
        self.assertEqual(reg['camera']['band'], {'yaw_abs_deg': [50.0, 60.0], 'pitch_abs_max_deg': 10.0,
                                                 'mirrored': True, 'closed': True})
        self.assertEqual(reg['camera']['margin']['min_deg'], MIN_MARGIN)
        self.assertEqual(reg['hdri']['salt']['utf8'], SALT_PREFIX + TS12_TABLE_SHA256)
        self.assertEqual(sha(reg['hdri']['salt']['utf8'].encode('utf-8')), SALT_SHA256)
        self.assertEqual(reg['inputs']['ts12_table']['sha256'], TS12_TABLE_SHA256)
        self.assertEqual(reg['hdri']['eligibility']['E3']['population']['n'], 286)
        self.assertTrue(6 <= lst['total_counted'] <= 10)
        self.assertEqual(st['band'], BAND)
        for v in reg['camera']['views']:
            with self.subTest(view=v['name']):
                self.assertGreaterEqual(v['margin_deg'], MIN_MARGIN)
                if not isinstance(v['yaw_deg'], list) and not isinstance(v['pitch_deg'], list):
                    zone, m, _ = R.view_zone(v['yaw_deg'], v['pitch_deg'])
                    self.assertEqual(zone, 'clear')
                    self.assertAlmostEqual(m, v['margin_deg'], delta=0.0006)
        # From here on, counts and sha256s only: no reserved id or group key reaches a failure message (18:29 ruling 3)
        self.assertEqual(len(st['pool']), reg['hdri']['pool']['n_ids'])
        held = [h for g in lst['reserved_groups'] for h in lst['reserved_ids'][g] + lst['reserved_variants'][g]]
        self.assertEqual((len(set(held)), len(st['held'])), (len(held), len(held)))
        self.assertEqual(digest(st['held']), digest(held))
        self.assertEqual(sum(R.reserved(h) == (True, 'H3 held-out reserve') for h in held), len(held))
        self.assertEqual(sum(R.drawable(h)[0] is not False for h in held), 0)
        counted = lst['counted_ids']
        self.assertEqual((len(set(counted) - st['pool']), len(set(counted) - set(st['held']))), (0, 0))
        self.assertEqual(digest(st['counted']), digest(counted))
        self.assertEqual(len(set(R.reserve_lights()) - set(counted)), 0)
        drawn, want = R.drawable_ids(), set(R.offered_ids()) - set(st['held'])
        self.assertEqual(len(set(drawn) & set(st['held'])), 0)
        self.assertEqual((len(drawn), digest(drawn)), (len(want), digest(want)))


@unittest.skipIf(numpy is None, 'no numpy in this Python: S3 reads numpy')
class EnvironmentReader(unittest.TestCase):
    """S3's readings in a fresh interpreter (17:27 ruling 2). With the three variables, OpenBLAS runs the Haswell core
    on one thread and numpy's baseline and enabled dispatch hold no X86_V4 or AVX512_* target. Before numpy is
    imported nothing is read (RTLD_NOLOAD never loads a second copy). x86-64 with scipy-openblas only."""

    VARS = {'OPENBLAS_NUM_THREADS': '1', 'OPENBLAS_CORETYPE': 'HASWELL', 'NPY_DISABLE_CPU_FEATURES': 'X86_V4 AVX512_ICL'}
    LOAD = ("import importlib.util, json, sys, types\n"
            "sp = importlib.util.spec_from_file_location('m1_h3_env_probe', sys.argv[1])\n"
            "m = importlib.util.module_from_spec(sp)\n"
            "sp.loader.exec_module(m)\n")

    def setUp(self):
        if platform.machine().lower() not in ('x86_64', 'amd64'):
            self.skipTest('x86-64 only')
        if numpy.__config__.CONFIG.get('Build Dependencies', {}).get('blas', {}).get('name') != 'scipy-openblas':
            self.skipTest('this numpy is not built with scipy-openblas')

    def run_code(self, code, extra):
        env = {k: v for k, v in os.environ.items() if k not in self.VARS and not k.startswith(('OMP_', 'MKL_'))}
        env.update(extra)
        r = subprocess.run([sys.executable, '-I', '-B', '-c', self.LOAD + code, SCRIPT], env=env,
                           capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])
        return json.loads(r.stdout)

    def test_with_the_three_variables(self):
        got = self.run_code('print(json.dumps(m.environment_now()))', self.VARS)
        self.assertEqual(got['env'], self.VARS)
        self.assertEqual(got['openblas_runtime'], {'corename': 'Haswell', 'num_threads': 1})
        for t in got['numpy_simd']['baseline'] + got['numpy_simd']['dispatch_enabled']:
            self.assertFalse(t == 'X86_V4' or t.startswith('AVX512_'), t)

    def test_without_the_variables(self):
        got = self.run_code('print(json.dumps(m.environment_now()))', {})
        self.assertEqual(got['env'], {k: None for k in self.VARS})
        self.assertIsInstance(got['openblas_runtime']['corename'], str)
        self.assertIsInstance(got['openblas_runtime']['num_threads'], int)

    def test_nothing_is_read_before_numpy_is_imported(self):
        got = self.run_code("fake = types.SimpleNamespace(__file__=importlib.util.find_spec('numpy').origin)\n"
                            "before = m.openblas_runtime(fake)\n"
                            "assert 'numpy' not in sys.modules\n"
                            "import numpy\n"
                            "print(json.dumps([before, m.openblas_runtime(numpy)]))\n", self.VARS)
        self.assertEqual(got, [{'corename': None, 'num_threads': None}, {'corename': 'Haswell', 'num_threads': 1}])


class HomePaths(unittest.TestCase):
    """D9 (17:15, 17:27): no home path in the registration, its text or its schema, nor in the list."""

    def setUp(self):
        self.S = load_script()

    def test_the_scanner(self):
        for t in ('/home/u/x', 'at ~/Documents', 'C:\\Users\\u', '"C:\\\\Users\\\\u"', '/Users/u', '/root/x',
                  'd:\\Users\\x'):
            self.assertTrue(self.S.home_paths(t), t)
        for t in ('/data/chargen_data/x', 'design/primitives/serverlib/data/', '~165 mm', 'homework/x', 'C:/data',
                  '/mnt/c/Program Files/x', 'a~b', 'the root/ folder'):
            self.assertEqual(self.S.home_paths(t), [], t)

    def test_the_committed_files(self):
        data = os.path.join(SERVERLIB, 'data')
        reg_path = os.path.join(data, 'h3_reserve_registration.json')
        if not os.path.exists(reg_path):
            self.skipTest(file_reason(os.path.relpath(reg_path, REPO), 'the registration of the held-out view band'))
        with open(reg_path, 'rb') as f:
            raw = f.read()
        self.assertEqual(self.S.home_paths(raw.decode('utf-8')), [])
        reg = json.loads(raw)
        for k in ('text', 'schema_file'):                 # on D:, read where it can be (the laptop)
            path = reg[k]['d_path']
            if not os.path.exists(path):
                continue
            with open(path, 'rb') as f:
                b = f.read()
            self.assertEqual(sha(b), reg[k]['sha256'], k)
            self.assertEqual(self.S.home_paths(b.decode('utf-8')), [], k)
        lst = os.path.join(data, 'h3_reserve_list.json')
        if os.path.exists(lst):
            with open(lst, 'rb') as f:
                self.assertEqual(self.S.home_paths(f.read().decode('ascii')), [])


if __name__ == '__main__':
    unittest.main()
