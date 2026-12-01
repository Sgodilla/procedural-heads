"""P6 library tests of prim/skinlib.py (P6 PREREG §9.2: L-1 .. L-4). chargen scene_server, 15 Nov 2026.

    plain (synthetic library in a temp folder; under 30 s, no lock):
        cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_skinlib_test.py
    L-1 full pass on the real library (D:, read only; about 5.4 GB; over 30 s, so under heavy.lock, batched):
        P6_L1=1 flock -w 10800 <heavy lock> nice -n 19 <python> -I -B scene_server/tests/m1_skinlib_test.py RealLibrary

The synthetic library's "maps" are random bytes under the library's file names (the loader never decodes an image);
they are made at run time in a temporary folder and deleted. The real-library test prints counts only: never a map,
a texel or a per-set value. A real-library run voids only on LibraryMissing; any other error is a FAIL.
"""
import builtins
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from unittest import mock

for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
sys.dont_write_bytecode = True

TESTS = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(TESTS)
ROOT = os.path.dirname(SS)
if SS not in sys.path:
    sys.path.insert(0, SS)
if ROOT not in sys.path:
    sys.path.append(ROOT)

import worker as W  # noqa: E402  (pure at import)
from prim import skinlib as SL  # noqa: E402
from prim import skin as SK  # noqa: E402
from testneeds import needs_dir, needs_file  # noqa: E402

MH_LIB_DEFAULT = '/data/chargen_data/metahuman/lib_2026-11-10/mh_lib'        # backend.MH_LIB's default
REAL_ROOT = os.path.join(os.environ.get('CHARGEN_MH_LIB') or MH_LIB_DEFAULT, 'skins2k')
EXCLUDED = ('.claim', 'record.json', 'tex4k_check.json', 'Face_Cavity.png', '_Animated_CM', '_Animated_WM',
            os.sep + 'labels' + os.sep, os.sep + 'body' + os.sep, 'STOP')


def sha(b):
    return hashlib.sha256(b).hexdigest()


def write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(data)


def write_json(path, obj):
    write(path, json.dumps(obj).encode())


def make_library(d, indices=(0, 1), decoys=True, seed=0):
    """A synthetic skins2k with every index row in skins_index.json and the files of `indices` (all four tones)."""
    rows = {f'i{i:03d}': {'index_maps': True, 'srmf': False, 'from_tone': 's0',
                          'tones': {s: {} for s in SL.FOLDERS}} for i in range(SL.N_INDEX)}
    write_json(os.path.join(d, 'skins_index.json'), {'indices': 153, 'sets_ok': 612, 'sets_wanted': 612, 'bad': [],
                                                     'rows': rows})
    for i in indices:
        ik = os.path.join(d, f'i{i:03d}')
        nb = os.urandom(64) + bytes([seed, i])
        write(os.path.join(ik, 'index', 'Face_Normal.png'), nb)
        write_json(os.path.join(ik, 'index.json'), {'index': i, 'ok': True, 'from_tone': 's0', 'maps': {
            'Normal': {'file': 'Face_Normal.png', 'srgb': 'False', 'sha256': sha(nb)}}})
        sb = os.urandom(64)
        write(os.path.join(ik, 'srmf_local', 'Head_SRMF.png'), sb)
        write_json(os.path.join(ik, 'srmf_local', 'manifest.json'), {'index': i, 'file': 'Head_SRMF.png',
                                                                      'sha256': sha(sb)})
        for k, s in enumerate(SL.FOLDERS):
            bb = os.urandom(64)
            write(os.path.join(ik, s, 'Face_Basecolor.png'), bb)
            write_json(os.path.join(ik, s, 'manifest.json'), {      # the exporter writes srgb as a string
                'id': f'i{i:03d}/{s}', 'ok': True, 'index': i, 'tone': s, 'skin': {'roughness': 0.8 + 0.05 * k},
                'maps': {'Basecolor': {'file': 'Face_Basecolor.png', 'srgb': 'True', 'sha256': sha(bb)}},
                'body': {'variant': 'src_a'}})
            if decoys:
                for n in ('Face_Basecolor_Animated_CM1.png', 'record.json', 'tex4k_check.json'):
                    write(os.path.join(ik, s, n), b'decoy')
        if decoys:
            for n in ('Face_Cavity.png', 'Face_Normal_Animated_WM1.png', 'tex4k_check.json'):
                write(os.path.join(ik, 'index', n), b'decoy')
            write(os.path.join(ik, '.claim'), b'decoy')
    if decoys:
        write(os.path.join(d, 'labels', 'epic_texture_attributes.json'), b'{}')
        write(os.path.join(d, 'body', 'src_a', 'Body_Basecolor.png'), b'decoy')
    return d


def listing(d):
    out = []
    for dp, dn, fn in os.walk(d):
        dn.sort()
        for f in sorted(fn):
            st = os.stat(os.path.join(dp, f))
            out.append((os.path.relpath(os.path.join(dp, f), d), st.st_size, st.st_mtime_ns))
    return out


class Counting:
    """Counts the bytes worker._sha_file really hashes (the memo's misses) and every path open() is given."""

    def __enter__(self):
        self.hashed, self.opened = [], []
        self._sha, self._open = W._sha_file, builtins.open

        def sha_file(p):
            self.hashed.append(p)
            return self._sha(p)

        def opener(p, *a, **kw):
            mode = a[0] if a else kw.get('mode', 'r')
            if any(c in mode for c in 'wax+'):
                raise AssertionError(f'opened for writing: {p}')
            self.opened.append(os.fspath(p) if not isinstance(p, int) else str(p))
            return self._open(p, *a, **kw)
        W._sha_file, builtins.open = sha_file, opener
        return self

    def __exit__(self, *e):
        W._sha_file, builtins.open = self._sha, self._open
        return False


class Synthetic(unittest.TestCase):
    """L-2, L-3 and L-4 on a synthetic library; the fail-closed rules."""

    def setUp(self):
        self.d = tempfile.mkdtemp(prefix='p6lib-')
        self.root = make_library(os.path.join(self.d, 'skins2k'))
        self.lib = SL.Library(self.root, pin=None)

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def fails(self, words, index=0, tone='T1_light', lib=None, cls=SL.SkinLibError):
        with self.assertRaises(cls) as cm:
            (lib or SL.Library(self.root, pin=None)).get(index, tone)
        self.assertIn(words, str(cm.exception))
        return cm.exception

    def test_get(self):
        s = self.lib.get(1, 'T3_tan')
        self.assertEqual((s.index, s.tone, s.folder), (1, 'T3_tan', 's2'))
        self.assertEqual(s.roughness, 0.8 + 0.05 * 2)
        self.assertEqual(sorted(s.maps), ['basecolor', 'normal', 'srmf'])
        self.assertEqual(s.mh_skin_maps(), {
            'basecolor': {'path': os.path.join(self.root, 'i001', 's2', 'Face_Basecolor.png'), 'colorspace': 'sRGB'},
            'normal': {'path': os.path.join(self.root, 'i001', 'index', 'Face_Normal.png'), 'colorspace': 'Non-Color'},
            'srmf': {'path': os.path.join(self.root, 'i001', 'srmf_local', 'Head_SRMF.png'),
                     'colorspace': 'Non-Color'}})
        f = s.spec_fields()
        self.assertEqual(sorted(f), ['roughness_base', 'set'])
        with open(s.maps['normal']['path'], 'rb') as fh:
            self.assertEqual(f['set']['normal'], sha(fh.read()))
        with self.assertRaises(AttributeError):
            s.roughness = 1.0
        m = s.mh_skin_maps()
        m['basecolor']['path'] = 'x'
        self.assertNotEqual(s.maps['basecolor']['path'], 'x')

    def test_once_per_process(self):
        """L-2: a second load hashes 0 bytes; a touched file is hashed again; a corrupted one fails closed."""
        with Counting() as c:
            self.lib.get(0, 'T1_light')
            first = len(c.hashed)
            self.lib.get(0, 'T1_light')
            self.assertEqual(len(c.hashed), first)
            self.assertEqual(first, 4)                      # skins_index.json + the three maps
            self.lib.get(0, 'T2_medium')
            self.assertEqual(len(c.hashed), first + 1)      # only the new basecolor; normal and srmf are shared
            p = os.path.join(self.root, 'i000', 'index', 'Face_Normal.png')
            st = os.stat(p)
            os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
            n = len(c.hashed)
            self.lib.get(0, 'T1_light')
            self.assertEqual(c.hashed[n:], [p])
        with open(p, 'r+b') as fh:                          # one byte changed (never the same byte)
            b0 = fh.read(1)
            fh.seek(0)
            fh.write(bytes([b0[0] ^ 0xFF]))
        e = self.fails('sha256', index=0, tone='T1_light', lib=self.lib)
        self.assertIn('normal', str(e))
        self.assertNotIsInstance(e, SL.LibraryMissing)

    def test_read_only_and_exclusions(self):
        """L-3 and L-4 (synthetic): the listing is unchanged; no write; no excluded file is opened."""
        before = listing(self.root)
        with Counting() as c:
            for i in (0, 1):
                for t in SK.tones_active():
                    self.lib.get(i, t)
        self.assertEqual(listing(self.root), before)
        bad = [p for p in c.opened if any(x in p for x in EXCLUDED)]
        self.assertEqual(bad, [])
        self.assertTrue(any(p.endswith('skins_index.json') for p in c.opened))

    def test_fail_closed(self):
        R = self.root
        pristine = os.path.join(self.d, 'pristine')
        shutil.copytree(R, pristine)

        def edit(rel, fn):
            p = os.path.join(R, rel)
            with open(p) as f:
                m = json.load(f)
            fn(m)
            write_json(p, m)

        def restore():                                      # the same bytes (and mtimes) as before the edit
            shutil.rmtree(R)
            shutil.copytree(pristine, R)
        cases = [
            ('i000/s0/manifest.json', lambda m: m.update(ok=False), 'not ok'),
            ('i000/s0/manifest.json', lambda m: m.update(index=1), 'not ok'),
            ('i000/s0/manifest.json', lambda m: m.update(tone='s1'), 'not ok'),
            ('i000/s0/manifest.json', lambda m: m['maps']['Basecolor'].update(file='x.png'), 'names file'),
            ('i000/s0/manifest.json', lambda m: m['maps']['Basecolor'].update(srgb=False), 'srgb'),
            ('i000/s0/manifest.json', lambda m: m['maps']['Basecolor'].update(sha256='0' * 64), 'sha256'),
            ('i000/s0/manifest.json', lambda m: m['maps']['Basecolor'].pop('sha256'), 'no sha256'),
            ('i000/s0/manifest.json', lambda m: m['maps'].pop('Basecolor'), 'has no maps.Basecolor'),
            ('i000/s0/manifest.json', lambda m: m['skin'].update(roughness=0.0), 'roughness'),
            ('i000/s0/manifest.json', lambda m: m['skin'].update(roughness=True), 'roughness'),
            ('i000/s0/manifest.json', lambda m: m.pop('skin'), 'roughness'),
            ('i000/index.json', lambda m: m.update(ok=False), 'index.json is not ok'),
            ('i000/index.json', lambda m: m.update(index=7), 'index.json is not ok'),
            ('i000/index.json', lambda m: m['maps']['Normal'].update(srgb=True), 'srgb'),
            ('i000/index.json', lambda m: m['maps']['Normal'].update(srgb='True'), 'srgb'),
            ('i000/index.json', lambda m: m['maps']['Normal'].update(srgb='false'), 'srgb'),
            ('i000/s0/manifest.json', lambda m: m['maps']['Basecolor'].update(srgb='False'), 'srgb'),
            ('i000/s0/manifest.json', lambda m: m['maps']['Basecolor'].update(srgb=1), 'srgb'),
            ('i000/srmf_local/manifest.json', lambda m: m.update(index=3), 'another index'),
            ('i000/srmf_local/manifest.json', lambda m: m.update(file='Head_SRMF_epic.png'), 'names file'),
        ]
        for rel, fn, words in cases:
            edit(rel, fn)
            self.fails(words)
            restore()
        with open(os.path.join(R, 'i000', 's0', 'manifest.json'), 'w') as f:
            f.write('{not json')
        self.fails('not valid JSON')
        restore()
        os.remove(os.path.join(R, 'i000', 'srmf_local', 'Head_SRMF.png'))
        e = self.fails('is missing')
        self.assertNotIsInstance(e, SL.LibraryMissing)
        restore()
        os.remove(os.path.join(R, 'i000', 'index.json'))
        self.fails('index.json is missing')
        restore()
        self.fails('is missing', index=5)                    # a row in the index, no files
        for bad in (-1, 153, True, 1.0, '1'):
            self.fails('is not one of', index=bad)
        for t in ('T5_dark', 's0', None):
            self.fails('tone', tone=t)

    def test_index_checks_and_pin(self):
        p = os.path.join(self.root, 'skins_index.json')
        with open(p, 'rb') as f:
            good = f.read()
        self.assertEqual(SL.Library(self.root, pin=sha(good)).get(0, 'T1_light').index, 0)
        self.fails('not the pinned', lib=SL.Library(self.root, pin='0' * 64))
        for change, words in ((dict(indices=152), 'indices'), (dict(sets_ok=611), 'sets_ok'),
                              (dict(bad=[['i003', 's1']]), 'bad sets')):
            m = json.loads(good)
            m.update(change)
            write_json(p, m)
            self.fails(words)
        m = json.loads(good)
        m['rows'].pop('i152')
        write_json(p, m)
        self.fails('rows')
        m = json.loads(good)
        m['rows']['i010']['tones'].pop('s3')
        write_json(p, m)
        self.fails('tone sets missing')
        write(p, good)

    def test_library_missing_is_the_void_cause(self):
        lib = SL.Library(os.path.join(self.d, 'nowhere'), pin=None)
        with self.assertRaises(SL.LibraryMissing):
            lib.get(0, 'T1_light')
        lib = SL.Library(self.root, pin=None)
        lib.get(0, 'T1_light')                                # opened while the root was there
        moved = self.root + '.gone'
        os.rename(self.root, moved)                           # the drive goes away mid-run
        try:
            with self.assertRaises(SL.LibraryMissing):
                lib.get(1, 'T1_light')
        finally:
            os.rename(moved, self.root)


class RednessNeedsLabels(unittest.TestCase):
    def test_refused_without_the_labelling_script(self):
        """Without skin_labels.py the redness table is refused with a SkinLibError that names the script (never the
        LibraryMissing void cause, and before any side table is read)."""
        d = tempfile.mkdtemp(prefix='p6nolabels-')
        self.addCleanup(shutil.rmtree, d, True)
        with self.assertRaises(SL.SkinLibError) as cm:
            SL.redness_table(labels_py=os.path.join(d, 'skin_labels.py'))
        self.assertNotIsInstance(cm.exception, SL.LibraryMissing)
        self.assertIn('needs mh_trial/scale/skin_labels.py', str(cm.exception))
        self.assertIn('does not ship', str(cm.exception))

@needs_file(os.path.relpath(SL.LABELS_PY, ROOT), 'the skin-library labelling script (its REGIONS boxes give the cheek, '
            'chin and forehead redness regions)')
class RednessTable(unittest.TestCase):
    """The one reader of the five redness regions (ruling 3 of 17:5x; (b)). Synthetic side tables in a temp
    folder; the real one only by counts (its numbers are MetaHuman-derived and never shown)."""

    def setUp(self):
        self.d = tempfile.mkdtemp(prefix='p6red-')

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def side(self, regions, version=SL.SIDE_VERSION):
        p = os.path.join(self.d, f'side{len(os.listdir(self.d))}.json')
        write_json(p, {'version': version, 'regions': regions})
        with open(p, 'rb') as f:
            return p, sha(f.read())

    def test_region_name_map(self):
        """Review 1806 item 10: api.json's region names map explicitly onto skin_labels' (cheeks -> cheek) or the side
        table's; together they are REDNESS_REGIONS, once each."""
        self.assertEqual(SL.LABEL_REGION_OF, {'cheeks': 'cheek', 'chin': 'chin', 'forehead': 'forehead'})
        self.assertEqual(SL.SIDE_REGIONS, ('nose', 'ears'))
        self.assertEqual(sorted(list(SL.LABEL_REGION_OF) + list(SL.SIDE_REGIONS)), sorted(SK.REDNESS_REGIONS))
        R = SK.label_regions(SL.LABELS_PY)
        self.assertTrue(all(v in R for v in SL.LABEL_REGION_OF.values()))
        self.assertNotIn('cheeks', R)                                       # the names do differ: the map is needed

    def test_labels_only(self):
        t, h = SL.redness_table(side_sha256=None)
        self.assertEqual(sorted(t), ['cheeks', 'chin', 'forehead'])
        R = SK.label_regions(SL.LABELS_PY)
        self.assertEqual(t['cheeks'], [SK.uv_box(b) for b in R['cheek']])
        self.assertEqual(t['forehead'], [SK.uv_box(b) for b in R['forehead']])
        self.assertRegex(h, r'^[0-9a-f]{64}$')

    def test_side_table(self):
        good = {'nose': [[0.45, 0.55, 0.40, 0.50]], 'ears': [[0.10, 0.18, 0.30, 0.50], [0.82, 0.90, 0.30, 0.50]]}
        p, h = self.side(good)
        t, th = SL.redness_table(side_table=p, side_sha256=h)
        self.assertEqual(list(t), list(SK.REDNESS_REGIONS))                 # the chain's fixed order
        self.assertEqual(t['nose'], [(0.45, 0.55, 0.5, 0.6)])
        self.assertNotEqual(th, SL.redness_table(side_sha256=None)[1])
        with self.assertRaises(SL.SkinLibError):
            SL.redness_table(side_table=p, side_sha256='0' * 64)
        for bad in (dict(good, nose=[[0.55, 0.45, 0.4, 0.5]]), dict(good, nose=[[0.45, 1.2, 0.4, 0.5]]),
                    dict(good, nose=[]), {'nose': good['nose']}, dict(good, ears=[[0.1, 0.2, 0.3]]),
                    dict(good, nose=[[0.45, 0.55, 0.4, float('nan')]])):
            try:
                p2, h2 = self.side(bad)
            except ValueError:                                              # NaN cannot be written as JSON
                continue
            with self.assertRaises(SL.SkinLibError, msg=str(bad)[:80]):
                SL.redness_table(side_table=p2, side_sha256=h2)
        p3, h3 = self.side(good, version='redness_regions_v0')
        with self.assertRaises(SL.SkinLibError):
            SL.redness_table(side_table=p3, side_sha256=h3)

    def test_io_faults_are_library_errors(self):
        """Review S2: an I/O fault on the side table is never a raw OSError: an unreachable folder is LibraryMissing
        (Q43's void cause), an unreadable file LibraryUnreadable (an infra fault), bad JSON a SkinLibError."""
        with self.assertRaises(SL.LibraryMissing):
            SL.redness_table(side_table=os.path.join(self.d, 'gone', 'side.json'), side_sha256='0' * 64)
        with self.assertRaises(SL.LibraryUnreadable) as cm:
            SL.redness_table(side_table=os.path.join(self.d, 'missing.json'), side_sha256='0' * 64)
        self.assertNotIsInstance(cm.exception, SL.LibraryMissing)
        self.assertIn('cannot be read (FileNotFoundError)', str(cm.exception))
        os.makedirs(os.path.join(self.d, 'adir.json'))
        with self.assertRaises(SL.LibraryUnreadable):                       # a folder where the file should be
            SL.redness_table(side_table=os.path.join(self.d, 'adir.json'), side_sha256='0' * 64)

        p, h = self.side({'nose': [[0.45, 0.55, 0.40, 0.50]], 'ears': [[0.10, 0.18, 0.30, 0.50]]})
        real_open = open

        def denied(path, *a, **k):                                         # the side table only
            if os.path.abspath(str(path)) == os.path.abspath(p):
                raise PermissionError(13, 'denied')
            return real_open(path, *a, **k)
        with mock.patch('builtins.open', denied), self.assertRaises(SL.LibraryUnreadable):
            SL.redness_table(side_table=p, side_sha256=h)
        for body in (b'{not json', b'\xff\xfe', b'[1, 2]'):
            bad = os.path.join(self.d, f'bad{len(os.listdir(self.d))}.json')
            with open(bad, 'wb') as f:
                f.write(body)
            with self.assertRaises(SL.SkinLibError) as cm:
                SL.redness_table(side_table=bad, side_sha256=sha(body))
            self.assertNotIsInstance(cm.exception, (SL.LibraryMissing, SL.LibraryUnreadable))

    def test_the_side_table_is_read_once(self):
        """P6b NIT 3: one open of the side table, and the bytes checked against the pin are the bytes parsed."""
        good = {'nose': [[0.45, 0.55, 0.40, 0.50]], 'ears': [[0.10, 0.18, 0.30, 0.50]]}
        p, h = self.side(good)
        real_open, opened = open, []

        def counting(path, *a, **k):
            if os.path.abspath(str(path)) == os.path.abspath(p):
                opened.append(a[0] if a else k.get('mode', 'r'))
            return real_open(path, *a, **k)
        with mock.patch('builtins.open', counting):
            t, _ = SL.redness_table(side_table=p, side_sha256=h)
        self.assertEqual(opened, ['rb'])
        self.assertEqual(t['nose'], [(0.45, 0.55, 0.5, 0.6)])

    @needs_file(SL.SIDE_TABLE, 'the nose and ear redness side table (built from MetaHuman renders)',
                'set $CHARGEN_REDNESS_TABLE to the file')
    def test_real_table_counts(self):
        """Counts and booleans only: five regions, one nose box, two ear boxes, every box inside the UV square."""
        t, h = SL.redness_table()
        self.assertEqual(list(t), list(SK.REDNESS_REGIONS))
        self.assertEqual((len(t['nose']), len(t['ears'])), (1, 2))
        self.assertTrue(all(0.0 <= b[0] < b[1] <= 1.0 and 0.0 <= b[2] < b[3] <= 1.0 for v in t.values() for b in v))


@unittest.skipUnless(os.environ.get('P6_L1') == '1', 'the full pass over the real skin library is long: set P6_L1=1 to run it')
@needs_dir('CHARGEN_MH_LIB', MH_LIB_DEFAULT, 'the MetaHuman library', ('skins2k',))
class RealLibrary(unittest.TestCase):
    """L-1 (all 612 sets verified), L-3 (the library's listing is unchanged) and L-4 (no excluded file opened) on the
    real library. Counts only."""

    def test_full_pass(self):
        t0 = time.time()
        before = listing(REAL_ROOT)
        lib = SL.Library(REAL_ROOT)
        ok, rough = 0, []
        with Counting() as c:
            info = lib.open()
            for i in range(SL.N_INDEX):
                for t in SK.tones_active():
                    s = lib.get(i, t)
                    rough.append(s.roughness)
                    ok += 1
        after = listing(REAL_ROOT)
        bad = [p for p in c.opened if any(x in p for x in EXCLUDED)]
        nbytes = sum(os.path.getsize(p) for p in set(c.hashed))
        print(json.dumps({'sets_ok': ok, 'sets': info['sets'], 'index_sha256_pinned': info['index_sha256'] ==
                          SL.PINNED_INDEX_SHA256, 'files_hashed': len(set(c.hashed)), 'bytes_hashed': nbytes,
                          'excluded_opens': len(bad), 'listing_entries': len(before), 'listing_same': before == after,
                          'roughness_n': len(rough), 'seconds': round(time.time() - t0, 1)}), flush=True)
        self.assertEqual(ok, 612)
        self.assertEqual(info['index_sha256'], SL.PINNED_INDEX_SHA256)
        self.assertEqual(len(set(c.hashed)), 1 + 153 * 4 + 153 * 2)
        self.assertEqual(bad, [])
        self.assertEqual(before, after)


if __name__ == '__main__':
    unittest.main()
