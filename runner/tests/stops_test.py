"""Tests for runner/stops.py (L1a, must 6): the write-once stop record per run ID. Every path is under
TMPDIR (never the repository, never ~/.local/state, never D:); the D: mirror is a temp folder whose 'mount' is a temp
folder that a test removes to stand for D: going away. The module runs with a temp HOME and the module's defaults
patched to temp paths, and checks at its end that the real stop folders did not change (l1a_isolation; review
SHOULD 7).

  TMPDIR=<scratch dir> PYTHONDONTWRITEBYTECODE=1 python -I -B runner/tests/stops_test.py [-v]
"""
import contextlib
import importlib.util
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
spec = importlib.util.spec_from_file_location('l1a_stops_under_test', os.path.join(ROOT, 'runner', 'stops.py'))
ST = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ST)
ORIG = (ST.DEFAULT_HOME, ST.DEFAULT_MIRROR, ST.D_ROOT)               # before the module's patches
spec = importlib.util.spec_from_file_location('l1a_isolation_for_stops', os.path.join(HERE, 'l1a_isolation.py'))
ISO_MOD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ISO_MOD)
BASE = tempfile.mkdtemp(prefix='l1a_stops_')
ISO = ISO_MOD.Isolation(BASE)
RUN = 'r3a-l1a-stops-1'
REC = {'run_id': RUN, 'kind': 'keep_window', 'k_star': 7, 'table_sha256': 'a' * 64, 'report_sha256': 'b' * 64,
       'laptop_utc': '2026-11-17T03:00:00+00:00'}


def setUpModule():
    ISO.start(ST)


def tearDownModule():
    try:
        ISO.stop()
    finally:
        shutil.rmtree(BASE, ignore_errors=True)


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='t_', dir=BASE)
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.home = os.path.join(self.tmp, 'home', 'stops')
        self.d = os.path.join(self.tmp, 'D')
        self.mirror = os.path.join(self.d, 'stops')
        os.makedirs(self.d)
        self.store = ST.StopStore(self.home, self.mirror, self.d)

    def files(self, d):
        return sorted(os.listdir(d)) if os.path.isdir(d) else []

    def raw(self, p):
        with open(p, 'rb') as f:
            return f.read()


class TestCanonical(unittest.TestCase):
    def test_bytes(self):
        b = ST.canonical(RUN, REC)
        self.assertTrue(b.endswith(b'\n'))
        self.assertEqual(json.loads(b), REC)
        self.assertEqual(b, ST.canonical(RUN, dict(reversed(list(REC.items())))))     # key order does not matter
        self.assertNotIn(b' ', b)

    def test_refusals(self):
        for run, rec, why in ((RUN, dict(REC, run_id='other'), 'names run'), (RUN, dict(REC, kind='odd'), 'kind'),
                              ('../x', dict(REC, run_id='../x'), 'run ID'), ('', dict(REC, run_id=''), 'run ID'),
                              (RUN, dict(REC, k=float('nan')), 'finite'), (RUN, dict(REC, k=object()), 'finite'),
                              (RUN, [REC], 'a dict'), (RUN, dict(REC, x='y' * (1 << 20)), 'over')):
            with self.subTest(why):
                with self.assertRaises(ValueError) as cm:
                    ST.canonical(run, rec)
                self.assertIn(why, str(cm.exception))

    def test_every_stop_kind(self):
        self.assertEqual(ST.STOP_KINDS, ('planned', 'crash', 'licence', 'keep_window'))
        for k in ST.STOP_KINDS:
            ST.canonical(RUN, {'run_id': RUN, 'kind': k})


class TestWriteOnce(Case):
    def test_written_then_repeat_then_conflict(self):
        r = self.store.write(RUN, REC)
        self.assertEqual((r['status'], r['mirror']), ('written', 'written'))
        p = self.store.path(RUN)
        self.assertEqual(self.raw(p), ST.canonical(RUN, REC))
        self.assertEqual(stat.S_IMODE(os.stat(p).st_mode), 0o444)
        r = self.store.write(RUN, dict(REC))                              # the same record again: accepted
        self.assertEqual((r['status'], r['mirror']), ('repeat', 'repeat'))
        with self.assertRaises(ST.StopConflict):
            self.store.write(RUN, dict(REC, k_star=8))
        self.assertEqual(self.raw(p), ST.canonical(RUN, REC))            # nothing replaced
        self.assertEqual(self.raw(self.store.mirror_path(RUN)), ST.canonical(RUN, REC))
        self.assertEqual(self.files(self.home), [f'{RUN}.json'])

    def test_hook_is_write_once(self):
        hook = self.store.hook
        self.assertEqual(hook(RUN, REC)['status'], 'written')
        self.assertEqual(hook(RUN, REC)['status'], 'repeat')
        with self.assertRaises(ST.StopConflict):
            hook(RUN, dict(REC, laptop_utc='2026-11-17T03:00:01+00:00'))

    def test_refuse_if_stopped(self):
        self.store.refuse_if_stopped(RUN)
        self.store.write(RUN, REC)
        with self.assertRaises(ST.StopRecorded):
            self.store.refuse_if_stopped(RUN)
        self.assertEqual(self.store.read(RUN), REC)

    def test_a_corrupt_record_is_named_and_still_refuses(self):
        """Patch 4 (the v2 review's probe P4): an empty or garbled record raises StopCorrupt naming its file (not a
        bare JSONDecodeError); the run stays stopped."""
        s = ST.StopStore(self.home, False)
        for i, raw in enumerate((b'', b'not json', b'[1, 2]')):
            run = f'r3a-l1a-corrupt-{i}'
            os.makedirs(self.home, exist_ok=True)
            fd = os.open(s.path(run), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
            os.write(fd, raw)
            os.close(fd)
            with self.subTest(raw=raw):
                with self.assertRaises(ST.StopCorrupt) as cm:
                    s.read(run)
                self.assertIn(s.path(run), str(cm.exception))
                self.assertIsInstance(cm.exception, ValueError)
                with self.assertRaises(ST.StopRecorded):
                    s.refuse_if_stopped(run)

    def test_d_down_then_back(self):
        os.rename(self.d, self.d + '_away')
        r = self.store.write(RUN, REC)
        self.assertEqual((r['status'], r['mirror']), ('written', 'D: absent (mirror later)'))
        os.rename(self.d + '_away', self.d)
        self.assertEqual(self.files(self.mirror), [])
        self.assertEqual(self.store.mirror_missing(RUN), 'written')
        self.assertEqual(self.raw(self.store.mirror_path(RUN)), self.raw(self.store.path(RUN)))
        self.assertEqual(self.store.mirror_missing('r3a-other'), 'no local record')

    def test_a_mirror_record_alone_refuses_and_conflicts(self):
        os.makedirs(self.mirror)
        with open(self.store.mirror_path(RUN), 'wb') as f:
            f.write(ST.canonical(RUN, dict(REC, k_star=3)))
        with self.assertRaises(ST.StopRecorded):                          # the mirror alone stops the run
            self.store.refuse_if_stopped(RUN)
        with self.assertRaises(ST.StopConflict):
            self.store.write(RUN, REC)
        self.assertFalse(os.path.exists(self.store.path(RUN)))            # nothing written
        r = self.store.write(RUN, dict(REC, k_star=3))                     # the same bytes: written locally
        self.assertEqual((r['status'], r['mirror']), ('written', 'repeat'))

    def test_a_link_or_folder_at_the_path_is_never_replaced(self):
        os.makedirs(self.home)
        target = os.path.join(self.tmp, 'elsewhere.json')
        with open(target, 'wb') as f:
            f.write(ST.canonical(RUN, REC))
        os.symlink(target, self.store.path(RUN))
        with self.assertRaises(ST.StopConflict):
            self.store.write(RUN, REC)
        os.remove(self.store.path(RUN))
        os.makedirs(self.store.path(RUN))
        with self.assertRaises(ST.StopConflict):
            self.store.write(RUN, REC)

    def test_no_mirror(self):
        s = ST.StopStore(self.home, False)
        self.assertEqual(s.write(RUN, REC)['mirror'], 'off')
        self.assertIsNone(s.mirror_path(RUN))

    def test_places(self):
        with self.assertRaises(ValueError):
            ST.StopStore(os.path.join(ROOT, 'stops'), False)
        with self.assertRaises(ValueError):
            ST.StopStore(self.home, os.path.join(ROOT, 'stops'))
        with self.assertRaises(ValueError):
            ST.StopStore(os.path.join(self.mirror, 'x'), self.mirror)
        self.assertTrue(ORIG[0].endswith('/.local/state/chargen/stops'))
        self.assertEqual(ORIG[1:], ('/data/chargen_data/stops', '/data/chargen_data'))
        self.assertTrue(ST.DEFAULT_HOME.startswith(BASE))                  # patched for the tests (SHOULD 7)

    def test_a_bad_run_id_is_refused_before_any_write(self):
        for bad in ('../x', 'a/b', '', '-x', 'x' * 129):
            with self.subTest(bad), self.assertRaises(ValueError):
                self.store.write(bad, dict(REC, run_id=bad))
        self.assertEqual(self.files(self.home), [])


class TestCrashAtomic(Case):
    """Review SHOULD 6: the record goes to a temp file (0444, fsynced) that is hard-linked to its name; a crash leaves
    no record or the whole one, and the mirror reaches D: on the next read."""

    def test_the_name_never_shows_a_partial_file(self):
        store = ST.StopStore(self.home, False)
        p = store.path(RUN)
        seen = []
        real = os.write

        def write(fd, b):
            seen.append(os.path.lexists(p))
            return real(fd, b)
        with mock.patch.object(ST.os, 'write', write):
            self.assertEqual(store.write(RUN, REC)['status'], 'written')
        self.assertTrue(seen)
        self.assertFalse(any(seen), 'the record\'s name existed while its bytes were written')
        self.assertEqual(self.files(self.home), [f'{RUN}.json'])           # no temp file is left
        self.assertEqual(stat.S_IMODE(os.stat(p).st_mode), 0o444)

    def test_a_crash_before_the_link_leaves_no_record(self):
        code = ('import importlib.util, os, sys\n'
                'spec = importlib.util.spec_from_file_location("st", sys.argv[1])\n'
                'ST = importlib.util.module_from_spec(spec); spec.loader.exec_module(ST)\n'
                'os.link = lambda a, b: os._exit(9)\n'
                'ST.StopStore(sys.argv[2], False).write(sys.argv[3], {"run_id": sys.argv[3], "kind": "crash"})\n')
        p = subprocess.run([sys.executable, '-I', '-B', '-c', code, os.path.join(ROOT, 'runner', 'stops.py'), self.home,
                            RUN], capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 9, p.stderr)
        left = self.files(self.home)
        self.assertEqual(len(left), 1)
        self.assertTrue(left[0].startswith(f'.{RUN}.json.') and left[0].endswith('.tmp'), left)
        self.assertFalse(self.store.exists(RUN))                            # no record: the run is not stopped
        self.assertIsNone(self.store.read(RUN))
        self.store.refuse_if_stopped(RUN)
        self.assertEqual(self.store.write(RUN, REC)['status'], 'written')   # the whole record, later
        self.assertEqual(self.store.write(RUN, REC)['status'], 'repeat')
        self.assertEqual(self.store.read(RUN), REC)

    def test_two_writers_of_the_same_record_never_conflict(self):
        p = self.store.path(RUN)
        real = os.link
        other, busy = [], []

        def link(a, b):
            if not busy:                                                    # another writer links first
                busy.append(1)
                other.append(ST.write_once(p, ST.canonical(RUN, REC)))
            return real(a, b)
        with mock.patch.object(ST.os, 'link', link):
            r = self.store.write(RUN, REC)
        self.assertEqual((other, r['status']), (['written'], 'repeat'))
        self.assertEqual(self.files(self.home), [f'{RUN}.json'])
        with mock.patch.object(ST.os, 'link', lambda a, b: (_ for _ in ()).throw(FileExistsError(b))):
            with self.assertRaises(ST.StopConflict):                        # another record won the race
                ST.write_once(p, ST.canonical(RUN, dict(REC, k_star=1)))
        self.assertEqual(self.raw(p), ST.canonical(RUN, REC))

    def test_read_and_refuse_write_a_missing_mirror(self):
        for i, call in enumerate((lambda s, r: s.read(r), lambda s, r: s.refuse_if_stopped(r))):
            with self.subTest(i=i):
                run = f'r3a-l1a-mirror-{i}'
                os.rename(self.d, self.d + '_away')
                self.assertEqual(self.store.write(run, dict(REC, run_id=run))['mirror'], 'D: absent (mirror later)')
                os.rename(self.d + '_away', self.d)
                self.assertFalse(os.path.lexists(self.store.mirror_path(run)))
                try:
                    call(self.store, run)
                except ST.StopRecorded:
                    pass
                self.assertTrue(os.path.isfile(self.store.mirror_path(run)), f'call {i} wrote no missing mirror')
                self.assertEqual(self.raw(self.store.mirror_path(run)), self.raw(self.store.path(run)))
        run = 'r3a-l1a-mirror-x'                                             # a mirror conflict: reported, not raised
        os.rename(self.d, self.d + '_away')
        self.store.write(run, dict(REC, run_id=run))
        os.rename(self.d + '_away', self.d)
        with mock.patch.object(ST, 'write_once', side_effect=ST.StopConflict('another record')), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(self.store.read(run), dict(REC, run_id=run))
        self.assertIn('the D: mirror was not written', err.getvalue())


if __name__ == '__main__':
    unittest.main()
