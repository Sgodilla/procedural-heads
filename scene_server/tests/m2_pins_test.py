"""P12: WP3's frozen measure files at 5b13647 are read-only and pinned by sha256; the service refuses
to start on any problem (fail closed). Plain Python.

    python -I -B scene_server/tests/m2_pins_test.py
"""
import copy
import hashlib
import os
import shutil
import subprocess
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m2_common as C  # noqa: E402
if C.ROOT not in sys.path:
    sys.path.append(C.ROOT)                # testneeds, when the file is run directly
from testneeds import needs_file, needs_git_object  # noqa: E402

pins, SV, M = C.pins, C.SV, C.M

# Two of the ten frozen files are the shape calibration table and its pin file, which are not shipped. A test that
# needs the whole frozen set (a copy of it, or a service start) needs them.
CALIBRATION = ('scene_server/measure/data/shape_calibration_v1.json',
               'scene_server/measure/data/shape_calibration_v1.json.sha256')
needs_frozen = needs_file(CALIBRATION, 'the shape calibration table (fitted on MetaHuman renders)')
# Frozen files this copy changed on purpose and pinned again (not the bytes of the frozen commit).
REWRITTEN = ('scene_server/measure/iris.py', 'scene_server/measure/shape.py')


def _rel(p):
    return os.path.relpath(p, C.ROOT) if p.startswith(C.ROOT + os.sep) else p


# The data files a service start checks (service.repoint_assets: <assets>/models/mediapipe and <assets>/calib).
MODEL_FILES = tuple(_rel(os.path.join(C.MAIN_ASSETS, sub, pins.FROZEN_MODELS[name][0]))
                    for name, sub in (('face_landmarker', 'models/mediapipe'), ('segmenter', 'models/mediapipe'),
                                      ('look_v1', 'calib')))
needs_models = needs_file(MODEL_FILES, 'the measure service model files')


def git(*args):
    env = dict(os.environ, GIT_OPTIONAL_LOCKS='0')
    return subprocess.run(['git', '-C', C.ROOT] + list(args), capture_output=True, env=env, timeout=60)


class Pins(unittest.TestCase):
    def test_shipped_files_intact(self):
        """Every frozen file this repository ships is at its pin (the calibration table is checked below)."""
        shipped = sorted(set(pins.FROZEN_FILES) - set(CALIBRATION))
        self.assertEqual(len(shipped), 8)
        self.assertEqual([p for p in pins.problems() if p.split(':', 1)[0] not in CALIBRATION], [])
        for rel in shipped:
            self.assertTrue(os.path.isfile(os.path.join(C.ROOT, rel)), rel)

    @needs_frozen
    def test_tree_intact(self):
        self.assertEqual(pins.problems(), [])

    @needs_git_object(f'{pins.FROZEN_COMMIT}:scene_server/measure/shape.py',
                      'the private commit that froze the measure files')
    def test_pins_are_the_frozen_commit(self):
        """The pinned set is the whole scene_server/measure/ tree of commit 5b13647 (no frozen file left unpinned),
        and each pin is the sha256 of the file's blob there, except the two files this copy rewrote (a docstring in
        iris.py, two data paths in shape.py): their pins are this copy's bytes (test_shipped_files_intact), so their
        blobs at the commit must differ."""
        r = git('ls-tree', '-r', '--name-only', pins.FROZEN_COMMIT, '--', 'scene_server/measure')
        self.assertEqual(r.returncode, 0, r.stderr)
        listed = sorted(r.stdout.decode().split())
        self.assertEqual(listed, sorted(pins.FROZEN_FILES))
        self.assertEqual(len(listed), 10)
        for rel, want in pins.FROZEN_FILES.items():
            b = git('show', f'{pins.FROZEN_COMMIT}:{rel}')
            self.assertEqual(b.returncode, 0, rel)
            if rel in REWRITTEN:
                self.assertNotEqual(hashlib.sha256(b.stdout).hexdigest(), want, rel)
            else:
                self.assertEqual(hashlib.sha256(b.stdout).hexdigest(), want, rel)

    def copy_tree(self, tag):
        root = C.inside(os.path.join(C.TMP(), f'tree_{tag}'))
        for rel in pins.FROZEN_FILES:
            dst = C.inside(os.path.join(root, rel))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(os.path.join(C.ROOT, rel), dst)
        return root

    @needs_frozen
    def test_copy_intact(self):
        self.assertEqual(pins.problems(self.copy_tree('ok')), [])

    @needs_frozen
    def test_each_file_one_byte(self):
        root = self.copy_tree('flip')
        for rel in sorted(pins.FROZEN_FILES):
            p = C.inside(os.path.join(root, rel))
            data = open(p, 'rb').read()
            with open(p, 'wb') as f:
                f.write(data[:-1] + bytes([data[-1] ^ 1]))
            try:
                got = pins.problems(root)
                self.assertEqual(len(got), 1, rel)
                self.assertTrue(got[0].startswith(rel + ': sha256'), got)
            finally:
                with open(p, 'wb') as f:
                    f.write(data)
            self.assertEqual(pins.problems(root), [], rel)

    @needs_frozen
    def test_missing_or_link(self):
        root = self.copy_tree('miss')
        for rel in sorted(pins.FROZEN_FILES):
            p = C.inside(os.path.join(root, rel))
            data = open(p, 'rb').read()
            os.unlink(p)
            try:
                self.assertEqual(pins.problems(root), [f'{rel}: missing (or not a regular file)'])
                os.symlink(os.path.join(C.ROOT, rel), p)         # a link to the right content is refused too
                self.assertEqual(pins.problems(root), [f'{rel}: missing (or not a regular file)'])
                os.unlink(p)
            finally:
                with open(p, 'wb') as f:
                    f.write(data)
        self.assertEqual(pins.problems(root), [])

    def test_model_constants(self):
        self.assertEqual(pins.model_problems(M.FROZEN), [])
        for name in ('face_landmarker', 'segmenter', 'look_v1'):
            fz = dict(M.FROZEN)
            fz[name] = (fz[name][0], 'f' * 64)
            self.assertTrue(pins.model_problems(fz), name)
            fz = dict(M.FROZEN)
            fz[name] = (os.path.join(os.path.dirname(fz[name][0]), 'other.bin'), fz[name][1])
            self.assertTrue(pins.model_problems(fz), name)
            fz = dict(M.FROZEN)
            del fz[name]
            self.assertTrue(pins.model_problems(fz), name)
        fz = dict(M.FROZEN, shape_calibration=(M.FROZEN['shape_calibration'][0], 'a' * 64))
        self.assertTrue(pins.model_problems(fz))
        fz = dict(M.FROZEN, extra=('x', None))
        self.assertTrue(pins.model_problems(fz))

    def test_asset_files(self):
        root = C.inside(os.path.join(C.TMP(), 'assets_bad'))
        fz = dict(M.FROZEN)
        for name, (base, sha) in pins.FROZEN_MODELS.items():
            fz[name] = (os.path.join(root, base), sha)
        self.assertEqual(len([p for p in pins.asset_problems(fz) if 'missing data file' in p]), 3)
        os.makedirs(root, exist_ok=True)
        for name, (base, sha) in pins.FROZEN_MODELS.items():
            with open(C.inside(os.path.join(root, base)), 'wb') as f:
                f.write(b'not the model')
        self.assertEqual(len([p for p in pins.asset_problems(fz) if 'sha256' in p]), 3)
        if os.path.isdir(C.MAIN_ASSETS):
            good = dict(M.FROZEN)
            for name, sub in (('face_landmarker', 'models/mediapipe'), ('segmenter', 'models/mediapipe'),
                              ('look_v1', 'calib')):
                good[name] = (os.path.join(C.MAIN_ASSETS, sub, pins.FROZEN_MODELS[name][0]),
                              pins.FROZEN_MODELS[name][1])
            self.assertEqual(pins.asset_problems(good), [])


class Prepare(unittest.TestCase):
    """service.prepare refuses to start (fail closed) on every pin problem."""

    def setUp(self):
        self.frozen = dict(M.FROZEN)
        self.files = dict(pins.FROZEN_FILES)

    def tearDown(self):
        M.FROZEN.clear()
        M.FROZEN.update(self.frozen)
        pins.FROZEN_FILES.clear()
        pins.FROZEN_FILES.update(self.files)

    def test_frozen_file_sha_mismatch(self):
        rel = 'scene_server/measure/mp.py'
        pins.FROZEN_FILES[rel] = '0' * 64
        with self.assertRaises(SV.StartRefused) as cm:
            SV.prepare(assets=C.MAIN_ASSETS)
        self.assertIn('mp.py', str(cm.exception))

    @needs_frozen                          # the pin check comes first: it must pass to reach the assets
    def test_assets_missing(self):
        with self.assertRaises(SV.StartRefused) as cm:
            SV.prepare(assets=C.inside(os.path.join(C.TMP(), 'no_assets')))
        self.assertIn('frozen data files', str(cm.exception))

    def test_repoint_keeps_shas(self):
        SV.repoint_assets(C.inside(os.path.join(C.TMP(), 'somewhere')))
        for name, (base, sha) in pins.FROZEN_MODELS.items():
            self.assertEqual(M.FROZEN[name][1], sha)
            self.assertTrue(M.FROZEN[name][0].startswith(C.TMP()))
        self.assertEqual(M.FROZEN['shape_calibration'], self.frozen['shape_calibration'])

    @needs_frozen
    @needs_models
    def test_prepare_ok_and_bad_module(self):
        d = SV.prepare(assets=C.MAIN_ASSETS)
        self.assertIsInstance(d, SV.Dispatcher)
        for bad in ('os', 'measure.Bad', '../x', 'measure.nonexistent_mod'):
            with self.assertRaises(SV.StartRefused, msg=bad):
                SV.prepare(assets=C.MAIN_ASSETS, modules=(bad,))

    @needs_frozen
    @needs_models
    def test_spec_table_problem(self):
        orig = copy.deepcopy(C.registry.SPECS)
        try:
            C.registry.SPECS['measure.expression']['status'] = 'built'      # a pending row (P14-lite; light is built)
            with self.assertRaises(SV.StartRefused) as cm:
                SV.prepare(assets=C.MAIN_ASSETS)
            self.assertIn('spec table', str(cm.exception))
        finally:
            C.registry.SPECS.clear()
            C.registry.SPECS.update(orig)


if __name__ == '__main__':
    unittest.main()
