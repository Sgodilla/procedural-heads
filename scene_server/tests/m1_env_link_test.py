"""PS1 (chargen): the env manifest folder through a linked folder (the coordinator's ruling (C) on PS1's
question 3(d)). A box gets the env part at <W>/data/env, and a box step links prim/env.py's HDRI_MANIFEST_DIR (the
laptop's D: path) to that folder. No code reads another folder, and backend.py, worker.py and prim/env.py are not
changed. This test checks that the backend's and the worker's load paths take such a link and still fail closed.
Claude-written test code. Plain Python: no Blender, no D: data. The manifest sets are synthetic (made-up ids) and lie
in a temp folder under /var/tmp/ps1_*.

    cd procedural-heads && nice -n 19 <the pinned venv python> -I -B scene_server/tests/m1_env_link_test.py

  Link    backend.load_hdri_manifest() (its default folder) and the worker's _env_process load the manifest, its
          subset and its maps through the link. The worker has no hdri_manifest_dir option, so it uses prim/env.py's
          HDRI_MANIFEST_DIR. The worker holds the link's real path, and env_stats' strict set (and a map it reads)
          comes from the linked folder.
  Closed  A link to a wrong folder refuses on both paths: ManifestError on the backend, EnvFault on the worker,
          nothing held, strict mode off. The wrong folders are another manifest, a changed map, a changed subset, an
          empty folder and a missing target. A link re-pointed after a worker has loaded is refused as another
          folder.
"""
import hashlib
import io
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.dont_write_bytecode = True
TESTS = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(TESTS)
for _p in (SS, TESTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import backend as B  # noqa: E402
import worker as W  # noqa: E402
from prim import env as E  # noqa: E402
from prim import hdri_manifest as HM  # noqa: E402

VAR_TMP = '/var/tmp'
FAULT = 'the drawable manifest, its subset or the strict set'


def raised(fn, *a, **kw):
    """The exception fn raises (None if none): the tests assert its class, so a wrong class fails an assertion."""
    try:
        fn(*a, **kw)
    except Exception as e:  # noqa: BLE001
        return e
    return None


def npy_map(seed):
    """A 128 x 256 float32 map's .npy bytes (finite, 2-D: env_stats.read_map takes it)."""
    buf = io.BytesIO()
    np.save(buf, np.random.default_rng(seed).random((HM.MAP_H, HM.MAP_W), dtype=np.float32), allow_pickle=False)
    return buf.getvalue()


def make_set(folder, ids, seed=0):
    """Write a synthetic P3 manifest folder (manifest, subset, one map per row) to folder; returns its manifest's
    sha256 (the pin)."""
    os.makedirs(os.path.join(folder, HM.MAPS_DIR))
    rows, stats = [], {}
    for i, hid in enumerate(sorted(ids)):
        md5 = hashlib.md5(f'ps1 link fixture {hid}'.encode()).hexdigest()
        blob = npy_map(seed * 100 + i)
        with open(os.path.join(folder, HM.MAPS_DIR, HM.map_name(md5)), 'wb') as f:
            f.write(blob)
        e = {'hdri_id': hid, 'md5': md5, 'map_sha256': HM.sha256_bytes(blob), 'version': 'v3', 'mean_lum': 1.0 + i,
             'file': f'{hid}_4k.exr', 'size': 1000 + i}
        stats[HM.stats_key(md5)] = e
        rows.append({'id': hid, 'class': 'studio', 'md5': md5, 'files_hash': None, 'whitebalance_k': None,
                     'map_sha256': e['map_sha256'], 'entry_sha256': HM.sha256_bytes(HM.canonical(e))})
    sub = HM.canonical({'meta': {'n': len(rows)}, 'stats': stats})
    with open(os.path.join(folder, HM.SUBSET_NAME), 'wb') as f:
        f.write(sub)
    raw = HM.canonical({'schema': HM.SCHEMA, 'n': len(rows), 'rows': rows,
                        'subset': {'file': HM.SUBSET_NAME, 'sha256': HM.sha256_bytes(sub)},
                        'sources': {k: 'e' * 64 for k in HM.SOURCE_KEYS}})
    with open(os.path.join(folder, E.HDRI_MANIFEST_NAME), 'wb') as f:
        f.write(raw)
    return HM.sha256_bytes(raw)


class LinkedFolder(unittest.TestCase):
    """The box layout in a temp folder: W/data/env holds the files, and d/.../hdri_manifest_63f0221a (the stand-in for
    prim/env.py's HDRI_MANIFEST_DIR) is a symbolic link to it. prim/env.py's pin and folder are patched, and backend
    and worker read that one module. The worker's process state and env_stats' strict mode are restored after each
    test."""

    def setUp(self):
        base = VAR_TMP if os.path.isdir(VAR_TMP) else None
        self.root = tempfile.mkdtemp(prefix='ps1_envlink_', dir=base)
        self.addCleanup(shutil.rmtree, self.root, True)
        if base:
            self.assertTrue(os.path.realpath(self.root).startswith(os.path.realpath(VAR_TMP) + '/ps1_'))
        j = os.path.join
        self.wenv = j(self.root, 'W', 'data', 'env')
        self.sha = make_set(self.wenv, ('ok_a', 'ok_b', 'ok_c'))
        self.mfst = HM.load(j(self.wenv, E.HDRI_MANIFEST_NAME), self.sha)
        self.other = j(self.root, 'other')
        self.assertNotEqual(make_set(self.other, ('ok_d', 'ok_e'), seed=1), self.sha)
        self.badmap = j(self.root, 'badmap')
        shutil.copytree(self.wenv, self.badmap)
        m = sorted(os.listdir(j(self.badmap, HM.MAPS_DIR)))[0]
        with open(j(self.badmap, HM.MAPS_DIR, m), 'wb') as f:
            f.write(npy_map(999))                                   # a valid map, not the row's bytes
        self.badsub = j(self.root, 'badsub')
        shutil.copytree(self.wenv, self.badsub)
        with open(j(self.badsub, HM.SUBSET_NAME), 'ab') as f:
            f.write(b' ')
        self.empty = j(self.root, 'empty')
        os.makedirs(self.empty)
        self.missing = j(self.root, 'not_there')
        self.link = j(self.root, 'd', 'chargen_data', 'server_env', 'hdri_manifest_63f0221a')
        os.makedirs(os.path.dirname(self.link))
        os.symlink(self.wenv, self.link)
        self.out = j(self.root, 'out')
        os.makedirs(self.out)
        self.assertIs(B.PE, E)                                      # one prim/env.py for both paths
        self.assertIs(W.PE, E)
        for p in (mock.patch.object(E, 'HDRI_MANIFEST_DIR', self.link),
                  mock.patch.object(E, 'HDRI_MANIFEST_SHA256', self.sha)):
            p.start()
            self.addCleanup(p.stop)
        keep = dict(W._ENV_PROC)
        self.addCleanup(lambda: (W._ENV_PROC.clear(), W._ENV_PROC.update(keep)))
        self.addCleanup(self.strict_off)
        self.fresh_process()

    def strict_off(self):
        S = sys.modules.get('env_stats')
        if S is not None:
            S.set_strict(None)
            for k in [k for k in S._FROZEN if str(k[0]).startswith(self.root)]:
                del S._FROZEN[k]

    def fresh_process(self):
        """A new worker process's env state: the mh_env pin stubbed (it is not what this test is about)."""
        self.strict_off()
        W._ENV_PROC.clear()
        W._ENV_PROC['pin'] = (True, E.MH_ENV_TREE, None)

    def point(self, target):
        os.remove(self.link)
        os.symlink(target, self.link)

    def worker_load(self):
        """The worker's load path with prim/env.py's folder (a Scene with no hdri_manifest_dir option)."""
        return W.Scene({'out': self.out})._env_process()

    def test_the_backend_loads_through_the_link(self):
        self.assertTrue(os.path.islink(E.HDRI_MANIFEST_DIR))
        mfst = B.load_hdri_manifest()
        self.assertEqual(mfst.ids, self.mfst.ids)
        self.assertEqual(mfst.sha256, self.sha)
        self.assertEqual(mfst.path, os.path.join(self.link, E.HDRI_MANIFEST_NAME))      # the path as given
        self.assertEqual(B.load_hdri_manifest(maps=False).ids, self.mfst.ids)

    def test_the_worker_loads_through_the_link(self):
        P = self.worker_load()
        self.assertEqual(P['manifest'].ids, self.mfst.ids)
        self.assertEqual(P['manifest_dir'], os.path.realpath(self.wenv))             # the link's real path
        self.assertEqual(P['strict'], self.mfst.subset['sha256'])
        S = sys.modules['env_stats']
        self.assertTrue(S.strict_active())
        fz = S._STRICT['fz']
        self.assertEqual(fz['path'], os.path.join(os.path.realpath(self.wenv), HM.SUBSET_NAME))
        md5 = self.mfst.rows[self.mfst.ids[0]]['md5']
        m = S.map_for_md5(md5)                                      # strict: the subset's own map, by its sha256
        self.assertEqual(m.shape, (HM.MAP_H, HM.MAP_W))
        with open(os.path.join(self.wenv, HM.MAPS_DIR, HM.map_name(md5)), 'rb') as f:
            self.assertTrue(np.array_equal(m, np.load(io.BytesIO(f.read()), allow_pickle=False)))
        same = self.worker_load()                                   # the same folder again: served
        self.assertIs(same['manifest'], P['manifest'])
        again = W.Scene({'out': self.out, 'hdri_manifest_dir': self.wenv})._env_process()
        self.assertIs(again['manifest'], P['manifest'])             # the link and its target are one folder

    def test_a_link_to_a_wrong_folder_fails_closed(self):
        for name in ('other', 'badmap', 'badsub', 'empty', 'missing'):
            with self.subTest(name):
                self.point(getattr(self, name))
                got = raised(B.load_hdri_manifest)
                self.assertIsInstance(got, HM.ManifestError)
                self.fresh_process()
                got = raised(self.worker_load)
                self.assertIsInstance(got, W.EnvFault)
                self.assertIn(FAULT, str(got))
                self.assertNotIn('manifest', W._ENV_PROC)
                self.assertNotIn('manifest_dir', W._ENV_PROC)
                S = sys.modules.get('env_stats')
                self.assertFalse(S is not None and S.strict_active())
        self.point(self.wenv)                                       # the right folder again: both load
        self.assertEqual(B.load_hdri_manifest().ids, self.mfst.ids)
        self.fresh_process()
        self.assertEqual(self.worker_load()['manifest'].ids, self.mfst.ids)

    def test_a_link_re_pointed_after_the_worker_loaded_is_refused(self):
        self.worker_load()
        copy = os.path.join(self.root, 'copy')
        shutil.copytree(self.wenv, copy)
        for target in (self.other, copy):                           # even a byte-equal copy is another folder
            with self.subTest(os.path.basename(target)):
                self.point(target)
                got = raised(self.worker_load)
                self.assertIsInstance(got, W.EnvFault)
                self.assertIn('another folder', str(got))
                self.assertEqual(W._ENV_PROC['manifest_dir'], os.path.realpath(self.wenv))


if __name__ == '__main__':
    unittest.main(verbosity=2)
