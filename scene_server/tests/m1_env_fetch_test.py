"""P3 plain tests of the box HDRI fetch (scene_server/box/hdri_fetch.py; P3 PREREG §10.2, BUILD_PLAN M1 exit 8's "by name
and md5 before the fetch"). chargen scene_server, 15 Nov 2026. No network: a fake opener answers the API and the file
requests from memory, and records every request. Synthetic manifests with made-up ids only.

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_env_fetch_test.py
"""
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
TESTS = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(TESTS)
for _p in (os.path.join(SS, 'box'), SS, TESTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import hdri_fetch as F  # noqa: E402
from prim import env as E  # noqa: E402
from prim import hdri_manifest as HM  # noqa: E402
from m1_env_pure_test import fake_set  # noqa: E402


class FakeNet:
    """urlopen(req, timeout) from a dict url -> bytes; records (url, user agent)."""

    def __init__(self, table):
        self.table, self.seen = dict(table), []

    def __call__(self, req, timeout=None):
        url = req.full_url
        self.seen.append((url, req.get_header('User-agent')))
        if url not in self.table:
            raise OSError(f'fake 404 {url}')
        return io.BytesIO(self.table[url])


class Fetch(unittest.TestCase):

    def setUp(self):
        self.raw, self.sha, self.dir = fake_set(3)
        self.mfst = HM.parse(self.raw, self.sha)
        self.out = tempfile.mkdtemp(prefix='m1fetch-')
        self.files = {}
        table = {}
        for i, hid in enumerate(self.mfst.ids):
            blob = f'hdr bytes {i}'.encode()
            md5 = hashlib.md5(blob).hexdigest()
            self.mfst.rows[hid]['md5'] = md5                  # the rows pin these files' md5s
            url = f'https://dl.polyhaven.org/file/{hid}_4k.hdr'
            table[F.API + hid] = json.dumps({'hdri': {'4k': {'hdr': {'url': url, 'md5': md5}}}}).encode()
            table[url] = blob
            self.files[hid] = blob
        self.table = table

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)
        shutil.rmtree(self.out, ignore_errors=True)

    def fetcher(self, table=None):
        net = FakeNet(self.table if table is None else table)
        return F.Fetcher(self.out, opener=net, pause=0.0, retry_wait=0.0), net

    def test_ok_downloads_checks_md5_and_writes_the_manifest(self):
        f, net = self.fetcher()
        rep = f.run(F.plan(self.mfst))
        self.assertEqual((rep['ok'], rep['failed']), (3, 0))
        for hid, blob in self.files.items():
            with open(os.path.join(self.out, f'{hid}_4k.hdr'), 'rb') as fh:
                self.assertEqual(fh.read(), blob)
        with open(os.path.join(self.out, 'manifest.json')) as fh:
            m = json.load(fh)
        self.assertEqual(sorted(x['file'] for x in m), sorted(f'{h}_4k.hdr' for h in self.files))
        self.assertTrue(all(ua == F.UA for _, ua in net.seen))
        self.assertFalse([u for u, _ in net.seen if not u.startswith((F.API, 'https://dl.polyhaven.org/'))])

    def test_an_id_that_is_not_a_row_is_refused_before_any_request(self):
        for ids in (['not_a_row'], [self.mfst.ids[0], 'not_a_row'], 'x', [1]):
            with self.assertRaises(Exception) as cm:
                F.plan(self.mfst, ids)
            self.assertIsInstance(cm.exception, F.FetchRefused)
            if ids == ['not_a_row']:
                self.assertEqual(str(cm.exception), E.unknown_hdri_text('not_a_row'))
        self.assertEqual(F.plan(self.mfst, [self.mfst.ids[1], self.mfst.ids[1]]),
                         [(self.mfst.ids[1], self.mfst.rows[self.mfst.ids[1]]['md5'])])

    def test_md5_changed_is_not_downloaded(self):
        hid = self.mfst.ids[0]
        t = dict(self.table)
        d = json.loads(t[F.API + hid])
        d['hdri']['4k']['hdr']['md5'] = '0' * 32
        t[F.API + hid] = json.dumps(d).encode()
        f, net = self.fetcher(t)
        rep = f.run(F.plan(self.mfst, [hid]))
        self.assertEqual(rep['rows'][0]['status'], 'md5_changed')
        self.assertEqual([k for k, _ in f.requests], ['api'])
        self.assertFalse(os.path.exists(os.path.join(self.out, f'{hid}_4k.hdr')))

    def test_other_host_and_bad_bytes_fail_and_leave_no_file(self):
        hid = self.mfst.ids[1]
        t = dict(self.table)
        d = json.loads(t[F.API + hid])
        d['hdri']['4k']['hdr']['url'] = 'https://example.org/x.hdr'
        t[F.API + hid] = json.dumps(d).encode()
        f, _ = self.fetcher(t)
        rep = f.run(F.plan(self.mfst, [hid]))
        self.assertEqual(rep['rows'][0]['status'], 'failed')
        self.assertEqual([k for k, _ in f.requests], ['api'] * F.MAX_TRIES)
        t = dict(self.table)
        url = json.loads(t[F.API + hid])['hdri']['4k']['hdr']['url']
        t[url] = b'other bytes'
        f, _ = self.fetcher(t)
        rep = f.run(F.plan(self.mfst, [hid]))
        self.assertEqual(rep['rows'][0]['status'], 'failed')
        self.assertEqual(os.listdir(self.out), [])

    def test_a_present_file_with_the_row_md5_is_kept_without_a_request(self):
        hid = self.mfst.ids[2]
        with open(os.path.join(self.out, f'{hid}_4k.hdr'), 'wb') as fh:
            fh.write(self.files[hid])
        f, net = self.fetcher()
        rep = f.run(F.plan(self.mfst, [hid]))
        self.assertEqual(rep['rows'][0]['status'], 'present')
        self.assertEqual(net.seen, [])

    def test_main_refuses_a_manifest_off_its_pin_before_any_request(self):
        p = os.path.join(self.dir, 'hdri_manifest.json')
        self.assertEqual(F.main(['--manifest', p, '--sha256', '0' * 64, '--out', self.out]), 2)
        self.assertEqual(os.listdir(self.out), [])
        ids = os.path.join(self.dir, 'ids.json')
        with open(ids, 'w') as fh:
            json.dump(['not_a_row'], fh)
        try:
            rc = F.main(['--manifest', p, '--sha256', self.sha, '--out', self.out, '--ids', ids])
        except Exception as e:  # noqa: BLE001  (main must refuse with exit 2, never raise)
            rc = f'raised {type(e).__name__}'
        self.assertEqual(rc, 2)
        self.assertEqual(os.listdir(self.out), [])
        with self.assertRaises(F.FetchRefused):
            F.Fetcher(self.out).run([], streams=3)


if __name__ == '__main__':
    unittest.main(verbosity=2)
