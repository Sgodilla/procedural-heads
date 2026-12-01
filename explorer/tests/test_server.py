"""The explorer's server over loopback on a free port, with the synthetic tree (no D:, no outside network)."""
import http.client
import json
import os
import re
import shutil
import tempfile
import threading
import unittest

import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # run as a script

from explorer import data, server
from explorer.tests import fixtures as F


class ServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        server.QUIET = True
        cls.tmp = tempfile.mkdtemp(prefix='explorer_test_')
        cls.store = data.Store(data.load_config(F.build(cls.tmp)))
        cls.srv = server.make_server(cls.store, port=0)
        cls.port = cls.srv.server_address[1]
        cls.thread = threading.Thread(target=cls.srv.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        shutil.rmtree(cls.tmp, True)

    def get(self, path, method='GET', headers=None):
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=10)
        try:
            c.request(method, path, headers=headers or {})
            r = c.getresponse()
            return r.status, dict(r.getheaders()), r.read()
        finally:
            c.close()

    def test_binds_loopback_only(self):
        self.assertEqual(self.srv.server_address[0], '127.0.0.1')
        for bind in ('0.0.0.0', '', '::', 'localhost'):
            with self.assertRaises(ValueError):
                server.make_server(self.store, port=0, bind=bind)

    def test_page_and_headers(self):
        code, h, body = self.get('/')
        self.assertEqual(code, 200)
        self.assertIn("default-src 'none'", h['Content-Security-Policy'])
        self.assertEqual((h['X-Content-Type-Options'], h['Cross-Origin-Resource-Policy'], h['Cache-Control']),
                         ('nosniff', 'same-origin', 'no-store'))
        page = body.decode()
        self.assertEqual(re.findall(r'(?:https?:)?//[a-z0-9.-]+\.[a-z]{2,}', page), [])     # no outside address at all
        for bad in ('/srv/', '/mnt/', 'r3a-ds250', 'r3a-dry'):
            self.assertNotIn(bad, page)

    def test_api(self):
        code, _, body = self.get('/api/overview')
        ov = json.loads(body)
        self.assertEqual((code, len(ov['episodes']), ov['title']), (200, 5, 'Test explorer'))
        eid = ov['episodes'][0]['id']
        code, _, body = self.get('/api/episode/' + eid)
        ep = json.loads(body)
        self.assertEqual((code, ep['summary']['id']), (200, eid))
        code, h, img = self.get(ep['images'][0]['url'])
        self.assertEqual((code, h['Content-Type'], img[:2]), (200, 'image/jpeg', b'\xff\xd8'))
        self.assertIn('immutable', h['Cache-Control'])
        for path in ('/api/episode/nope', '/api/episode/' + eid + '/x', f'/img/{eid}/{"0" * 64}.jpg', f'/img/{eid}/..%2Fx',
                     '/mesh/topology', '/mesh/' + 'a' * 64, '/nothing', '/api/', '/img/a/b/c'):
            self.assertEqual(self.get(path)[0], 404, path)
        self.assertEqual(self.get('/healthz')[2], b'ok')

    def test_v2_routes(self):
        code, h, body = self.get('/api/gallery')
        g = json.loads(body)
        self.assertEqual((code, len(g['rows']), h['Cache-Control']), (200, 5, 'no-store'))
        code, _, body = self.get('/api/varies')
        self.assertEqual((code, json.loads(body)['n']), (200, 3))
        self.assertEqual(self.get('/api/varies?ds=0')[0], 200)
        for path in ('/api/varies?ds=9', '/api/gallery?ds=x'):
            self.assertIn(self.get(path)[0], (200, 404), path)                     # never a 500
        row = g['rows'][0]
        code, h, img = self.get(row['shot'])                                        # no small copy yet: the picture
        self.assertEqual((code, h['Content-Type'], img[:2], h['Cache-Control']), (200, 'image/jpeg', b'\xff\xd8', 'no-store'))
        self.assertEqual(self.get(row['photo'])[1]['Content-Type'], 'image/png')
        eid = row['id']
        for path in (f'/thumb/x/{eid}/scene1.png', f'/thumb/m/{eid}/{"0" * 64}.jpg', f'/thumb/m/{eid}/..%2Fx',
                     '/thumb/m/nope/scene1.png', f'/thumb/m/{eid}', f'/thumb/m/{eid}/a/b'):
            self.assertEqual(self.get(path)[0], 404, path)
        self.assertEqual(self.get(row['shot'], headers={'Sec-Fetch-Site': 'cross-site'})[0], 403)
        self.assertEqual(self.get('/api/gallery', headers={'Origin': 'http://evil.example'})[0], 403)

    def test_static_files(self):
        for path, ctype, head in (('/app.css', 'text/css', b''), ('/app.js', 'javascript', b''),
                                  ('/fonts/Archivo.ttf', 'font/ttf', b'\x00\x01\x00\x00'),
                                  ('/fonts/JetBrainsMono.ttf', 'font/ttf', b'\x00\x01\x00\x00')):
            code, h, body = self.get(path)
            self.assertEqual(code, 200, path)
            self.assertIn(ctype, h['Content-Type'])
            self.assertTrue(body.startswith(head) and len(body) > 1000, path)
            self.assertIn("default-src 'none'", h['Content-Security-Policy'])
        for path in ('/app.py', '/data.py', '/fonts/', '/fonts/..%2Fdata.py', '/fonts/OFL-Archivo.txt', '/page.html',
                     '/explorer.json', '/tests/fixtures.py'):
            self.assertEqual(self.get(path)[0], 404, path)

    def test_front_end_asks_nothing_outside(self):
        """The page, its style sheet and its script name no outside address, no local path and no run id."""
        csp = self.get('/')[1]['Content-Security-Policy']
        for part in ("script-src 'self'", "font-src 'self'", "connect-src 'self'", "img-src 'self' data:"):
            self.assertIn(part, csp)
        self.assertNotIn("'unsafe-eval'", csp)
        for path in ('/', '/app.css', '/app.js'):
            text = self.get(path)[2].decode()
            self.assertEqual(re.findall(r'(?:https?:)?//[a-z0-9.-]+\.[a-z]{2,}', text), [], path)
            for bad in ('/srv/', '/mnt/', '/' + 'home' + '/', 'r3a-ds250', 'r3a-dry', 'hdri_id'):
                self.assertNotIn(bad, text, (path, bad))
        js = self.get('/app.js')[2].decode()
        for bad in ('eval(', 'new Function', 'document.write', 'XMLHttpRequest', 'WebSocket', 'sendBeacon'):
            self.assertNotIn(bad, js, bad)

    def test_every_id_the_script_uses_is_on_the_page(self):
        page, js = self.get('/')[2].decode(), self.get('/app.js')[2].decode()
        ids = set(re.findall(r'id="([A-Za-z0-9_-]+)"', page))
        made = set(re.findall(r'id="([A-Za-z0-9_-]+)"', js))                        # ids the script writes itself
        used = set(re.findall(r"\$\('([A-Za-z0-9_-]+)'\)", js))
        self.assertEqual(sorted(used - ids - made), [])
        self.assertGreater(len(used), 30)

    def test_refusals(self):
        self.assertEqual(self.get('/api/overview', headers={'Host': 'evil.example'})[0], 403)
        self.assertEqual(self.get('/', headers={'Host': f'evil.example:{self.port}'})[0], 403)
        self.assertEqual(self.get('/api/overview', headers={'Sec-Fetch-Site': 'cross-site'})[0], 403)
        self.assertEqual(self.get('/api/overview', headers={'Origin': 'http://evil.example'})[0], 403)
        self.assertEqual(self.get('/api/overview', headers={'Sec-Fetch-Site': 'same-origin'})[0], 200)
        for m in ('POST', 'PUT', 'DELETE', 'PATCH', 'OPTIONS'):
            self.assertEqual(self.get('/api/overview', method=m)[0], 405, m)

    def test_read_only(self):
        before = sorted((dp, sorted(fn)) for dp, _, fn in os.walk(self.tmp))
        eid = json.loads(self.get('/api/gallery')[2])['rows'][0]['id']
        for path in ('/', '/api/overview', '/mesh/topology', '/api/gallery', '/api/varies', '/api/episode/' + eid,
                     f'/thumb/m/{eid}/scene1.png', '/app.js'):
            self.get(path)
        self.assertEqual(sorted((dp, sorted(fn)) for dp, _, fn in os.walk(self.tmp)), before)


if __name__ == '__main__':
    unittest.main()
