"""The real-back-end seam of proto/server.py (BUILD_PLAN 1.2, the four edits; stream A / WP1).

A fake back end (TestSim plus the new hooks render, rebuild, digests, close) exercises:
  edit 1  _s_render stores the back end's file, size and shot record per view; the charge and the version stamp are
          as before; a render the back end refuses charges nothing and changes nothing
  edit 2  _ensure_file publishes the real file through pngstrip (metadata dropped, random name), never the raw path
  edit 3  verify_replay uses backend.rebuild(text): program, scene key and digests compared; a failed or different
          rebuild is reported
  edit 4  _shot returns the real shot record when the image has one (compare_edit's same-shot rule)
  edit 5  (coordinator) no api default bypasses a backend's catalogue: passed or omitted, it is checked
plus the expr.* refusal path: raised from on_prim and render, rolled back by the authority (no check in handle).
TestSim itself is untouched: without the hooks every path is the synthetic one (the rest of the suite).
"""
import os
import struct
import unittest
import zlib

from common import SD, Local, S, TestSim, snapshot

import pngstrip


def png_with_text(w, h, text=b'Comment\x00secret-render-metadata'):
    """A real PNG (grey ramp) plus a tEXt chunk, as Blender writes its renders."""
    rgb = bytes((x * 255 // max(1, w - 1)) & 0xFF for _ in range(h) for x in range(w) for _c in range(3))
    data = pngstrip.write_rgb(w, h, rgb)
    chunk = struct.pack('>I', len(text)) + b'tEXt' + text + struct.pack('>I', zlib.crc32(b'tEXt' + text) & 0xffffffff)
    i = data.index(b'IDAT') - 4
    return data[:i] + chunk + data[i:]


class FakeBackend(TestSim):
    """TestSim + the new hooks. Renders are small real PNG files in a private directory; shot records carry a key
    made from shot_cam (what a camera.* call would change)."""

    def __init__(self, tmp, refuse_render=False, rebuild_mode='same'):
        super().__init__()
        self.tmp, self.refuse_render, self.rebuild_mode = tmp, refuse_render, rebuild_mode
        self.n, self.shot_cam, self.calls, self.closed = 0, 'cam-a', [], False

    def render(self, views, tier, expression='neutral', server=None):
        self.calls.append(('render', list(views), tier))
        if self.refuse_render:
            raise S.Refused('render: the scene worker refused (test)')
        out = []
        for v in views:
            self.n += 1
            w, h = (96, 128) if tier == 'P2' else (48, 64)
            p = os.path.join(self.tmp, f'raw_{self.n}.png')
            with open(p, 'wb') as f:
                f.write(png_with_text(w, h))
            out.append({'file': p, 'size': [w, h], 'shot': {'shot_key': f'{v}|{self.shot_cam}', 'view': v,
                                                            'camera': {'cam': self.shot_cam}, 'light': 'studio',
                                                            'ev': 0.0, 'render_s': 0.1 * self.n}})
        return out

    def digests(self):
        return {'face_W': 'w0', 'meshes': 'm0'}

    def rebuild(self, text):
        self.calls.append(('rebuild', len(text)))
        if self.rebuild_mode == 'raise':
            raise RuntimeError('worker died')
        if self.rebuild_mode == 'error':
            return {'error': 'replay refused call 1 (face.start_from): test'}
        fresh = S.Server(TestSim(), budget=0, publish=False, replay=True)      # a replay server: face.set_delta
        tok = fresh.attach('replay')
        fresh.begin('replay', client=tok)
        for n, kw in SD.parse_program(text):
            r = fresh.handle(n, kw, client=tok)
            if 'error' in r:
                fresh.end(False)
                return {'error': r['error']}
        fresh.end(True)
        dig = self.digests() if self.rebuild_mode != 'other_digest' else {'face_W': 'w1', 'meshes': 'm0'}
        return {'program': fresh.doc.program(SD.CHAR_NS), 'scene_key': fresh.scene.key(), 'digests': dig}

    def close(self):
        self.closed = True


class BackendSeam(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.tmp = tempfile.mkdtemp(prefix='seam-')
        os.chmod(self.tmp, 0o700)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def srv(self, **kw):
        b = FakeBackend(self.tmp, **kw)
        s = S.Server(b, budget=12)
        self.addCleanup(s.close)
        return s, b, Local(s)

    def test_render_hook_stores_file_size_and_shot(self):
        s, b, L = self.srv()
        L.begin()
        r = L.h('render', views=['front', 'left34'], tier='P1')
        e = s.end(True)
        self.assertIn('ok', r, r)
        self.assertEqual(s.used, 2)
        self.assertEqual(b.calls[0], ('render', ['front', 'left34'], 'P1'))
        for pub in r['ok']:
            rec = s.images[pub['image_id']]
            self.assertTrue(rec['file'].startswith(self.tmp))
            self.assertEqual(rec['size'], [48, 64])
            self.assertEqual(rec['shot']['view'], rec['view'])
            self.assertEqual(rec['version'], s.version)
            self.assertNotIn('file', pub)                    # the agent sees no raw path and no shot record
            self.assertNotIn('shot', pub)
            self.assertEqual(pub['size'], [48, 64])
        self.assertIn('renders 2 of 12 used', e['status'])

    def test_p0_through_the_agent_endpoint_charges_a_quarter(self):
        s, b, L = self.srv()
        L.begin()
        r = s.handle('render', {'tier': 'P0'}, client=L.tok)
        s.end(True)
        self.assertIn('ok', r, r)
        self.assertEqual(s.used, 0.25)
        self.assertEqual(s._s_budget()['used'], 0.25)

    def test_refused_render_changes_nothing_and_charges_nothing(self):
        s, b, L = self.srv(refuse_render=True)
        L.begin()
        before = snapshot(s)
        r = L.h('render', views=['front'], tier='P2')
        self.assertIn('error', r)
        self.assertIn('refused (test)', r['error'])
        self.assertEqual(snapshot(s), before)
        s.end(True)
        self.assertEqual(s.used, 0)

    def test_ensure_file_publishes_the_real_file_stripped(self):
        s, b, L = self.srv()
        L.begin()
        r = L.h('render', views=['front'], tier='P0')
        iid = r['ok'][0]['image_id']
        p = L.h('image_file', image=iid)['ok']
        s.end(True)
        raw = s.images[iid]['file']
        self.assertNotEqual(os.path.realpath(p), os.path.realpath(raw))
        self.assertEqual(os.path.dirname(p), s.dirs()['renders'])
        with open(p, 'rb') as f:
            pub = f.read()
        with open(raw, 'rb') as f:
            src = f.read()
        self.assertIn(b'secret-render-metadata', src)
        self.assertNotIn(b'secret-render-metadata', pub)
        self.assertEqual(pngstrip.strip(src), pub)          # same pixels, no metadata
        self.assertNotIn(iid, os.path.basename(p))

    def test_verify_replay_uses_rebuild(self):
        s, b, L = self.srv()
        L.cell([('face.start_from', {}), ('face.adjust_nose_width', {'delta_mm': 1.5})])
        same, detail, text = s.verify_replay()
        self.assertTrue(same, detail)
        self.assertIn(('rebuild', len(text)), b.calls)

    def test_verify_replay_reports_a_different_rebuild(self):
        for mode, want in (('other_digest', 'face_W'), ('raise', 'rebuild failed'), ('error', 'replay refused')):
            s, b, L = self.srv(rebuild_mode=mode)
            L.cell([('face.start_from', {})])
            same, detail, _ = s.verify_replay()
            self.assertFalse(same, mode)
            self.assertIn(want, detail, mode)

    def test_submit_runs_the_rebuild(self):
        s, b, L = self.srv()
        L.cell([('face.start_from', {})])
        text, same, msg = s.submit()
        self.assertTrue(same, msg)
        self.assertTrue(any(c[0] == 'rebuild' for c in b.calls))

    def test_shot_uses_the_real_shot_record(self):
        s, b, L = self.srv()
        L.begin()
        a = L.h('render', views=['front'], tier='P1')['ok'][0]['image_id']
        c = L.h('render', views=['front'], tier='P1')['ok'][0]['image_id']
        r1 = L.h('measure.compare_edit', image_a=a, image_b=c)
        b.shot_cam = 'cam-b'                       # the same document, another resolved camera
        d = L.h('render', views=['front'], tier='P1')['ok'][0]['image_id']
        r2 = L.h('measure.compare_edit', image_a=a, image_b=d)
        s.end(True)
        self.assertIn('ok', r1, r1)
        self.assertIn('error', r2)
        self.assertIn('differ in view, camera or light', r2['error'])
        self.assertEqual(S.Server._shot(s.images[a]), S.Server._shot(s.images[c]))
        self.assertNotEqual(S.Server._shot(s.images[a]), S.Server._shot(s.images[d]))

    def test_shot_without_a_record_is_the_document_snapshot(self):
        rec = {'state': {'slots': {('camera.set_lens', ()): {'focal_mm': 50.0}, ('hair.set_length', ()): {}}}}
        self.assertEqual(S.Server._shot(rec), {('camera.set_lens', ()): {'focal_mm': 50.0}})
        self.assertEqual(S.Server._shot({}), {})

    def test_testsim_has_none_of_the_new_hooks(self):
        for h in ('render', 'rebuild', 'digests', 'close'):
            self.assertFalse(callable(getattr(TestSim(), h, None)), h)

    def test_expr_refusal_through_the_hooks(self):
        """BUILD_PLAN 1.2: the expr.* refusal is raised from on_prim and render, so the authority rolls the call back
        with no NOT_BUILT check in handle (M0 exit 9 runs the real backend's text in m0_refusal_test)."""
        text = 'expr.* is not built yet: tier-1 tasks are neutral-only until M6 (SPEC v3.3 scope note)'

        class ExprBackend(FakeBackend):
            def on_prim(self, name, kw, server):
                if name.startswith('expr.'):
                    raise S.Refused(text)
                return super().on_prim(name, kw, server)

            def render(self, views, tier, expression='neutral', server=None):
                if expression != 'neutral':
                    raise S.Refused(text)
                return super().render(views, tier, expression, server)
        s = S.Server(ExprBackend(self.tmp), budget=12)
        self.addCleanup(s.close)
        L = Local(s)
        L.cell([('face.start_from', {})])
        L.begin()
        before = snapshot(s)
        for n, kw in (('expr.set_preset', {'name': 'smile_mild'}), ('expr.blink', {'amount': 0.5}),
                      ('expr.reset', {})):
            if n in SD.LANG.prims:
                self.assertEqual(L.h(n, **kw).get('error'), text, n)
        self.assertEqual(L.h('render', views=['front'], tier='P1', expression='smile_mild').get('error'), text)
        self.assertEqual(snapshot(s), before)
        self.assertIn('ok', L.h('render', views=['front'], tier='P0'))
        s.end(True)
        self.assertEqual(s.used, 0.25)                     # only the neutral render was charged

    def test_catalogued_api_default_is_checked(self):
        """Seam edit 5 (coordinator): an argument equal to its api default, passed or omitted, is checked
        against a backend's catalogue (v3.3 replace rule); only the 'auto' sentinel of an 'auto' default passes."""
        class MakeupBackend(FakeBackend):
            def catalogue(self, kind):
                return ['lip_red', 'blush_peach'] if kind == 'makeup_colour' else None
        s = S.Server(MakeupBackend(self.tmp), budget=12)
        self.addCleanup(s.close)
        L = Local(s)
        L.cell([('face.start_from', {})])
        L.begin()
        before = snapshot(s)
        r = L.h('makeup.set_blush', colour='blush_rose')               # the api default, passed
        self.assertIn('not in the catalogue', r.get('error', ''))
        r = L.h('makeup.set_blush', opacity=0.2)                        # the api default, omitted
        self.assertIn("colour defaults to 'blush_rose'", r.get('error', ''))
        r = L.h('makeup.set_lips')
        self.assertIn("colour defaults to 'lip_rose'", r.get('error', ''))
        self.assertEqual(snapshot(s), before)
        self.assertIn('ok', L.h('makeup.set_blush', colour='blush_peach'))
        self.assertIn('ok', L.h('makeup.set_lip_liner', colour='auto'))  # 'auto' is the server's choice
        self.assertIn('ok', L.h('makeup.set_lip_liner'))
        self.assertIn('error', L.h('makeup.set_lips', colour='auto'))     # 'auto' is no name where it is no default
        s.end(True)
        s2 = S.Server(TestSim(), budget=12)                               # no backend catalogue: as before
        self.addCleanup(s2.close)
        L2 = Local(s2)
        L2.cell([('face.start_from', {})])
        L2.begin()
        for n, kw in (('makeup.set_blush', {'colour': 'blush_rose'}), ('makeup.set_blush', {}),
                      ('top.set_colour', {}), ('makeup.set_lip_liner', {'colour': 'auto'})):
            self.assertIn('ok', L2.h(n, **kw), (n, kw))
        s2.end(True)


if __name__ == '__main__':
    unittest.main()
