"""P13 D2: measure.skin_colour and measure.compare_colour (colour_body.py), and the canonical face reader (canon.py).
Runs IN venv_tools' interpreter (cv2 for the frozen colour code; m2_run.py re-runs it there).

    <venv_tools>/bin/python -I -B scene_server/tests/m2_colour_test.py      (m2_run.py --tools)

  Body      given detections on a synthetic face (MediaPipe's canonical face projected; flat colours painted, no
            MetaHuman data): exact Lab values, signs, de2000, the sclera mask (iris and lid margins out, both eyes),
            the fixed refusals (R3a-refused regions, no face, too few pixels, closed eyes).
  Client    the real specs through MeasureClient on an in-process Dispatcher: S57 light/ev refusal, the deferred ratio
            keys absent, the no-leak scan on P3-key records.
  Real      the service process on E9R renders (D:, read in place; aggregates only).
"""
import hashlib
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m2_common as C  # noqa: E402
from m2_service_test import ASSETS_OK, ASSETS_WHY, BOTH_WHY, E9R_WHY, TOOLS_OK, session_base, test_assets  # noqa: E402

import numpy as np  # noqa: E402

from measure import canon  # noqa: E402
from measure import colour as CO  # noqa: E402
from measure import colour_body as CB  # noqa: E402
from measure import lab as LAB  # noqa: E402
from measure import light, pose, readout, shape_body  # noqa: E402,F401  (every MEASURE_MODULES body bound)
from measure import face_fit_body  # noqa: E402,F401  (the fitter round)
from measure import hair_read_body  # noqa: E402,F401  (fit.4)

MC, SV, rules, registry = C.MC, C.SV, C.rules, C.registry
SKIN, COMPARE = CB.SKIN, CB.COMPARE
W, H = 768, 1024                                           # a P2 frame
SKIN_RGB, SCLERA_RGB, GREY_RGB, IRIS_RGB = (196, 150, 128), (236, 232, 226), (190, 186, 182), (70, 50, 35)
if ASSETS_OK:
    SV.repoint_assets(test_assets())                       # the worktree has no assets/: the main tree's, copied


def layout(scale=26.0, centre=(384.0, 500.0), eye_open=1.0):
    """478 points: the canonical face projected (front, scale px/cm) plus synthetic iris points (radius 0.55 cm)."""
    V = canon.canonical_mesh()
    P = np.zeros((478, 2))
    P[:468, 0] = centre[0] + V[:, 0] * scale
    P[:468, 1] = centre[1] - V[:, 1] * scale
    for ring in (CO.EYE_R, CO.EYE_L):
        c = P[ring].mean(0)
        P[ring, 1] = c[1] + (P[ring, 1] - c[1]) * eye_open
    for (ci, ring_i), ring in zip(CB.IRIS, (CO.EYE_R, CO.EYE_L)):
        c, r = P[ring].mean(0), 0.55 * scale
        P[ci] = c
        for j, (dx, dy) in zip(ring_i, ((r, 0), (0, -r), (-r, 0), (0, r))):
            P[j] = c + (dx, dy)
    return P


def paint(pts, skin=SKIN_RGB, sclera=SCLERA_RGB, iris=IRIS_RGB):
    import cv2
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = skin
    for ring in (CO.EYE_R, CO.EYE_L):
        cv2.fillPoly(img, [np.round(pts[ring] * 8).astype(np.int32)], sclera, shift=3)
    for ci, ring_i in CB.IRIS:
        r = float(np.mean(np.linalg.norm(pts[list(ring_i)] - pts[ci], axis=1)))
        cv2.circle(img, (int(round(pts[ci][0] * 8)), int(round(pts[ci][1] * 8))), int(round(r * 8)), iris, -1, shift=3)
    return img


def lab_of(rgb):
    return LAB.lin_to_lab(LAB.u8_to_lin(np.array(rgb, np.uint8)))


class Img:
    def __init__(self, iid, kind='render'):
        self.id, self.kind, self.tier, self.view, self.version = iid, kind, 'P2', 'match:ref1', 1
        self.size, self.shot, self.sha256 = [W, H], C.shot_m1('hdri'), iid * 8


class Ctx(SV.Ctx):
    def __init__(self, data):
        super().__init__(None, {})
        self.data = data                                   # id -> (rgb, det, seg)

    def rgb(self, img):
        return self.data[img.id][0]

    def det(self, img):
        return self.data[img.id][1]

    def seg(self, img):
        return self.data[img.id][2]


def face(pts=None, found=True, **paint_kw):
    pts = layout() if pts is None else pts
    det = {'pts': pts, 'found': found, 'pose': (0.0, 3.0, 0.0), 'n_found': 9 if found else 2}
    return paint(pts, **paint_kw), det, np.full((H, W), CO.FACE_SKIN, np.uint8)


def skin(data, region='cheeks', iid='r1'):
    return CB.skin_colour(Ctx(data), image=Img(iid), region=region)


def compare(data, region='cheeks'):
    return CB.compare_colour(Ctx(data), ref=Img('ref1', 'reference'), render=Img('r1'), region=region)


def refused(test, fn):
    """The refusal text; anything else (a value, a defect, another exception) fails the test."""
    try:
        fn()
    except SV._Refuse as e:
        return str(e)
    except Exception as e:                                 # noqa: BLE001
        test.fail(f'not a refusal: {type(e).__name__}: {str(e)[:120]}')
    test.fail('no refusal')


@unittest.skipUnless(ASSETS_OK, ASSETS_WHY)
class Canon(unittest.TestCase):
    def test_canonical_mesh(self):
        V = canon.canonical_mesh()
        self.assertEqual(V.shape, (468, 3))
        self.assertLess(V[33, 0], 0)                       # the subject's right eye corner: image left
        self.assertGreater(V[263, 0], 0)
        self.assertGreater(V[10, 1], V[152, 1])            # forehead above chin (y up)
        self.assertAlmostEqual(float(V[263, 0] - V[33, 0]), 8.9, delta=0.3)     # outer eye corners, cm
        V[0, 0] = 99.0
        self.assertNotEqual(canon.canonical_mesh()[0, 0], 99.0)                # a copy

    def test_parser_refuses_damaged_bytes(self):
        import zipfile
        with zipfile.ZipFile(SV.M.frozen('face_landmarker')) as z:
            blob = z.read(canon.MEMBER)
        for bad in (blob[:-7], blob[:100], b'\x0a\xff'):
            with self.assertRaises(SV.M.FrozenDataError):
                canon._parse(bad)
        V, T = canon._parse(blob)
        self.assertEqual((V.shape, T.shape), ((468, 3), (898, 3)))

    def test_canonical_triangles(self):
        """D3 (batch 2): the index buffer's 898 triangles cover the 468 vertices; each triangle's normal points out of
        the face (z towards the camera) where the face looks forward; a copy."""
        V, T = canon.canonical_mesh(), canon.canonical_triangles()
        self.assertEqual(T.shape, (898, 3))
        self.assertEqual(sorted(set(T.ravel().tolist())), list(range(468)))
        n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        front = np.abs(V[T].mean(1)[:, 0]) < 3.0                       # the middle band of the face, cm
        self.assertGreater(float(np.mean(n[front, 2] > 0)), 0.9)
        t0 = int(T[0, 0])
        T[0, 0] = t0 + 1 if t0 < 467 else t0 - 1
        self.assertEqual(int(canon.canonical_triangles()[0, 0]), t0)                 # a copy

    def test_the_sha_check_runs_before_the_parse(self):
        """Review SHOULD 1: bundle bytes that are not the pinned ones (one byte appended: the zip still opens and
        its member would parse) give FrozenDataError, and _parse never runs; the pinned bytes, copied, parse once."""
        import tempfile
        from unittest import mock
        with open(SV.M.frozen('face_landmarker'), 'rb') as f:
            good = f.read()
        calls = []
        real_parse = canon._parse

        def spy(blob):
            calls.append(len(blob))
            return real_parse(blob)
        saved = dict(canon._C)
        try:
            with tempfile.TemporaryDirectory(prefix='p13canon_') as td:
                for tag, data, ok in (('changed', good + b'\x00', False), ('pinned', good, True)):
                    p = os.path.join(td, f'{tag}.task')
                    self.assertEqual(os.path.commonpath([os.path.realpath(p), os.path.realpath(td)]),
                                     os.path.realpath(td))            # the fixture writes inside its temp folder
                    with open(p, 'wb') as f:
                        f.write(data)
                    canon._C.clear()
                    calls.clear()
                    with mock.patch.object(canon, 'frozen', lambda name, _p=p: _p), \
                            mock.patch.object(canon, '_parse', spy):
                        if ok:
                            self.assertEqual(canon.canonical_mesh().shape, (468, 3))
                            self.assertEqual(len(calls), 1, tag)
                        else:
                            with self.assertRaises(SV.M.FrozenDataError):
                                canon.canonical_mesh()
                            self.assertEqual(calls, [], tag)
                            self.assertNotIn('mesh', canon._C)
        finally:
            canon._C.clear()
            canon._C.update(saved)


@unittest.skipUnless(ASSETS_OK, ASSETS_WHY)
class Body(unittest.TestCase):
    def test_skin_regions_exact(self):
        want = lab_of(SKIN_RGB)
        for region in CB.SKIN_REGIONS:
            v = skin({'r1': face()}, region)
            self.assertEqual(list(v), ['L', 'a', 'b', 'ita_deg', 'n_px'], region)
            for k, w in zip('Lab', want):
                self.assertAlmostEqual(v[k], w, delta=0.006, msg=region)
            self.assertGreaterEqual(v['n_px'], CB.MIN_PX, region)
            self.assertAlmostEqual(v['ita_deg'], float(np.degrees(np.arctan((want[0] - 50) / want[2]))), delta=0.01)

    def test_compare_sign_and_de2000(self):
        data = {'ref1': face(skin=(196, 150, 128)), 'r1': face(skin=(176, 134, 116))}
        v = compare(data)
        a, b = lab_of((196, 150, 128)), lab_of((176, 134, 116))
        self.assertEqual(list(v), ['de2000', 'dL', 'da', 'db'])                 # ratio keys deferred: absent
        self.assertAlmostEqual(v['dL'], b[0] - a[0], delta=0.006)
        self.assertLess(v['dL'], 0)                                            # the render is darker
        self.assertAlmostEqual(v['de2000'], LAB.de2000(a, b), delta=0.006)
        w = CB.compare_colour(Ctx({'ref1': data['r1'], 'r1': data['ref1']}), ref=Img('ref1', 'reference'),
                              render=Img('r1'), region='cheeks')
        self.assertEqual((w['dL'], w['da'], w['db']), (-v['dL'], -v['da'], -v['db']))
        self.assertAlmostEqual(w['de2000'], v['de2000'], delta=0.011)

    def test_skin_class_restricts(self):
        """Skin-only regions keep the segmenter's face-skin class only: pixels classed as clothes are not read even
        when they cover most of the cheeks."""
        rgb, det, cm = face()
        cut = int(0.7 * W)
        rgb[:, :cut] = (40, 40, 200)
        cm[:, :cut] = 4
        v = skin({'r1': (rgb, det, cm)}, 'cheeks')
        for k, w in zip('Lab', lab_of(SKIN_RGB)):
            self.assertAlmostEqual(v[k], w, delta=0.006)
        self.assertLess(v['n_px'], skin({'r1': face()}, 'cheeks')['n_px'] / 3)

    def test_every_compare_region(self):
        for region in CB.COMPARE_REGIONS:
            v = compare({'ref1': face(), 'r1': face()}, region)
            self.assertEqual(v, {'de2000': 0.0, 'dL': 0.0, 'da': 0.0, 'db': 0.0}, region)

    def test_sclera_reads_the_sclera_only(self):
        v = compare({'ref1': face(), 'r1': face(sclera=GREY_RGB)}, 'sclera')
        self.assertAlmostEqual(v['dL'], lab_of(GREY_RGB)[0] - lab_of(SCLERA_RGB)[0], delta=0.006)
        pts = layout()
        m = CB.sclera_mask(pts, (H, W))
        yy, xx = np.mgrid[:H, :W]
        for ci, ring_i in CB.IRIS:                         # nothing within the iris radius + margin
            r = float(np.mean(np.linalg.norm(pts[list(ring_i)] - pts[ci], axis=1)))
            self.assertFalse(m[np.hypot(xx - pts[ci][0], yy - pts[ci][1]) < r + 0.5].any())
            side = (xx < W / 2) if ci == 468 else (xx >= W / 2)
            self.assertGreater(int((m & side).sum()), 60)  # both eyes pooled: each contributes
        img = paint(pts)
        self.assertTrue((img[m] == SCLERA_RGB).all())      # inside the painted eye, off the lid line

    def test_the_mask_stays_off_the_lid_line(self):
        """Review NIT: the 3x3 erosion keeps every mask pixel off the eye contour (the lid margin, drawn 1 px wide
        with the same sub-pixel points); the filled contour itself touches it."""
        import cv2
        for eye_open in (1.0, 0.6):
            pts = layout(eye_open=eye_open)
            line = np.zeros((H, W), np.uint8)
            filled = np.zeros((H, W), np.uint8)
            for ring in (CO.EYE_R, CO.EYE_L):
                q = np.round(pts[ring] * 8).astype(np.int32)
                cv2.polylines(line, [q], True, 1, 1, shift=3)
                cv2.fillPoly(filled, [q], 1, shift=3)
            m = CB.sclera_mask(pts, (H, W))
            self.assertGreater(int(m.sum()), CB.MIN_PX, eye_open)
            self.assertFalse((m & (line > 0)).any(), eye_open)
            self.assertTrue(((filled > 0) & (line > 0)).any(), eye_open)    # without the erosion it would touch

    def test_closed_eyes_and_small_faces_not_measured(self):
        t = refused(self, lambda: compare({'ref1': face(layout(eye_open=0.12)), 'r1': face()}, 'sclera'))
        self.assertEqual(t, CB.TEXT_SCLERA.format(name='compare_colour', iid='ref1'))
        small = layout(scale=3.0)
        t = refused(self, lambda: skin({'r1': face(small)}, 'chin'))
        self.assertEqual(t, CB.TEXT_FEW.format(name='skin_colour', region='chin', iid='r1'))

    def test_r3a_refused_regions(self):
        for name, fn, regions in ((SKIN, lambda r: skin({'r1': face()}, r), ('neck',)),
                                  (COMPARE, lambda r: compare({'ref1': face(), 'r1': face()}, r),
                                   ('hair', 'brows', 'clothes'))):
            self.assertEqual(registry.R3A_REFUSED[name]['region'], regions)
            for r in regions:
                t = refused(self, lambda: fn(r))
                self.assertEqual(t, registry.R3A_REFUSED_TEXT.format(name=name.split('.')[1], what=f'region {r}'))

    def test_no_face(self):
        t = refused(self, lambda: skin({'r1': face(found=False)}))
        self.assertEqual(t, CB.TEXT_NO_FACE.format(name='skin_colour', iid='r1'))
        rgb, _, cm = face()
        t = refused(self, lambda: compare({'ref1': (rgb, None, cm), 'r1': face()}))
        self.assertEqual(t, CB.TEXT_NO_FACE.format(name='compare_colour', iid='ref1'))

    def test_unknown_region_is_a_defect(self):
        with self.assertRaises(rules.Defect):
            skin({'r1': face()}, 'lips')                   # not a skin_colour region (api's enum is checked first)

    def test_values_pass_the_specs(self):
        for name, v, images in ((SKIN, skin({'r1': face()}), {'image': [C.img('r1')]}),
                                (COMPARE, compare({'ref1': face(), 'r1': face(skin=(150, 110, 90))}),
                                 {'ref': [C.img('ref1', kind='reference')], 'render': [C.img('r1')]})):
            rules.check_result(registry.spec(name), v, {}, images)


class Spec(unittest.TestCase):
    def test_rows_and_regions_match_api(self):
        import json
        with open(os.path.join(C.ROOT, 'design', 'primitives', 'api.json')) as f:
            api = json.load(f)
        stack, ent = [api], {}
        while stack:
            o = stack.pop()
            if isinstance(o, dict):
                if o.get('name') in (SKIN, COMPARE) and 'args' in o:
                    ent[o['name']] = o
                stack.extend(o.values())
            elif isinstance(o, list):
                stack.extend(o)
        for name, table in ((SKIN, CB.SKIN_REGIONS), (COMPARE, CB.COMPARE_REGIONS)):
            enum = [a for a in ent[name]['args'] if a['name'] == 'region'][0]['range']
            self.assertEqual(sorted(set(table) | set(registry.R3A_REFUSED[name]['region'])), sorted(enum), name)
            self.assertFalse(set(table) & set(registry.R3A_REFUSED[name]['region']))
            sp = registry.spec(name)
            self.assertEqual(sp['status'], 'built')
            self.assertEqual([k.strip() for k in ent[name]['returns'].split(',')], list(sp['keys']), name)
        self.assertEqual(registry.spec(COMPARE)['deferred'], ('ratio_dL', 'ratio_da', 'ratio_db'))
        self.assertEqual(registry.spec(COMPARE)['match_groups'], ('light', 'ev'))
        self.assertIs(registry.BODIES[SKIN], CB.skin_colour)
        self.assertIs(registry.BODIES[COMPARE], CB.compare_colour)
        self.assertEqual(registry.spec_problems(), [])
        self.assertEqual(registry.bind_problems(), [])


@unittest.skipUnless(ASSETS_OK, ASSETS_WHY)
class Client(unittest.TestCase):
    """The real specs and bodies through MeasureClient (S57, redaction, leak scan) on an in-process Dispatcher whose
    Ctx is given the synthetic faces."""

    def setUp(self):
        self.data = {}
        self._orig = SV.Ctx.rgb, SV.Ctx.det, SV.Ctx.seg
        data = self.data
        SV.Ctx.rgb = lambda ctx, img: data[img.id][0]
        SV.Ctx.det = lambda ctx, img: data[img.id][1]
        SV.Ctx.seg = lambda ctx, img: data[img.id][2]
        d = SV.Dispatcher()
        import server as PS
        self.Refused = PS.Refused
        self.client = MC.MeasureClient(starter=lambda: MC.LocalTransport(d), refused=PS.Refused)
        rec = C.shot_m1('hdri', n_lights_built=2, hdri_id='planted_meadow_dusk', stats_label='synthetic_set')
        self.server = C.FakeServer({
            'ref1': C.rec('ref1', C.write_png(f'{self.id()}_ref1.png'), kind='reference', shot=rec),
            'r1': C.rec('r1', C.write_png(f'{self.id()}_r1.png'), tier='P2', shot=dict(rec, tier='P2')),
            'r2': C.rec('r2', C.write_png(f'{self.id()}_r2.png'), tier='P2', shot=dict(rec, ev=-3.0, tier='P2'))})

    def tearDown(self):
        SV.Ctx.rgb, SV.Ctx.det, SV.Ctx.seg = self._orig
        self.client.close()

    def test_served_and_clean(self):
        self.data.update({'ref1': face(), 'r1': face(skin=(180, 140, 120))})
        out = self.client.measure(COMPARE, {'ref': 'ref1', 'render': 'r1', 'region': 'cheeks'}, self.server)
        self.assertEqual(list(out['value']), ['de2000', 'dL', 'da', 'db'])
        out = self.client.measure(SKIN, {'image': 'r1', 'region': 'forehead'}, self.server)
        self.assertEqual(out['kind'], 'colour')

    def test_ev_mismatch_refused_before_the_body(self):
        self.data.update({'ref1': face(), 'r2': face()})
        with self.assertRaises(self.Refused) as cm:
            self.client.measure(COMPARE, {'ref': 'ref1', 'render': 'r2', 'region': 'cheeks'}, self.server)
        self.assertIn('differ in ev', str(cm.exception))
        self.assertNotIn('meadow', str(cm.exception))

    def test_texts_pass_the_leak_scan(self):
        images = {'ref': [C.img('ref1', kind='reference', shot=self.server.images['ref1']['shot'])],
                  'render': [C.img('r1', shot=self.server.images['r1']['shot'])]}
        hidden = rules.secret_strings(images)
        self.assertTrue(any(len(s) >= 6 for s in hidden))
        texts = [CB.TEXT_NO_FACE, CB.TEXT_FEW, CB.TEXT_SCLERA, registry.R3A_REFUSED_TEXT]
        for name in ('skin_colour', 'compare_colour'):
            for t in texts:
                for region in list(CB.COMPARE_REGIONS) + ['neck', 'hair', 'brows', 'clothes', 'forehead']:
                    s = t.format(name=name, iid='ref1', region=region, what=f'region {region}')
                    self.assertEqual(rules.clean_text(s), s)
                    self.assertEqual(rules.leak_problems(s, hidden), [], s)
        self.data.update({'ref1': face(), 'r1': face()})
        v = self.client.measure(COMPARE, {'ref': 'ref1', 'render': 'r1', 'region': 'sclera'}, self.server)['value']
        self.assertEqual(rules.leak_problems(v, hidden), [])


@unittest.skipUnless(TOOLS_OK and ASSETS_OK, BOTH_WHY)
@unittest.skipUnless(C.D_OK, E9R_WHY)
class Real(unittest.TestCase):
    """The service process on E9R renders: the detector and the segmenter for real."""

    def setUp(self):
        session_base()
        self.tr = MC.ProcessTransport.start(python=C.TOOLS_PY, assets=test_assets(), nice=19)
        self.n = 0

    def tearDown(self):
        self.tr.close()

    def call(self, name, args, **imgs):
        self.n += 1
        msg = {'op': 'measure', 'id': self.n, 'name': name, 'args': args, 'trusted': {},
               'images': {role: [self.img(p, iid, 'reference' if role == 'ref' else 'render')]
                          for role, (p, iid) in imgs.items()}}
        return self.tr.call(msg, timeout=120)

    @staticmethod
    def img(path, iid, kind):
        import struct
        with open(path, 'rb') as f:
            data = f.read()
        size = list(struct.unpack('>II', data[16:24]))
        return {'id': iid, 'kind': kind, 'tier': 'P2' if kind == 'render' else None, 'view': 'front', 'version': 0,
                'size': size, 'shot': C.shot_m1('hdri', tier='P2'), 'path': path,
                'sha256': hashlib.sha256(data).hexdigest()}

    def test_e9r_reads(self):
        a, b = (os.path.join(C.E9R, r) for r in C.E9R_SAMPLE[:2])
        same = self.call(COMPARE, {'region': 'cheeks'}, ref=(a, 'ref1'), render=(a, 'r1'))
        self.assertIn('ok', same, same.get('detail') or same.get('error'))
        self.assertEqual(same['ok']['value'], {'de2000': 0.0, 'dL': 0.0, 'da': 0.0, 'db': 0.0})
        ab = self.call(COMPARE, {'region': 'cheeks'}, ref=(a, 'ref1'), render=(b, 'r1'))['ok']['value']
        ba = self.call(COMPARE, {'region': 'cheeks'}, ref=(b, 'ref1'), render=(a, 'r1'))['ok']['value']
        self.assertEqual((ab['dL'], ab['da'], ab['db']), (-ba['dL'], -ba['da'], -ba['db']))
        self.assertAlmostEqual(ab['de2000'], ba['de2000'], delta=0.011)
        n_px = {}
        for region in CB.SKIN_REGIONS:
            rep = self.call(SKIN, {'region': region}, image=(a, 'r1'))
            self.assertIn('ok', rep, rep.get('error'))
            n_px[region] = rep['ok']['value']['n_px']
            self.assertGreaterEqual(n_px[region], CB.MIN_PX)
        sc = self.call(COMPARE, {'region': 'sclera'}, ref=(a, 'ref1'), render=(b, 'r1'))
        ok = 'ok' in sc
        if not ok:
            self.assertEqual(sc['error'], CB.TEXT_SCLERA.format(name='compare_colour', iid='ref1'))
        neck = self.call(SKIN, {'region': 'neck'}, image=(a, 'r1'))
        self.assertEqual(neck['error'], registry.R3A_REFUSED_TEXT.format(name='skin_colour', what='region neck'))
        print(f'  E9R colour: {len(n_px)} skin regions read (min n_px {min(n_px.values())}); sclera '
              f'{"read" if ok else "not measured (too few pixels)"}', file=sys.stderr)


GAINS = (0.8, 0.9, 1.0, 1.1)                                # oracle_conventions' sclera sweep


def ls_slope(xs, ys):
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


@unittest.skipUnless(TOOLS_OK and ASSETS_OK, BOTH_WHY)
@unittest.skipUnless(C.D_OK, E9R_WHY)
class ScleraGain(unittest.TestCase):
    """The measure side of ruling Q3's slope check: an E9R render's eyes scaled by a linear-light gain g (the
    eye contours filled and dilated, the iris included; the rest of the image untouched), in memory only (never
    written: MetaHuman-derived pixels), through the real detector and segmenter in process. For a linear gain the
    median sclera L* follows (L0 + 16) g^(1/3) - 16 exactly (CIE L*, Y > 0.009), so compare_colour(sclera).dL's
    least-squares slope over oracle_conventions' gains must match that curve's within 5 %. P5's "about 34 per unit
    gain" is this curve at L0 near 85; the render path (eyes.set_sclera_brightness through Cycles) is not tested
    here: the laptop cannot build eyes (topo template, BK-1)."""

    def test_sclera_dl_follows_a_linear_gain(self):
        import cv2
        mp = SV.Dispatcher().mediapipe()
        with open(os.path.join(C.E9R, C.E9R_SAMPLE[0]), 'rb') as f:
            base = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1].copy()
        det0 = mp.detect_tta9(base)
        self.assertTrue(det0 and det0['found'])
        eyes = np.zeros(base.shape[:2], np.uint8)
        for ring in (CO.EYE_R, CO.EYE_L):
            cv2.fillPoly(eyes, [np.round(det0['pts'][ring] * 8).astype(np.int32)], 1, shift=3)
        eyes = cv2.dilate(eyes, np.ones((9, 9), np.uint8)) > 0
        lin = LAB.u8_to_lin(base)
        data = {}
        for g in GAINS:
            x = lin.copy()
            x[eyes] = np.clip(x[eyes] * g, 0.0, 1.0)
            u8 = np.clip(np.round(np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055) * 255),
                         0, 255).astype(np.uint8)
            data[g] = (u8, mp.detect_tta9(u8), mp.segment(u8))
        ctx = Ctx({f'g{g}': data[g] for g in GAINS})
        ref0 = CB._stats(ctx, COMPARE, Img('g1.0', 'reference'), 'sclera', None)
        dl = [CB.compare_colour(ctx, ref=Img('g1.0', 'reference'), render=Img(f'g{g}'), region='sclera')['dL']
              for g in GAINS]
        L0 = ref0['L']
        want = ls_slope(GAINS, [(L0 + 16) * (g ** (1 / 3) - 1) for g in GAINS])
        got = ls_slope(GAINS, dl)
        self.assertEqual(dl[GAINS.index(1.0)], 0.0)
        self.assertTrue(all(a < b for a, b in zip(dl, dl[1:])), 'dL rises with the gain')
        self.assertAlmostEqual(got / want, 1.0, delta=0.05)
        print(f'  sclera gain (measure side, E9R, in memory): slope / linear-gain curve = {got / want:.3f}',
              file=sys.stderr)                            # review NIT: no measured value printed


if __name__ == '__main__':
    unittest.main()
