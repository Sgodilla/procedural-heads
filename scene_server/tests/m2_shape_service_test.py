"""P13 D1 on the real service: compare_shape's body under venv_tools' interpreter with the real detector (TTA9), on
E9R renders read in place on D: (never copied; aggregates only, no point, measure or face value printed).

    python -I -B scene_server/tests/m2_shape_service_test.py      (also in m2_run.py --tools)

  - a blank image refuses with the no-face text; a pair whose render is not a front view refuses with its text
    (E9R's yaw-35 render);
  - one image as both reference and render gives target_mm == current_mm on every row; the trusted fit_ok (option 1,
    16 Nov) decides the fit_args row: there with True, absent with False, the feature rows the same;
  - two heads: swapping reference and render negates (target - current); doubling both records' mm scale doubles it;
    every value passes the spec and the pair-form rule (the service checks them itself).
"""
import hashlib
import os
import struct
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m2_common as C  # noqa: E402
from m2_service_test import ASSETS_OK, BOTH_WHY, E9R_WHY, TOOLS_OK, session_base, test_assets  # noqa: E402

from measure import shape_body as SB  # noqa: E402

MC, rules, registry = C.MC, C.rules, C.registry
NAME = 'measure.compare_shape'
A, B, TURNED = (os.path.join(C.E9R, r) for r in C.E9R_SAMPLE)
F_CUR = {f: 40.0 + i for i, f in enumerate(('jaw_width', 'chin_height', 'philtrum_length', 'nose_length',
                                             'eye_spacing', 'eye_width', 'eye_height', 'upper_lip_height',
                                             'lower_lip_height', 'brow_height', 'iris_spacing', 'iris_drop_nasion',
                                             'iris_rise_menton'))}


def png_size(path):
    with open(path, 'rb') as f:
        head = f.read(24)
    assert head[:8] == b'\x89PNG\r\n\x1a\n' and head[12:16] == b'IHDR', path
    return list(struct.unpack('>II', head[16:24]))


def msg_img(path, iid, kind, mmpp=0.25):
    size = png_size(path)
    shot = C.shot_m1('hdri', projection={'mm_per_px_face_ctr': mmpp}, res=list(size), view='match:ref1')
    with open(path, 'rb') as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    return {'id': iid, 'kind': kind, 'tier': 'P1' if kind == 'render' else None, 'view': 'match:ref1', 'version': 0,
            'size': size, 'shot': shot, 'path': path, 'sha256': sha}


class Base(unittest.TestCase):
    def setUp(self):
        session_base()
        self.tr = MC.ProcessTransport.start(python=C.TOOLS_PY, assets=test_assets(), nice=19)
        self.n = 0
        hello = self.tr.call({'op': 'hello', 'id': 0})['ok']
        self.assertIn(NAME, hello['built'])
        self.assertEqual(hello['specs_digest'], registry.specs_digest())

    def tearDown(self):
        self.tr.close()

    def measure(self, ref, ren, mmpp=0.25, fit_ok=True):
        self.n += 1
        rep = self.tr.call({'op': 'measure', 'id': self.n, 'name': NAME, 'args': {},
                            'images': {'refs': [msg_img(ref, 'ref1', 'reference', mmpp)],
                                       'renders': [msg_img(ren, 'r1', 'render', mmpp)]},
                            'trusted': {'f_current': F_CUR, 'fit_ok': fit_ok, 'pose_signal': False}}, timeout=120)
        return rep


@unittest.skipUnless(TOOLS_OK and ASSETS_OK, BOTH_WHY)
class Blank(Base):
    def test_blank_image_refuses(self):
        p = C.write_png('blank.png', 384, 512, (128, 128, 128))
        rep = self.measure(p, p)
        self.assertTrue(rep.get('refused'), rep)
        self.assertEqual(rep['error'], SB.TEXT_NO_FACE.format(iid='ref1'))


@unittest.skipUnless(TOOLS_OK and ASSETS_OK, BOTH_WHY)
@unittest.skipUnless(C.D_OK, E9R_WHY)
class E9R(Base):
    def value(self, ref, ren, mmpp=0.25, fit_ok=True):
        rep = self.measure(ref, ren, mmpp, fit_ok)
        self.assertIn('ok', rep, rep.get('detail') or rep.get('error'))
        self.assertEqual(rep['ok']['kind'], 'shape')
        return rep['ok']['value']

    def test_turned_render_refuses(self):
        rep = self.measure(A, TURNED)
        self.assertTrue(rep.get('refused'), rep)
        self.assertEqual(rep['error'], SB.TEXT_NOT_FRONT.format(iid='r1'))

    def test_one_image_gives_current(self):
        v = self.value(A, A)
        for f in registry.SHAPE_FEATURES:
            self.assertEqual(v[f]['target_mm'], v[f]['current_mm'], f)
            self.assertEqual(v[f]['form'], 'pair')
            self.assertGreater(v[f]['se_mm'], 0)
        self.assertIn('fit_args', v)                                    # fit_ok True: the fit would be served
        v0 = self.value(A, A, fit_ok=False)                             # refused there: no fit_args row
        self.assertEqual(list(v0), list(registry.SHAPE_FEATURES))
        self.assertEqual({f: v0[f] for f in registry.SHAPE_FEATURES}, {f: v[f] for f in registry.SHAPE_FEATURES})

    def test_swap_and_scale(self):
        ab, ba, ab2 = self.value(A, B), self.value(B, A), self.value(A, B, mmpp=0.5)
        d = {f: ab[f]['target_mm'] - ab[f]['current_mm'] for f in registry.SHAPE_FEATURES}
        for f in registry.SHAPE_FEATURES:
            self.assertAlmostEqual(ba[f]['target_mm'] - ba[f]['current_mm'], -d[f], delta=0.011, msg=f)
            self.assertAlmostEqual(ab2[f]['target_mm'] - ab2[f]['current_mm'], 2 * d[f], delta=0.021, msg=f)
        self.assertGreater(max(abs(x) for x in d.values()), 0.0)             # two heads differ somewhere
        print(f'  E9R pair: {len(d)} rows, {sum(abs(x) > 0 for x in d.values())} non-zero differences',
              file=sys.stderr)


if __name__ == '__main__':
    unittest.main()
