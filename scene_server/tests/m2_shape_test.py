"""P13 D1: measure.compare_shape (shape_body.py) and its providers f_current and fit_ok (providers.py). Plain
Python (the authority's interpreter: numpy, no cv2 or MediaPipe): detections are given to the body through Ctx
(synthetic points, no MetaHuman data); the real detector runs in m2_shape_service_test (--tools).

    python -I -B scene_server/tests/m2_shape_test.py
"""
import ast
import json
import os
import sys
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m2_common as C  # noqa: E402

import numpy as np  # noqa: E402

from measure import providers as PV  # noqa: E402
from measure import shape as S  # noqa: E402
from measure import expr_signal as XS  # noqa: E402
from measure import shape_body as SB  # noqa: E402

MC, SV, rules, registry = C.MC, C.SV, C.rules, C.registry
NAME = 'measure.compare_shape'
if C.ROOT not in sys.path:
    sys.path.append(C.ROOT)                # testneeds, when the file is run directly
from testneeds import needs_dir, needs_file  # noqa: E402

# compare_shape's estimate reads the shape calibration table (shape.calibration()), which is not shipped; the
# in-process service also checks it among the frozen measure files at its hello. Every test that gets a
# compare_shape value or a body refusal needs it.
needs_frozen = needs_file(('scene_server/measure/data/shape_calibration_v1.json',
                           'scene_server/measure/data/shape_calibration_v1.json.sha256'),
                          'the shape calibration table (fitted on MetaHuman renders)')
PRIM = os.path.join(C.ROOT, 'design', 'primitives')
sys.path.insert(0, PRIM)
try:
    from r2 import r2_inputs as R2I  # noqa: E402   (only its constants: activate() runs when oracle_r2 is imported)
finally:
    sys.path.remove(PRIM)
# R2h-a's oracle (r2.oracle_r2) checks the LFM3 tokenizer and chat template when it is imported (r2_inputs.activate)
needs_lfm3 = needs_dir('CHARGEN_LFM3_MODEL', R2I.LAPTOP_MODEL, 'the LFM3 tokenizer and chat template', R2I.MODEL_FILES)
FRONT, TURNED = (0.0, 3.0, 0.0), (30.0, 3.0, 0.0)


def face_pts(seed=0, scale=1.0):
    """478 synthetic points (px), about a 300 px face centred at (192, 256), scaled about the centre."""
    rng = np.random.default_rng(seed)
    p = rng.uniform([42.0, 106.0], [342.0, 406.0], size=(478, 2))
    c = np.array([192.0, 256.0])
    return c + (p - c) * scale


def shot(mmpp=0.2, res=(768, 1024), **over):
    """The shared shot_m1 record with this face-centre scale (C.DROP: that key absent) and res."""
    proj = dict(C.shot_m1()['projection'], mm_per_px_face_ctr=mmpp)
    if mmpp is C.DROP:
        proj.pop('mm_per_px_face_ctr')
    rec = C.shot_m1('hdri', projection=proj, res=list(res))
    rec.update(over)
    return rec


class Img:
    """service.Image's attributes (a body's view of one image)."""

    def __init__(self, iid, kind='render', size=(384, 512), shot_rec=None):
        self.id, self.kind, self.tier, self.view, self.version = iid, kind, 'P1', 'front', 1
        self.size, self.shot, self.sha256 = list(size), shot() if shot_rec is None else shot_rec, iid * 8


class Ctx(SV.Ctx):
    """SV.Ctx with given detections and image shapes (refuse, log and trusted are the real ones)."""

    def __init__(self, trusted, dets):
        super().__init__(None, trusted)
        self.dets = dets

    def det(self, img):
        return self.dets[img.id]

    def rgb(self, img):
        return np.zeros((img.size[1], img.size[0], 3), np.uint8)


def det(pts, pose=FRONT, found=True):
    return {'pts': pts, 'pose': pose, 'found': found, 'n_found': 9 if found else 3}


def f_cur(base=50.0):
    return {f: base + i for i, f in enumerate(S.OBSERVED)}


def run(dets, refs=('ref1',), renders=('r1',), trusted=None, imgs=None):
    imgs = imgs or {}
    get = lambda i, k: imgs.get(i) or Img(i, k)              # noqa: E731
    trusted = {'f_current': f_cur(), 'fit_ok': True} if trusted is None else dict(trusted)
    trusted.setdefault('pose_signal', False)           # Round A: off unless a test turns it on
    ctx = Ctx(trusted, dets)
    return SB.compare_shape(ctx, refs=[get(i, 'reference') for i in refs], renders=[get(i, 'render') for i in renders])


def refused(test, *a, **kw):
    with test.assertRaises(SV._Refuse) as cm:
        run(*a, **kw)
    return str(cm.exception)


def api_args(name):
    with open(os.path.join(PRIM, 'api.json')) as fh:
        api = json.load(fh)
    stack = [api]
    while stack:
        o = stack.pop()
        if isinstance(o, dict):
            if o.get('name') == name and 'args' in o:
                return [a['name'] for a in o['args']]
            stack.extend(o.values())
        elif isinstance(o, list):
            stack.extend(o)
    raise KeyError(name)


BS_NAMES = ('mouthSmileLeft', 'mouthSmileRight', 'mouthPucker', 'mouthFunnel', 'eyeBlinkLeft', 'eyeBlinkRight')   # pucker: no flag


def posed(pts, gap=0.0, **scores):
    """A detection whose inner lip points are gap (a share of the eye spacing) apart, with the named scores."""
    p = np.array(pts, float)
    eye = S.measures_mm(p, 1.0)['eye_spacing']
    p[XS.INNER_LO] = p[XS.INNER_UP] + [0.0, gap * eye]
    d = det(p)
    d['bs_names'], d['bs'] = list(BS_NAMES), [float(scores.get(n, 0.0)) for n in BS_NAMES]
    return d


class PoseSignal(unittest.TestCase):
    """Round A: a reference that shows an expression gives fewer rows; the picture decides, not its record."""
    ON = {'f_current': None, 'fit_ok': True, 'pose_signal': True}

    def go(self, ref, **kw):
        t = dict(self.ON, f_current=f_cur())
        return run({'ref1': ref, 'r1': posed(face_pts(16))}, trusted=t, **kw)

    @needs_frozen
    def test_a_resting_reference_is_as_before(self):
        on = self.go(posed(face_pts(16, 1.01), gap=XS.LIP_GAP * 0.9, mouthSmileLeft=XS.SMILE * 0.9, mouthSmileRight=XS.SMILE * 0.9,
                           mouthPucker=1.0, mouthFunnel=1.0, eyeBlinkLeft=XS.LIDS * 0.9, eyeBlinkRight=XS.LIDS * 0.9))
        self.assertEqual(list(on), list(registry.SHAPE_FEATURES) + ['fit_args'])
        off = run({'ref1': posed(face_pts(16, 1.01), gap=XS.LIP_GAP * 0.9), 'r1': posed(face_pts(16))})
        self.assertEqual({f: on[f] for f in ('jaw_width', 'eye_width', 'brow_height')},
                         {f: off[f] for f in ('jaw_width', 'eye_width', 'brow_height')})

    @needs_frozen
    def test_each_flag_drops_its_rows(self):
        mouth = set(XS.MOUTH)
        for kw, flag, gone in ((dict(gap=XS.LIP_GAP), 'lips_apart', mouth | {'eye_height', 'brow_height', 'nose_length'}),
                               (dict(mouthSmileLeft=XS.SMILE), 'smile', mouth | {'eye_height'}),      # one side is enough
                               (dict(eyeBlinkLeft=XS.LIDS, eyeBlinkRight=XS.LIDS), 'lids', {'eye_height', 'brow_height'})):
            v = self.go(posed(face_pts(16, 1.01), **kw))
            self.assertEqual(list(v), [f for f in registry.SHAPE_FEATURES if f not in gone] + ['pose'], flag)
            self.assertEqual(v['pose'], {f: f == flag for f in XS.FLAGS})
            self.assertTrue(set(XS.ALWAYS) <= set(v))
            images = {'refs': [C.img('ref1', kind='reference')], 'renders': [C.img('r1')]}
            self.assertEqual(rules.value_problems(registry.spec(NAME), v), [])
            rules.check_result(registry.spec(NAME), v, {}, images)

    @needs_frozen
    def test_the_record_is_never_asked(self):
        """A reference whose record says 'smile' but whose picture is at rest gives all ten rows; a picture that
        smiles gives fewer whatever its record says; with the signal off (expressions not built) nothing is dropped."""
        rest, smile = posed(face_pts(16, 1.01)), posed(face_pts(16, 1.01), gap=0.2)
        rec = shot(expression='smile_teeth', expr={'calls': [['expr.set', {'name': 'smile_teeth', 'intensity': 0.9}]]})
        v = self.go(rest, imgs={'ref1': Img('ref1', 'reference', shot_rec=rec)})
        self.assertEqual(list(v), list(registry.SHAPE_FEATURES) + ['fit_args'])
        self.assertNotIn('upper_lip_height', self.go(smile))
        self.assertIn('upper_lip_height', run({'ref1': smile, 'r1': posed(face_pts(16))}))
        with open(SB.__file__) as fh:
            src = fh.read()
        self.assertNotIn("'expression'", src)
        self.assertNotIn("'expr'", src)

    @needs_frozen
    def test_several_pairs_keep_what_one_resting_photo_gives(self):
        t = dict(self.ON, f_current=f_cur())
        dets = {'ref1': posed(face_pts(16, 1.01), gap=0.2), 'ref2': posed(face_pts(17, 1.01)), 'r1': posed(face_pts(16)),
                'r2': posed(face_pts(17))}
        v = run(dets, refs=('ref1', 'ref2'), renders=('r1', 'r2'), trusted=t)
        only = run({'ref1': dets['ref2'], 'r1': dets['r2']}, trusted=t)
        self.assertEqual(list(v), list(registry.SHAPE_FEATURES) + ['pose', 'fit_args'])
        self.assertEqual(v['upper_lip_height']['target_mm'], only['upper_lip_height']['target_mm'])
        self.assertNotEqual(v['jaw_width']['target_mm'], only['jaw_width']['target_mm'])

    @needs_frozen
    def test_signal_must_be_a_bool_and_the_provider_reads_what_is_built(self):
        for bad in (None, 1, 'yes'):
            with self.assertRaises(rules.Defect):
                run({'ref1': posed(face_pts(16)), 'r1': posed(face_pts(16))}, trusted=dict(self.ON, f_current=f_cur(), pose_signal=bad))
        B = types.SimpleNamespace
        self.assertIs(PV.pose_signal(None, B(built={'env', 'expr'}), {}, {}), True)
        self.assertIs(PV.pose_signal(None, B(built={'env', 'hair'}), {}, {}), False)
        self.assertIs(PV.pose_signal(None, B(), {}, {}), False)
        self.assertIs(PV.PROVIDERS['pose_signal'], PV.pose_signal)

    def test_skip_table(self):
        self.assertEqual(XS.skipped(XS.NONE), ())
        self.assertEqual(set(XS.SKIPPABLE) | set(XS.ALWAYS), set(registry.SHAPE_FEATURES))
        self.assertEqual(XS.skipped({f: True for f in XS.FLAGS}), XS.SKIPPABLE)


class Spec(unittest.TestCase):
    def test_row_built_and_valid(self):
        sp = registry.spec(NAME)
        self.assertEqual(sp['status'], 'built')
        self.assertEqual(sp['trusted'], ('f_current', 'fit_ok', 'pose_signal'))
        self.assertEqual(sp['optional_rows'], ('fit_args', 'pose') + XS.SKIPPABLE)
        self.assertEqual((registry.SHAPE_POSE, registry.SHAPE_SKIPPABLE), (XS.FLAGS, XS.SKIPPABLE))
        self.assertEqual(sp['post'], ('pair_form_only',))
        self.assertEqual(sp['owner'], 'P13')
        self.assertEqual(registry.spec_problems(), [])
        self.assertIn('measure.shape_body', registry.MEASURE_MODULES)
        self.assertIs(registry.BODIES[NAME], SB.compare_shape)
        self.assertEqual(list(sp['keys']), list(registry.SHAPE_FEATURES) + ['fit_args', 'pose'])

    def test_features_are_frozen_named_and_no_iris(self):
        self.assertEqual(registry.SHAPE_FEATURES, tuple(S.NAMED))
        self.assertFalse(any(f.startswith('iris') for f in registry.spec(NAME)['keys']))
        self.assertFalse(any('iris' in a for a in registry.SHAPE_FIT_ARGS))

    def test_fit_args_are_api_order_without_iris(self):
        api = api_args('face.fit_measured')
        self.assertEqual(len(api), 26)
        self.assertEqual(list(registry.SHAPE_FIT_ARGS), [a for a in api if 'iris' not in a])

    def test_p4_writes_the_keys_the_scale_reads(self):
        """Review SHOULD 3, against P4's code on main: the worker's shot record has projection =
        prim/shot.projection, mh_render.cam_info's mm_per_px_<point> and px_<point> at 'face_ctr' (the held centre)
        and 'nose_tip', and res = the frame's resolution_x, resolution_y, the frame cam_info measures on. The shared
        fixture has exactly those projection keys."""
        def src(*p):
            with open(os.path.join(C.ROOT, *p), encoding='utf-8') as fh:
                return fh.read()
        shot_py, worker = src('scene_server', 'prim', 'shot.py'), src('scene_server', 'worker.py')
        mh = src('mh_trial', 'blender', 'mh_render.py')
        self.assertIn("pts = {'face_ctr': held['ctr'], 'nose_tip': nose_tip}", shot_py)
        self.assertIn("if k.startswith(('mm_per_px_', 'px_'))", shot_py)
        self.assertIn("'projection': SH.projection(env, held, ", worker)
        self.assertIn("'res': [int(env.render.resolution_x), int(env.render.resolution_y)]", worker)
        self.assertIn("rx, ry = env.render.resolution_x, env.render.resolution_y", mh)
        self.assertIn("out[f'mm_per_px_{k}'] = ", mh)
        self.assertIn("out[f'px_{k}'] = ", mh)
        self.assertEqual(sorted(C.shot_m1()['projection']),
                         ['mm_per_px_face_ctr', 'mm_per_px_nose_tip', 'px_face_ctr', 'px_nose_tip'])

    def test_observed_order_is_fit_measured(self):
        """providers.f_current maps observe_placed's vector by frozen shape.OBSERVED: it must be fit_measured's
        (read from its source, so the test imports no face model)."""
        with open(os.path.join(PRIM, 'serverlib', 'fit_measured.py')) as fh:
            tree = ast.parse(fh.read())
        lits = {t.id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                for t in n.targets if isinstance(t, ast.Name) and t.id in ('NAMED', 'IRIS')}
        self.assertEqual(lits['NAMED'] + lits['IRIS'], list(S.OBSERVED))


class Body(unittest.TestCase):
    @needs_frozen
    def test_same_points_give_current(self):
        p = face_pts(1)
        v = run({'ref1': det(p), 'r1': det(p.copy())})
        for i, f in enumerate(registry.SHAPE_FEATURES):
            self.assertEqual(v[f], {'target_mm': round(50.0 + i, 2), 'se_mm': v[f]['se_mm'],
                                    'current_mm': round(50.0 + i, 2), 'form': 'pair'})

    @needs_frozen
    def test_pair_formula_and_scale(self):
        """y = f_current + (m_ref - m_render) / slope with each image's mm scale (record x res / image size); se is
        frozen estimate's k_pair one."""
        pr, pn = face_pts(2, 1.04), face_pts(2)
        v = run({'ref1': det(pr), 'r1': det(pn)})
        mm = 0.2 * 1024 / 512
        y, se = S.estimate(S.measures_mm(pr, mm), form='pair', f_current=f_cur(), m_render=S.measures_mm(pn, mm))
        cal = S.calibration()['features']
        for f in registry.SHAPE_FEATURES:
            self.assertAlmostEqual(v[f]['target_mm'], y[f], delta=0.0051)
            self.assertNotAlmostEqual(v[f]['target_mm'], v[f]['current_mm'], delta=0.0051)
            self.assertEqual(v[f]['current_mm'], round(f_cur()[f], 2))          # the provider's value, not y
            self.assertAlmostEqual(v[f]['se_mm'], se[f], delta=0.0051)
            self.assertAlmostEqual(se[f], float(np.hypot(1.45 * cal[f]['single_image_sd_mm'], cal[f]['shot_sd_mm'])))
        # a scale twice as large doubles every difference (the record's scale is read, not assumed)
        imgs = {'ref1': Img('ref1', 'reference', shot_rec=shot(0.4)), 'r1': Img('r1', shot_rec=shot(0.4))}
        v2 = run({'ref1': det(pr), 'r1': det(pn)}, imgs=imgs)
        for f in registry.SHAPE_FEATURES:
            d1, d2 = v[f]['target_mm'] - v[f]['current_mm'], v2[f]['target_mm'] - v2[f]['current_mm']
            self.assertAlmostEqual(d2, 2 * d1, delta=0.011)

    @needs_frozen
    def test_unequal_scales_on_ref_and_render(self):
        """Review SHOULD 2: a P2 reference (scale 0.2 at res 768x1024, decoded at 384x512: 0.4 mm/px) against a P1
        render (0.45 at 384x512, decoded at 576x768: 0.3 mm/px): each image is measured at its own scale."""
        pr, pn = face_pts(14, 0.76), face_pts(14)
        imgs = {'ref1': Img('ref1', 'reference', size=(384, 512), shot_rec=shot(0.2, res=(768, 1024))),
                'r1': Img('r1', size=(576, 768), shot_rec=shot(0.45, res=(384, 512)))}
        v = run({'ref1': det(pr), 'r1': det(pn)}, imgs=imgs)
        m_ref, m_ren = S.measures_mm(pr, 0.2 * 1024 / 512), S.measures_mm(pn, 0.45 * 512 / 768)
        y, se = S.estimate(m_ref, form='pair', f_current=f_cur(), m_render=m_ren)
        same, _ = S.estimate(m_ref, form='pair', f_current=f_cur(), m_render=S.measures_mm(pn, 0.4))
        for f in registry.SHAPE_FEATURES:
            self.assertAlmostEqual(v[f]['target_mm'], y[f], delta=0.0051, msg=f)
            self.assertAlmostEqual(v[f]['se_mm'], se[f], delta=0.0051, msg=f)
        self.assertGreater(max(abs(y[f] - same[f]) for f in registry.SHAPE_FEATURES), 1.0)   # the scales matter

    def test_the_scale_of_the_shared_p4_record(self):
        """Review SHOULD 3: the unmodified shared shot_m1 fixture (P4's projection keys; its res is the frame the
        worker rendered and cam_info measured) gives the scale by the formula."""
        rec = C.shot_m1('hdri')
        for size in ((384, 512), (768, 1024)):
            self.assertAlmostEqual(SB._scale(Ctx({}, {}), Img('r1', size=size, shot_rec=rec)),
                                   rec['projection']['mm_per_px_face_ctr'] * max(rec['res']) / max(size), places=12)

    @needs_frozen
    def test_swap_negates(self):
        pa, pb = face_pts(3, 1.03), face_pts(3)
        v = run({'ref1': det(pa), 'r1': det(pb)})
        w = run({'ref1': det(pb), 'r1': det(pa)})
        for f in registry.SHAPE_FEATURES:
            cur = v[f]['current_mm']
            self.assertAlmostEqual(v[f]['target_mm'] - cur, -(w[f]['target_mm'] - cur), delta=0.011)

    @needs_frozen
    def test_several_pairs_mean_and_se_kept(self):
        pa, pb, pc = face_pts(4, 1.02), face_pts(4, 0.99), face_pts(4)
        dets = {'ref1': det(pa), 'ref2': det(pb), 'r1': det(pc), 'r2': det(pc.copy())}
        v = run(dets, refs=('ref1', 'ref2'), renders=('r1', 'r2'))
        a = run({'ref1': det(pa), 'r1': det(pc)})
        b = run({'ref1': det(pb), 'r1': det(pc)})
        for f in registry.SHAPE_FEATURES:
            self.assertAlmostEqual(v[f]['target_mm'], (a[f]['target_mm'] + b[f]['target_mm']) / 2, delta=0.011)
            self.assertEqual(v[f]['se_mm'], a[f]['se_mm'])

    @needs_frozen
    def test_fit_args_row(self):
        v = run({'ref1': det(face_pts(5, 1.01)), 'r1': det(face_pts(5))})
        fa = v['fit_args']
        self.assertEqual(list(fa), list(registry.SHAPE_FIT_ARGS))
        for f in registry.SHAPE_FEATURES:
            self.assertEqual(fa[f + '_mm'], v[f]['target_mm'])
            self.assertEqual(fa[f + '_se_mm'], v[f]['se_mm'])

    @needs_frozen
    def test_fit_args_only_when_the_fit_is_served(self):
        """Option 1: fit_ok False (a loaded face, R3a's included) prints the 10 rows and no fit_args row; the
        value still passes the spec (fit_args is an optional row). A fit_ok that is not a bool is a defect."""
        dets = {'ref1': det(face_pts(16, 1.01)), 'r1': det(face_pts(16))}
        served = run(dets)
        bare = run(dets, trusted={'f_current': f_cur(), 'fit_ok': False})
        self.assertEqual(list(bare), list(registry.SHAPE_FEATURES))
        self.assertEqual(bare, {k: v for k, v in served.items() if k != 'fit_args'})
        images = {'refs': [C.img('ref1', kind='reference')], 'renders': [C.img('r1')]}
        self.assertEqual(rules.value_problems(registry.spec(NAME), bare), [])
        rules.check_result(registry.spec(NAME), bare, {}, images)       # raises on any problem
        for bad in (None, 1, 0, 'true', [True]):
            with self.assertRaises(rules.Defect, msg=repr(bad)) as cm:
                run(dets, trusted={'f_current': f_cur(), 'fit_ok': bad})
            self.assertEqual(cm.exception.reason, 'a missing input')
        with self.assertRaises(rules.Defect):
            run(dets, trusted={'f_current': f_cur()})

    @needs_frozen
    def test_value_passes_the_spec_and_rules(self):
        v = run({'ref1': det(face_pts(6, 1.01)), 'r1': det(face_pts(6))})
        images = {'refs': [C.img('ref1', kind='reference')], 'renders': [C.img('r1')]}
        rules.check_result(registry.spec(NAME), v, {}, images)          # raises on any problem
        self.assertEqual(list(v), list(registry.SHAPE_FEATURES) + ['fit_args'])
        self.assertEqual({r['form'] for k, r in v.items() if k != 'fit_args'}, {'pair'})
        bad = dict(v, jaw_width=dict(v['jaw_width'], form='abs'))
        with self.assertRaises(rules.Defect):
            rules.check_result(registry.spec(NAME), bad, {}, images)

    @needs_frozen
    def test_no_negative_zero(self):
        p = face_pts(7)
        v = run({'ref1': det(p), 'r1': det(p.copy())},
                trusted={'f_current': {f: -0.001 for f in S.OBSERVED}, 'fit_ok': True})
        self.assertEqual(json.dumps(v['jaw_width']['current_mm']), '0.0')

    @needs_frozen
    def test_refusals_are_fixed_texts(self):
        p = face_pts(8)
        cases = {
            'no face in ref': ({'ref1': None, 'r1': det(p)}, SB.TEXT_NO_FACE.format(iid='ref1')),
            'unreliable render': ({'ref1': det(p), 'r1': det(p, found=False)}, SB.TEXT_NO_FACE.format(iid='r1')),
            'turned render': ({'ref1': det(p), 'r1': det(p, pose=TURNED)}, SB.TEXT_NOT_FRONT.format(iid='r1')),
            'turned ref': ({'ref1': det(p, pose=(-26.0, 0.0, 0.0)), 'r1': det(p)},
                           SB.TEXT_NOT_FRONT.format(iid='ref1')),
            'no pose': ({'ref1': det(p, pose=None), 'r1': det(p)}, SB.TEXT_NOT_FRONT.format(iid='ref1')),
        }
        for k, (dets, want) in cases.items():
            self.assertEqual(refused(self, dets), want, k)
        self.assertEqual(run({'ref1': det(p, pose=(25.0, 0, 0)), 'r1': det(p)})['jaw_width']['form'], 'pair')

    @needs_frozen
    def test_scale_refusals(self):
        p = face_pts(9)
        dets = {'ref1': det(p), 'r1': det(p)}
        for k, rec in (('no projection', C.shot_m1('hdri', res=[768, 1024], projection=C.DROP)),
                       ('no face_ctr scale', shot(mmpp=C.DROP)),
                       ('token scale', shot(mmpp='h:' + 'a' * 32)),
                       ('zero scale', shot(mmpp=0.0)),
                       ('bool scale', shot(mmpp=True)),
                       ('no res', dict(shot(), res=None)),
                       ('no record', None)):
            for iid, kind in (('ref1', 'reference'), ('r1', 'render')):     # review SHOULD 2: either side
                img = Img(iid, kind, shot_rec=rec if rec is not None else {})
                if rec is None:
                    img.shot = None
                self.assertEqual(refused(self, dets, imgs={iid: img}), SB.TEXT_NO_SCALE.format(iid=iid), (k, iid))

    def test_bad_f_current_is_a_defect(self):
        p = face_pts(10)
        dets = {'ref1': det(p), 'r1': det(p)}
        for bad in (None, {}, dict(f_cur(), jaw_width=True), dict(f_cur(), jaw_width='1'),
                    {k: v for k, v in f_cur().items() if k != 'iris_spacing'}, dict(f_cur(), extra=1.0)):
            with self.assertRaises(rules.Defect) as cm:
                run(dets, trusted={'f_current': bad, 'fit_ok': True})
            self.assertEqual(cm.exception.reason, 'a missing input')


class NoLeak(unittest.TestCase):
    """Every printed string of compare_shape (values and refusal texts) passes the client's no-leak scan for records
    with P3's exact key sets (HDRI and grey worlds; leaves of 6+ characters fail closed)."""

    def secrets(self):
        recs = [C.shot_m1(w, projection={'mm_per_px_face_ctr': 0.2}, n_lights_built=2, stats_label='synthetic_set',
                          hdri_id='planted_meadow_dusk', mh_env_commit='abcdef0123') for w in ('hdri', 'grey')]
        images = {'refs': [C.img('ref1', kind='reference', shot=recs[0])], 'renders': [C.img('r1', shot=recs[1])]}
        hidden = rules.secret_strings(images)
        self.assertTrue(any(len(s) >= 6 for s in hidden))
        return hidden

    @needs_frozen
    def test_values_and_texts_clean(self):
        hidden = self.secrets()
        v = run({'ref1': det(face_pts(11, 1.02)), 'r1': det(face_pts(11))})
        self.assertEqual(rules.leak_problems(v, hidden), [])
        texts = [t.format(iid=i) for t in (SB.TEXT_NO_FACE, SB.TEXT_NOT_FRONT, SB.TEXT_NO_SCALE)
                 for i in ('ref1', 'ref5', 'r1', 'r24')] + [PV.TEXT_STATES, PV.TEXT_NO_FACE] + \
            [PV.TEXT_RENDER_IDS.format(iid=i) for i in ('ref1', 'ref5')]
        for t in texts:
            self.assertEqual(rules.clean_text(t), t)
            self.assertEqual(rules.leak_problems(t, hidden), [], t)
            self.assertFalse(any(ch.isdigit() for ch in t.replace('ref1', '').replace('ref5', '').replace('r1', '')
                                 .replace('r24', '').replace('render()', '')), t)

    def test_scan_would_catch_a_leaf(self):
        hidden = self.secrets()
        leaf = sorted(s for s in hidden if len(s) >= 6)[0]
        self.assertNotEqual(rules.leak_problems(SB.TEXT_NO_FACE.format(iid=leaf), hidden), [])


# ---------------------------------------------------------------- the provider (authority side, a fake face)
class FakeFace:
    def __init__(self, ev='ev'):
        self.calls, self.ev, self.refusal, self.asked = [], ev, None, []

    def fit_refusal(self, fs):
        self.asked.append(fs)
        return self.refusal

    def canonical(self, doc, gen=None):
        fs = {'start': doc.face_start, 'fit': doc.face_fit, 'mix': dict(doc.face_mix), 'sum': dict(doc.face_sum),
              'gen': gen}
        self.calls.append(fs)
        return fs

    def evaluate(self, fs):
        if self.ev is None:
            return None
        W = float(sum(fs['sum'].values()))
        return types.SimpleNamespace(W=W, t_place=None, key=f'rest{W}', source=None)

    def fitter(self):
        return types.SimpleNamespace(observe_placed=lambda W, t: np.arange(13, dtype=np.float64) + W)


def state(**over):
    st = {'face_start': {}, 'face_fit': None, 'face_mix': {}, 'face_delta': {'face.adjust_jaw_width': 1.5},
          'face_ops': (), 'slots': {}, 'version': 3}
    st.update(over)
    return st


def stub_key(backend, W):
    """The face part key of FakeFace's face with summed deltas W."""
    return PV.face_key(backend, types.SimpleNamespace(key=f'rest{float(W)}', source=None))


class Provider(unittest.TestCase):
    def setUp(self):
        self.face = FakeFace()
        self.backend = types.SimpleNamespace(face=self.face, gen={'load_face': None})
        fk = {'face_key': stub_key(self.backend, 1.5)}
        self.server = C.FakeServer({'r1': {'kind': 'render', 'version': 3, 'state': state(), 'shot': dict(fk)},
                                    'r2': {'kind': 'render', 'version': 3, 'state': state(), 'shot': dict(fk)},
                                    'r3': {'kind': 'render', 'version': 4, 'state': state(version=4),
                                           'shot': dict(fk)},
                                    'ref1': {'kind': 'reference', 'shot': {}}})
        self.server.doc = 'NOT READ'

    def call(self, ids, versions=None, defects=False):
        """f_current's value; a defect (RuntimeError) fails the test unless defects=True (then it propagates)."""
        rens = [{'id': i, 'kind': self.server.images[i]['kind'],
                 'version': (versions or {}).get(i, self.server.images[i].get('version'))} for i in ids]
        try:
            return PV.f_current(self.server, self.backend, {'refs': [{'id': 'ref1'}], 'renders': rens}, {})
        except RuntimeError as e:
            if defects:
                raise
            self.fail(f'a defect where none was expected: {e}')

    def test_reads_the_render_state(self):
        out = self.call(['r1', 'r2'])
        self.assertEqual(list(out), list(S.OBSERVED))
        self.assertEqual(out['jaw_width'], 1.5)
        self.assertEqual(out['iris_rise_menton'], 13.5)
        self.assertEqual(self.face.calls[0], {'start': {}, 'fit': None, 'mix': {},
                                              'sum': {'face.adjust_jaw_width': 1.5}, 'gen': {'load_face': None}})
        self.assertIs(PV.PROVIDERS['f_current'], PV.f_current)
        self.assertIs(MC.PROVIDERS, PV.PROVIDERS)

    def test_refusals_and_defects(self):
        with self.assertRaises(rules.AgentRefusal) as cm:
            self.call(['r1', 'r3'])
        self.assertEqual(str(cm.exception), PV.TEXT_STATES)
        with self.assertRaises(RuntimeError):
            self.call(['r1'], versions={'r1': 9}, defects=True)          # the record differs from the request
        self.server.images['r1']['state'] = None
        with self.assertRaises(RuntimeError):
            self.call(['r1'], defects=True)
        self.server.images['r1']['state'] = state()
        self.face.ev = None
        with self.assertRaises(rules.AgentRefusal) as cm:
            self.call(['r1'])
        self.assertEqual(str(cm.exception), PV.TEXT_NO_FACE)

    def test_a_reference_given_as_a_render_is_refused(self):
        """Review NIT: a fixed refusal, before any record or face is read."""
        for ids in (['ref1'], ['r1', 'ref1']):
            with self.assertRaises(rules.AgentRefusal) as cm:
                self.call(ids)                                            # a defect here fails the test
            self.assertEqual(str(cm.exception), PV.TEXT_RENDER_IDS.format(iid='ref1'))
        self.assertEqual(self.face.calls, [])

    def fit_ok(self, ids, versions=None):
        rens = [{'id': i, 'kind': self.server.images[i]['kind'],
                 'version': (versions or {}).get(i, self.server.images[i].get('version'))} for i in ids]
        return PV.fit_ok(self.server, self.backend, {'refs': [{'id': 'ref1'}], 'renders': rens}, {})

    def test_fit_ok_asks_the_authority_on_the_render_state(self):
        """Option 1: True only when the render's document has a face_start (the proto server refuses a fit
        without one) and backend.face.fit_refusal of its canonical state is None. The render's state is read, never
        the live document."""
        self.assertIs(PV.PROVIDERS['fit_ok'], PV.fit_ok)
        self.assertIs(self.fit_ok(['r1', 'r2']), True)
        self.assertEqual(self.face.asked, [{'start': {}, 'fit': None, 'mix': {},
                                            'sum': {'face.adjust_jaw_width': 1.5}, 'gen': {'load_face': None}}])
        self.face.refusal = 'refused'
        self.assertIs(self.fit_ok(['r1']), False)
        self.face.refusal = None
        self.server.images['r1']['state'] = state(face_start=None)
        self.assertIs(self.fit_ok(['r1']), False)
        self.assertEqual(len(self.face.asked), 2)                         # no face_start: the authority is not asked

    def test_fit_ok_makes_the_render_checks(self):
        with self.assertRaises(rules.AgentRefusal) as cm:
            self.fit_ok(['r1', 'ref1'])
        self.assertEqual(str(cm.exception), PV.TEXT_RENDER_IDS.format(iid='ref1'))
        with self.assertRaises(rules.AgentRefusal) as cm:
            self.fit_ok(['r1', 'r3'])
        self.assertEqual(str(cm.exception), PV.TEXT_STATES)
        with self.assertRaises(RuntimeError):
            self.fit_ok(['r1'], versions={'r1': 9})
        self.server.images['r1']['state'] = None
        with self.assertRaises(RuntimeError):
            self.fit_ok(['r1'])
        self.assertEqual(self.face.asked, [])

    def test_the_render_must_show_the_evaluated_face(self):
        """Review NIT: each render's face_key is the face part key of the face evaluated now; a render of another
        face (a face re-loaded after it, generator mode), or a record without the key, is a defect."""
        self.assertEqual(self.call(['r1', 'r2'])['jaw_width'], 1.5)
        for bad in ({'face_key': stub_key(self.backend, 2.5)}, {'face_key': None}, {}, None):
            self.server.images['r2']['shot'] = bad
            with self.assertRaises(RuntimeError, msg=bad):
                self.call(['r1', 'r2'], defects=True)
        self.server.images['r2']['shot'] = {'face_key': stub_key(self.backend, 1.5)}
        self.backend.template = {'id': 'topo:other'}                   # the key names the template too
        with self.assertRaises(RuntimeError):
            self.call(['r1'], defects=True)


# ---------------------------------------------------------------- through the authority (proto Server + backend)
import backend as B  # noqa: E402
import server as PS  # noqa: E402


class StubFace(FakeFace):
    placed_mix = unplaced_mix = v1_starts = False

    def presets(self):
        raise OSError('no face data in this test')


class Authority(unittest.TestCase):
    """The real spec and body (registry.BODIES) on an in-process Dispatcher, the real provider on a stub face; the
    detections come through Ctx (no detector in this interpreter). The printed text is proto's measure_text, and
    R2h-a's oracle parser reads all 10 feature rows from it."""

    def setUp(self):
        tag = self.id().rsplit('.', 1)[-1]
        self.files = {k: C.write_png(f'{tag}_{k}.png', 384, 512) for k in ('ref1', 'r1')}
        rec = shot(0.2)
        self.backend = B.BlenderBackend(worker=None, face=StubFace(),
                                        refs=[{'image_id': 'ref1', 'view': 'front', 'size': [384, 512],
                                               'file': self.files['ref1'], 'shot': rec}],
                                        template={'kind': 'topo', 'face': 'x', 'id': 'topo:x'})
        self.server = PS.Server(self.backend, budget=24)
        self.backend.bind(self.server)
        self.dets = {}
        self._orig = SV.Ctx.det, SV.Ctx.rgb
        dets = self.dets
        SV.Ctx.det = lambda ctx, img: dets[img.id]
        SV.Ctx.rgb = lambda ctx, img: np.zeros((img.size[1], img.size[0], 3), np.uint8)
        d = SV.Dispatcher()
        self.client = MC.MeasureClient(starter=lambda: MC.LocalTransport(d), details=self.backend.details,
                                       infra_faults=self.backend.infra_faults, backend=self.backend)
        self.server.images['r1'] = {'image_id': 'r1', 'kind': 'render', 'tier': 'P1', 'view': 'match:ref1',
                                    'version': self.server.version, 'size': [384, 512], 'file': self.files['r1'],
                                    'shot': shot(0.2, face_key=stub_key(self.backend, 0.0)),
                                    'state': self.server._state()}

    def tearDown(self):
        SV.Ctx.det, SV.Ctx.rgb = self._orig
        self.client.close()
        self.backend.close()

    @needs_frozen
    @needs_lfm3
    def test_served_text_has_every_feature_row(self):
        self.dets.update({'ref1': det(face_pts(12, 1.02)), 'r1': det(face_pts(12))})
        out = self.client.measure(NAME, {'refs': ['ref1'], 'renders': ['r1']}, self.server)
        self.assertEqual(out['kind'], 'shape')
        text = PS.measure_text('compare_shape ref1 vs r1', out['value'])
        sys.path.insert(0, PRIM)
        try:
            import r2.oracle_r2 as O
        finally:
            sys.path.remove(PRIM)
        self.assertEqual(O.printed_features(text), tuple(registry.SHAPE_FEATURES))
        self.assertEqual(O.feature_rows(text), (O.FACE_FEATURES, []))
        self.assertEqual(O.FACE_FEATURES, tuple(registry.SHAPE_FEATURES))
        self.assertNotIn('fit_args', out['value'])               # no face_start in this document: the table form
        self.assertIn('numbers: target_mm se_mm current_mm form', text.split('\n')[0])
        rows = {ln.split(':')[0]: ln.split(':', 1)[1].split() for ln in text.split('\n')[1:] if ':' in ln}
        for f in registry.SHAPE_FEATURES:
            self.assertEqual(len(rows[f]), 4, f)
        self.assertEqual(out['value']['jaw_width']['current_mm'], 0.0)   # the stub face: arange(13) + sum of deltas
        self.assertEqual(out['value']['eye_spacing']['current_mm'], 4.0)

    @needs_frozen
    def test_fit_args_follow_the_render_face(self):
        """Option 1 through the client and service: a document without a face_start (this one; every loaded face)
        prints no fit_args row; a start face prints it; a face fit_refusal names prints none."""
        self.dets.update({'ref1': det(face_pts(17, 1.02)), 'r1': det(face_pts(17))})
        args = {'refs': ['ref1'], 'renders': ['r1']}
        self.assertIsNone(self.server.images['r1']['state']['face_start'])
        v = self.client.measure(NAME, args, self.server)['value']
        self.assertEqual(list(v), list(registry.SHAPE_FEATURES))
        self.assertNotIn('fit_args', PS.measure_text('compare_shape ref1 vs r1', v))
        self.server.images['r1']['state'] = dict(self.server._state(), face_start={})
        v = self.client.measure(NAME, args, self.server)['value']
        self.assertEqual(list(v), list(registry.SHAPE_FEATURES) + ['fit_args'])
        self.assertIn('fit_args', PS.measure_text('compare_shape ref1 vs r1', v))
        self.backend.face.refusal = B.FIT_PLACED_TEXT
        v = self.client.measure(NAME, args, self.server)['value']
        self.assertEqual(list(v), list(registry.SHAPE_FEATURES))

    @needs_frozen
    def test_refusal_reaches_the_agent_as_text(self):
        self.dets.update({'ref1': det(face_pts(13)), 'r1': det(face_pts(13), pose=TURNED)})
        with self.assertRaises(PS.Refused) as cm:
            self.client.measure(NAME, {'refs': ['ref1'], 'renders': ['r1']}, self.server)
        self.assertEqual(str(cm.exception), SB.TEXT_NOT_FRONT.format(iid='r1'))

    def test_a_reference_id_as_a_render_is_a_fixed_refusal(self):
        """Review NIT: not the generic defect text."""
        self.dets.update({'ref1': det(face_pts(15))})
        with self.assertRaises(PS.Refused) as cm:
            self.client.measure(NAME, {'refs': ['ref1'], 'renders': ['ref1']}, self.server)
        self.assertEqual(str(cm.exception), PV.TEXT_RENDER_IDS.format(iid='ref1'))


_FA = {}


# m0_common.data_ok's rule: the real face authority reads the MetaHuman library and the face-control data built on it
@needs_dir('CHARGEN_MH_LIB', B.MH_LIB, 'the MetaHuman library', ('face_model_presets.npz',))
@needs_dir('CHARGEN_E2_OUT', B.E2_OUT, 'the face-control data built from the MetaHuman library',
           ('controls_anchored.npz',))
class RealAuthority(unittest.TestCase):
    """The provider on the REAL FaceAuthority (the default one: a v2.1 placed start; worker None; D: face data read in
    place; nothing printed). face.fit_measured's reply measures the live face with the same observer, so targets equal
    to f_current's 13 values give a 'before' residual of 0.00 on every feature: the render record's state rebuilds the
    live face, deltas included. After the fit, f_current of the new state is target + after x se (face_fit in the
    state)."""

    def setUp(self):
        if 'fa' not in _FA:
            _FA['fa'] = B.FaceAuthority()
        self.b = B.BlenderBackend(worker=None, face=_FA['fa'], built=('face',),
                                  template={'kind': 'topo', 'face': 'L2_1048', 'id': 'topo:L2_1048'})
        self.s = PS.Server(self.b, budget=24)
        self.b.bind(self.s)
        self.tok = self.s.attach('test')

    def tearDown(self):
        self.b.close()

    def one(self, name, **kw):
        self.s.begin('cell', client=self.tok)
        r = self.s.handle(name, kw, client=self.tok)
        self.s.end(True)
        return r

    def live_face_key(self):
        """The face part key the worker would stamp on a render now: backend.keyed_specs()'s, not PV.face_key's."""
        return dict(self.b.keyed_specs())['face']['key']

    def f_current(self, iid, face_key=None, defects=False):
        """f_current of a render record of the live document; a defect fails the test unless defects=True."""
        self.s.images[iid] = {'image_id': iid, 'kind': 'render', 'version': self.s.version, 'state': self.s._state(),
                              'shot': {'face_key': self.live_face_key() if face_key is None else face_key}}
        try:
            return PV.f_current(self.s, self.b,
                                {'renders': [{'id': iid, 'kind': 'render', 'version': self.s.version}]}, {})
        except RuntimeError as e:
            if defects:
                raise
            self.fail(f'a defect where none was expected: {e}')

    def test_f_current_is_the_live_face(self):
        self.one('face.start_from',)
        self.one('face.adjust_jaw_width', delta_mm=1.2)
        self.one('face.adjust_nose_length', delta_mm=-0.8)
        self.assertEqual(sorted(self.s._state()['face_delta']), ['face.adjust_jaw_width', 'face.adjust_nose_length'])
        key0 = self.live_face_key()
        y = self.f_current('r1')
        self.assertEqual(list(y), list(S.OBSERVED))
        kw = {f'{f}_mm': round(y[f], 2) for f in S.OBSERVED}
        kw.update({f'{f}_se_mm': 1.0 for f in S.OBSERVED})
        rep = self.one('face.fit_measured', **kw)
        q = rep['ok']['quality']
        self.assertEqual(sorted(q), sorted(S.OBSERVED))
        for f in S.OBSERVED:
            self.assertLessEqual(abs(q[f]['before']), 0.01, f)
        self.assertGreater(max(abs(q[f]['after']) for f in S.OBSERVED), 0.0)       # the fit moved the face
        self.assertIsNotNone(self.s._state()['face_fit'])
        y2 = self.f_current('r2')
        for f in S.OBSERVED:
            self.assertAlmostEqual(y2[f], kw[f'{f}_mm'] + q[f]['after'], delta=0.011, msg=f)
        self.assertNotEqual(self.live_face_key(), key0)
        with self.assertRaises(RuntimeError):                         # a render that shows the face before the fit
            self.f_current('r3', face_key=key0, defects=True)

    def test_no_face_yet_is_a_refusal(self):
        with self.assertRaises(rules.AgentRefusal) as cm:
            self.f_current('r0')
        self.assertEqual(str(cm.exception), PV.TEXT_NO_FACE)

    def fit_ok(self, iid):
        self.s.images[iid] = {'image_id': iid, 'kind': 'render', 'version': self.s.version, 'state': self.s._state(),
                              'shot': {'face_key': self.live_face_key()}}
        return PV.fit_ok(self.s, self.b, {'renders': [{'id': iid, 'kind': 'render', 'version': self.s.version}]}, {})

    def test_fit_ok_on_a_start_face(self):
        """A start face: the fit is served, so fit_ok is True (and stays True after a fit and an edit)."""
        self.one('face.start_from',)
        self.assertIs(self.fit_ok('r1'), True)
        self.one('face.adjust_jaw_width', delta_mm=0.8)
        self.assertIs(self.fit_ok('r2'), True)


    def test_fit_ok_is_false_on_loaded_faces(self):
        """Generator mode, a loaded library face (R3a serves loaded faces only): the document has no face_start, so
        the proto server refuses face.fit_measured and fit_ok is False; f_current still reads the loaded face."""
        self.b.close()
        self.b = B.BlenderBackend(worker=None, face=_FA['fa'], mode='generator', built=('face',),
                                  template={'kind': 'topo', 'face': 'L2_1048', 'id': 'topo:L2_1048'})
        self.s = PS.Server(self.b, budget=24)
        self.b.bind(self.s)
        self.tok = self.s.attach('test')
        fit = dict({f'{f}_mm': 50.0 for f in registry.SHAPE_FEATURES},
                   **{f'{f}_se_mm': 1.0 for f in registry.SHAPE_FEATURES})
        for fid, lib in (('L2_0016', 'identity_v21'), ('L2_0887', 'identity_v1')):    # placed; unplaced, labelled
            self.b.load_face(fid, lib)
            self.assertEqual(list(self.f_current(f'r_{lib}')), list(S.OBSERVED), lib)
            self.assertIs(self.fit_ok(f'f_{lib}'), False, lib)
            self.assertIn('error', self.one('face.fit_measured', **fit), lib)   # the proto refuses it, as fit_ok says

    def test_an_r3a_face_prints_the_table_form_the_oracle_reads(self):
        """End to end (R2h-a's table reader): an R3a-style face (generator mode, a loaded identity_v21 face:
        face.fit_measured is refused) through the real provider and FaceAuthority, MeasureClient and the in-process
        service prints no fit_args row; proto measure_text prints the table form; the committed
        oracle_r2.feature_rows reads all 10 features from it, with no problem. A start face (the fit served) prints the
        key=value form, which it reads too."""
        self.b.close()
        tag = self.id().rsplit('.', 1)[-1]
        files = {k: C.write_png(f'{tag}_{k}.png', 384, 512) for k in ('ref1', 'r1', 'r2')}
        self.b = B.BlenderBackend(worker=None, face=_FA['fa'], mode='generator', built=('face',),
                                  refs=[{'image_id': 'ref1', 'view': 'front', 'size': [384, 512],
                                         'file': files['ref1'], 'shot': shot(0.2)}],
                                  template={'kind': 'topo', 'face': 'L2_1048', 'id': 'topo:L2_1048'})
        self.s = PS.Server(self.b, budget=24)
        self.b.bind(self.s)
        self.tok = self.s.attach('test')
        dets = {'ref1': det(face_pts(12, 1.02)), 'r1': det(face_pts(12)), 'r2': det(face_pts(12))}
        orig = SV.Ctx.det, SV.Ctx.rgb
        SV.Ctx.det = lambda ctx, img: dets[img.id]
        SV.Ctx.rgb = lambda ctx, img: np.zeros((img.size[1], img.size[0], 3), np.uint8)
        d = SV.Dispatcher()
        client = MC.MeasureClient(starter=lambda: MC.LocalTransport(d), details=self.b.details,
                                  infra_faults=self.b.infra_faults, backend=self.b)
        sys.path.insert(0, PRIM)
        try:
            import r2.oracle_r2 as O
        finally:
            sys.path.remove(PRIM)

        def text_of(iid):
            self.s.images[iid] = {'image_id': iid, 'kind': 'render', 'tier': 'P1', 'view': 'match:ref1',
                                  'version': self.s.version, 'size': [384, 512], 'file': files[iid],
                                  'shot': shot(0.2, face_key=self.live_face_key()), 'state': self.s._state()}
            v = client.measure(NAME, {'refs': ['ref1'], 'renders': [iid]}, self.s)['value']
            return v, PS.measure_text(f'compare_shape ref1 vs {iid}', v)
        try:
            self.b.load_face('L2_0016', 'identity_v21')
            v, text = text_of('r1')
            self.assertEqual(list(v), list(registry.SHAPE_FEATURES))                      # no fit_args row
            self.assertIn('numbers: target_mm se_mm current_mm form', text.split('\n')[0])
            self.assertNotIn('target_mm=', text)
            got, probs = O.feature_rows(text)
            self.assertEqual((got, probs), (O.FACE_FEATURES, []))
            self.assertEqual(len(got), 10)
            self.assertEqual(O.FACE_FEATURES, tuple(registry.SHAPE_FEATURES))
            self.assertIn('error', self.one('face.fit_measured', **{f'{a}': 1.0 for a in registry.SHAPE_FIT_ARGS}))
            self.one('face.start_from',)                            # a start face: the fit served
            v, text = text_of('r2')
            self.assertIn('fit_args', v)
            self.assertIn('jaw_width: target_mm=', text)
            self.assertEqual(O.feature_rows(text), (O.FACE_FEATURES, []))
        finally:
            SV.Ctx.det, SV.Ctx.rgb = orig
            client.close()


if __name__ == '__main__':
    unittest.main()
