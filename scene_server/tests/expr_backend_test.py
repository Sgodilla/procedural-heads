"""Expressions, the authority side on a fake scene worker: no Blender, no basis on disk.

    cd procedural-heads && nice -n 19 <the lfm3-probe venv>/bin/python -I -B scene_server/tests/expr_backend_test.py

  NotBuilt   a server without 'expr' refuses every cg.expr call with api.json v3.3's words, and its renders carry no pose
  Calls      with 'expr' built: the four dials and reset reply None; set_control and turn_head stay refused; a name the
             basis has no rows for ('talk'), an intensity above 1.0 and a table name outside api.json are refused
  Render     a render of a posed document sends the posed positions as one blob (rest-sized, its sha256 in the payload)
             with the canonical pose and its key; the record carries the pose; after expr.reset nothing is sent;
             render(expression=...) stays refused
  Replay     a replayed shot record renders under ITS pose (a posed record on a neutral document, a neutral record on
             a posed document), once; a posed record is refused where 'expr' is not built
The basis is a stand-in (posed = rest + a number from the pose): exprlib's own arithmetic is expr_pure_test's.
"""
import copy
import hashlib
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.append(_ROOT)                 # testneeds, when the file is run directly

from m0_common import B, S, Driver  # noqa: E402
import m1_camera_common as MC  # noqa: E402
import numpy as np  # noqa: E402
from exprlib import basis as XB  # noqa: E402
from testneeds import needs_file  # noqa: E402

# Every render checks its views against the held-out camera band, which the server reads from the band's
# registration. Without that file every view is refused (fail closed), so the tests that render need it.
needs_band = needs_file('design/primitives/serverlib/data/h3_reserve_registration.json',
                        'the registration of the held-out view band')

MC.StubEval.W = None                       # the stub face has no group weights; the stand-in basis reads none


class StubBasis:
    meta = {'jaw_mm': 32.0}

    def __init__(self):
        self.asked = []

    def posed(self, W, rest, pose):
        self.asked.append(copy.deepcopy(pose))
        k = pose['strength'] + pose['jaw'] + pose['blink'] + pose['gaze_yaw_deg'] / 100.0
        return np.ascontiguousarray(np.asarray(rest, np.float32) + np.float32(k), '<f4')

    def masks(self, pose):                 # the rig's skin weights of the pose (prim/skin_anim), a stand-in
        return {'wm1.head_wm1_jawOpen_msk': round(pose['jaw'], 4)} if pose['jaw'] else {}


class PoseWorker(MC.RenderWorker):
    """RenderWorker whose records carry the pose it was sent, as worker.op_render writes it."""

    def call(self, op, blobs=(), timeout=None, **kw):
        out = super().call(op, blobs=blobs, timeout=timeout, **kw)
        if op == 'render':
            self.calls[-1] = (op, kw, [bytes(b) for b in blobs])
            p = kw.get('pose')
            for f in out['files']:
                if p is not None:                      # as the worker: no key on a neutral frame's record
                    f['shot']['expression'] = {'key': p['key'], 'pose': copy.deepcopy(p['pose'])}
        return out


def server(mode='agent', built=('face', 'camera', 'expr')):
    w = PoseWorker()
    b = B.BlenderBackend(worker=w, face=MC.face(), built=built, mode=mode,
                         template={'kind': 'topo', 'face': 'L2_1048', 'id': 'topo:L2_1048'})
    b._expr_basis = StubBasis()
    s = S.Server(b, budget=40)
    b.bind(s)
    MC.no_file_check(b)
    d = Driver(s)
    d.cell([('face.start_from', {})])
    return s, b, w, d


def render(s, d, w, view='front'):
    r, _ = d.cell([('render', {'views': [view], 'tier': 'P0'})])
    assert 'ok' in r[0], r
    op, kw, blobs = w.calls[-1]
    assert op == 'render'
    return s.images[r[0]['ok'][0]['image_id']]['shot'], kw, blobs


class NotBuilt(unittest.TestCase):
    @needs_band
    def test_refused_with_v33_text(self):
        s, b, w, d = server(built=('face', 'camera'))
        for call in (('expr.set_preset', {'name': 'smile'}), ('expr.blink', {'amount': 0.5}), ('expr.reset', {})):
            r, _ = d.cell([call])
            self.assertEqual(r[0].get('error'), B.not_built_text(), call)
        shot, kw, blobs = render(s, d, w)
        self.assertNotIn('pose', kw)
        self.assertEqual(blobs, [])


@needs_band
class Calls(unittest.TestCase):
    def test_dials_reply_none(self):
        s, b, w, d = server()
        r, _ = d.cell([('expr.set_preset', {'name': 'smile', 'intensity': 0.5}), ('expr.blink', {'amount': 0.2}),
                       ('expr.open_jaw', {'mm': 8.0}), ('expr.set_gaze', {'yaw_deg': 10.0, 'pitch_deg': -5.0}),
                       ('expr.reset', {})])
        self.assertEqual([x.get('ok', 'missing') for x in r], [None] * 5, r)
        r, _ = d.cell([('expr.set_preset', {'name': 'laugh', 'intensity': 0.6})])    # a table name outside api.json
        self.assertEqual(r[0].get('ok', 'missing'), None, r)
        shot, kw, blobs = render(s, d, w)
        self.assertEqual((kw['pose']['pose']['name'], kw['pose']['pose']['strength']), ('laugh', 0.6))

    def test_the_agents_name_is_the_same_dial(self):
        s, b, w, d = server()                               # cg.expr.set: the call an agent writes (R-1: no api name)
        r, _ = d.cell([('expr.set', {'name': 'sad', 'intensity': 0.4})])
        self.assertEqual(r[0].get('ok', 'missing'), None, r)
        shot, kw, blobs = render(s, d, w)
        self.assertEqual((kw['pose']['pose']['name'], kw['pose']['pose']['strength']), ('sad', 0.4))
        d.cell([('expr.set_preset', {'name': 'smile', 'intensity': 0.5})])        # the later call wins, either way
        self.assertEqual([k[0] for k in s.doc.slots if k[0].startswith('expr.')], ['expr.set_preset'])
        d.cell([('expr.set', {'name': 'frown', 'intensity': 0.3})])
        self.assertEqual([k[0] for k in s.doc.slots if k[0].startswith('expr.')], ['expr.set'])
        shot, kw, blobs = render(s, d, w)
        self.assertEqual((kw['pose']['pose']['name'], kw['pose']['pose']['strength']), ('frown', 0.3))
        r, _ = d.cell([('expr.set', {'name': 'open_smile'})])                     # an api-only name: not this call's
        self.assertIn('error', r[0], r)
        d.cell([('expr.set', {'name': 'smile', 'intensity': 1.2})])               # past the range: clamped, as any dial
        shot, kw, blobs = render(s, d, w)
        self.assertEqual((kw['pose']['pose']['name'], kw['pose']['pose']['strength']), ('smile', 1.0))
        d.cell([('expr.reset', {})])
        self.assertEqual([k for k in s.doc.slots if k[0].startswith('expr.')], [])

    def test_unbuilt_calls_and_values_refused(self):
        s, b, w, d = server()
        r, _ = d.cell([('expr.turn_head', {'yaw_deg': 10.0})])
        self.assertEqual(r[0].get('error'), B.not_built_text())
        r, _ = d.cell([('expr.set_control', {'name': 'CTRL_expressions_jawOpen', 'value': 0.5})])
        self.assertIn('error', r[0])                       # the proto server's catalogue check or the v3.3 text
        for call, word in ((('expr.set_preset', {'name': 'talk'}), 'not built'),
                           (('expr.set_preset', {'name': 'smile', 'intensity': 1.2}), 'end at 1.0')):
            r, _ = d.cell([call])
            self.assertIn(word, r[0].get('error', ''), (call, r))
        shot, kw, blobs = render(s, d, w)                  # nothing of the refused calls stays in the document
        self.assertNotIn('pose', kw)


class Render(unittest.TestCase):
    @needs_band
    def test_a_posed_render_sends_the_positions(self):
        s, b, w, d = server()
        d.cell([('expr.set_preset', {'name': 'open_smile', 'intensity': 0.5}), ('expr.open_jaw', {'mm': 16.0})])
        shot, kw, blobs = render(s, d, w)
        want = XB.pose_of({'name': 'smile_teeth', 'strength': 0.5, 'jaw': 0.5})
        self.assertEqual(kw['pose']['pose'], want)
        self.assertEqual(kw['pose']['key'], XB.pose_key(want))
        self.assertEqual((kw['pose']['blob'], len(blobs)), (0, 1))
        self.assertEqual(len(blobs[0]), b.live.rest.size * 4)
        self.assertEqual(kw['pose']['sha256'], hashlib.sha256(blobs[0]).hexdigest())
        self.assertEqual(kw['pose']['wm'], {'wm1.head_wm1_jawOpen_msk': 0.5})      # the skin weights ride along
        self.assertNotIn('mouth', kw['pose'])                                      # the worker's own mouth values
        self.assertEqual(blobs[0], (np.asarray(b.live.rest, np.float32) + np.float32(1.0)).astype('<f4').tobytes())
        self.assertEqual(shot['expression']['pose'], want)
        d.cell([('expr.reset', {})])
        shot, kw, blobs = render(s, d, w)
        self.assertNotIn('pose', kw)
        self.assertNotIn('expression', shot)

    def test_the_render_argument_stays_refused(self):
        s, b, w, d = server()
        r, _ = d.cell([('render', {'views': ['front'], 'tier': 'P0', 'expression': 'smile'})])
        self.assertEqual(r[0].get('error'), B.not_built_text())


@needs_band
class Replay(unittest.TestCase):
    def test_a_record_replays_its_own_pose(self):
        s, b, w, d = server(mode='generator')
        d.cell([('expr.set_preset', {'name': 'sad', 'intensity': 0.7})])
        posed_rec, kw, _ = render(s, d, w, 'left34')
        pose = kw['pose']['pose']
        d.cell([('expr.reset', {})])
        neutral_rec, kw, _ = render(s, d, w, 'left34')
        self.assertNotIn('pose', kw)
        # a posed record on the now neutral document
        self.assertEqual(b.replay_shot(posed_rec), {'ok': True, 'view': 'left34'})
        got, kw, _ = render(s, d, w, 'left34')
        self.assertTrue(got['replayed'])
        self.assertEqual(kw['pose']['pose'], pose)
        got, kw, _ = render(s, d, w, 'left34')             # one render only
        self.assertNotIn('pose', kw)
        # a neutral record on a posed document
        d.cell([('expr.blink', {'amount': 1.0})])
        self.assertEqual(b.replay_shot(neutral_rec), {'ok': True, 'view': 'left34'})
        got, kw, _ = render(s, d, w, 'left34')
        self.assertNotIn('pose', kw)
        got, kw, _ = render(s, d, w, 'left34')             # then the document's own pose again
        self.assertEqual(kw['pose']['pose'], XB.pose_of({'blink': 1.0}))

    def test_a_posed_record_is_refused_without_expr(self):
        s, b, w, d = server(mode='generator')
        d.cell([('expr.set_preset', {'name': 'angry'})])
        rec, _, _ = render(s, d, w, 'left34')
        s2, b2, w2, d2 = server(mode='generator', built=('face', 'camera'))
        with self.assertRaises(S.Refused) as cm:
            b2.replay_shot(rec)
        self.assertIn('has an expression', str(cm.exception))
        self.assertIsNone(b2.replay)



class ShapeMeasure(unittest.TestCase):
    def test_compare_shape_refuses_a_posed_image(self):
        from measure import rules as MR
        pose = {'key': 'k', 'pose': XB.pose_of({'name': 'smile', 'strength': 0.5})}
        spec = {'name': 'compare_shape'}
        self.assertIsNone(MR.expression_problem(spec, {'id': 'r3', 'kind': 'render', 'shot': {'view': 'front'}}))
        t = MR.expression_problem(spec, {'id': 'r3', 'kind': 'render', 'shot': {'expression': pose}})
        self.assertIn('cg.expr.reset()', t)
        self.assertNotIn('0.5', t)
        # Round A: a reference's record is never asked (a real photo has none); the body reads the picture
        self.assertIsNone(MR.expression_problem(spec, {'id': 'ref2', 'kind': 'reference', 'shot': {'expression': pose}}))
        for name in ('compare_colour', 'skin_colour', 'light'):          # colour and light measures do not care
            self.assertIsNone(MR.expression_problem({'name': name}, {'id': 'r3', 'kind': 'render',
                                                                      'shot': {'expression': pose}}))

    def test_the_model_is_told_which_rows_a_posed_reference_does_not_give(self):
        """Round A: the proto prints the four shown rows as before; when the photo's own pose took them away it says
        'no row', which rows and why (the service's pose row, read from the picture), and never a hidden row."""
        import server as PS
        row = {'target_mm': 12.5, 'se_mm': 0.8, 'current_mm': 11.0, 'form': 'pair'}
        full = {f: dict(row) for f in ('jaw_width', 'chin_height', 'philtrum_length', 'nose_length', 'eye_spacing',
                                       'eye_width', 'eye_height', 'upper_lip_height', 'lower_lip_height', 'brow_height')}
        head = 'compare_shape ref1 vs r1'
        t = PS.shape_text(head, full)
        self.assertEqual(t, PS.measure_text(head, {f: full[f] for f in PS.SHAPE_SHOWN}) + '\n' + PS.SHAPE_STEP_LINE)
        lids = dict({f: v for f, v in full.items() if f not in ('eye_height', 'brow_height')},
                    pose={'lips_apart': False, 'smile': False, 'lids': True})
        self.assertEqual(PS.shape_text(head, lids), t)            # the hidden rows are not the model's business
        posed = dict({f: full[f] for f in ('jaw_width', 'eye_spacing', 'eye_width')},
                     pose={'lips_apart': True, 'smile': True, 'lids': False})
        t = PS.shape_text(head, posed)
        self.assertEqual(t.split('\n')[0], head + ': no row')
        self.assertIn('the lips are apart, the lips are stretched', t)
        self.assertIn('chin_height, philtrum_length, upper_lip_height, lower_lip_height', t)
        for hidden in ('jaw_width', 'eye_width', 'target_mm', '12.5', 'lids'):
            self.assertNotIn(hidden, t)
        from measure import expr_signal as XS
        self.assertEqual(set(XS.MOUTH), set(PS.SHAPE_SHOWN))       # a mouth signal takes all four shown rows or none
        self.assertEqual(set(PS.SHAPE_POSE_WORDS), set(XS.FLAGS))


if __name__ == '__main__':
    unittest.main(verbosity=1)
