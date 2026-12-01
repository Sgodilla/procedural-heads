"""Sim2 parity with the real server after E7 (post-E7 queue item e and the v3.4 Sim2 items; WP1 rulings notes 3 and 5):
shape-and-definition parity (gate G1). Sim2 answers the agent with the real server's reply shapes: the same keys and
order, types, rounding, text and definitions, and nothing of its hidden truth (NoLeak). Its numbers are its own world's
and do not mean what the real server's mean: on Sim2 the fit helps on about 95-99 % of worlds and moved_mm_p95 and the
quality drop track the true gain (r about 0.5-0.6), while on the real server the fit helped on 83 of 120 exact and 57
of 120 noisy targets and no reply number predicted the gain (|r| <= 0.15); Sim2's moved_mm_p95 is another statistic on
another scale, and Sim2 never refuses a fitted face (make_example.py's block comment; Sim2Gaps pins the differences).
So Sim2 fit replies serve dry runs and R1 pre-checks only, never training data (R2_RULINGS C7 and C8; G29, not built
yet, is to refuse Sim2-world records by record_meta's 'world'), and a pre-check may use them for shape, flow and
tool-use mechanics only (for example, whether the agent re-measures after a fit): no pre-check metric or decision may
depend on Sim2's fit numbers (the coordinator's ruling on R1-1).

  FitReplySim2    face.fit_measured's reply on Sim2 is {ok, moved_mm_p95, quality, cleared_deltas, text}, keys in that
                  order, moved_mm_p95 and the quality values floats at 2 decimals (never -0.0), cleared_deltas an int,
                  the text an exactly rebuilt string, and "before" the face of the document before THIS call (rulings
                  note 5 item 1: fit A then A + 0.5 mm; fit A then fit B; deltas then fit; a mix, deltas, then a fit,
                  which keeps the mix and counts only the deltas; an undo before a fit; the same fit twice; a 0.0 mm
                  target), each against a recompute written here (numpy's percentile, % formatting) from Sim2's face
                  of the pre-call document; only the fit replies; the replay still matches
  FitReplyForms   the code form gets the dict (a cell prints r["text"]); the XML form prints the text first, then the
                  proto's cleared-deltas note; importing make_example, a fit and a refused mix open no model or D: file
                  and import no numpy
  FitReplyMath    fit_reply.percentile equals np.percentile bit for bit, at numpy's t = 0.5 switch too; round2 and the
                  text format
  NoLeak          the same calls give byte-identical replies (dict and XML text) in worlds that differ in seed,
                  age, light, form, look and rules: no target, bias or noise draw reaches the reply
  Sim2Gaps        the known differences from the real server, pinned so that a calibration or a drift fails here
                  (rulings on R1-2 and R1-11: no calibration and no Sim2 fit refusal for now): moved_mm_p95 is the p95
                  of Sim2's 39 modelled value changes, the 3rd largest plus a tenth of its gap to the 2nd (0.00 for a
                  one-target refit while that feature moved, a tenth of the smaller change for a two-target one);
                  a fit with every target at a range end is
                  served under both rule sets, with Sim2's own d2 warning; the docs keep Sim2 fit replies to dry runs
                  and R1 pre-checks and pre-checks to their mechanics (ruling 3a)
  RulesAndMeta    sim2_post_e7() makes the post-E7 worlds (v3.4) and takes no rules argument; record_meta() names the
                  world 'sim2', the rules and the reply version (the literal 'fit_reply_v2', pinned to a fingerprint
                  of the reply's keys, features and text; v2: P13's iris marker) for a record's metadata (the
                  coordinator's ruling on R1-4):
                  a copy each time, changing nothing; the reply keeps the real keys and equals the recompute, and no
                  reply, note, XML text or export holds the metadata, nor does the exporter's training view of a
                  record that carries it in 'meta'; the agent cannot call it; the test sims and Sim v1 name no world
  CrossBackend    (only when scene_server/ is beside design/; a subprocess imports scene_server/backend.py read-only)
                  proto/fit_reply.py and backend.py's FaceAuthority.fit_report give byte-identical replies on 62 stubbed
                  cases (partial targets, missing and zero SEs, 0.0 and -0.0 targets, x.xx5 and -0.004 residuals, 1 to
                  24,049 moved head points); the OBSERVED lists and the mix_region text equal the real server's;
                  backend.py defines no prim_reply, so the proto's reply hook never answers for the real server (bind()
                  answers there)
  V34Rules        Sim2(rules='v3.4') (SPEC v3.4 Y-4, Y-8): mix_region is refused with api.json's text on a started face
                  (dict, code and XML forms), share 0 and reset_region stay no-ops, a mix before any start is accepted
                  and cleared by start_from; compare_shape takes the pair form only; chin_height and jaw_width print a
                  reading only; X1's random call sequences on v3.4 worlds have no mismatch and never leave a mix on a
                  started face. The default rules stay E7's (v3.3, plus the post-E7 fit reply), which test_sim2.py
                  checks unchanged.
Temp files: the suite's session base (CHARGEN_SESSION_BASE), as every proto test."""
import ast
import json
import math
import os
import random
import re
import subprocess
import sys
import unittest

from common import HERE, PROTO, Local, S, SandboxCase, TestSim, snapshot

import make_example as ME
import test_sim2 as T          # X1's helpers (run_x1, rebuilt, answers): a module import binds none of its tests here

ROOT = os.path.dirname(os.path.dirname(HERE))             # the repository: scene_server/ sits beside design/
SCENE = os.path.join(ROOT, 'scene_server')
OBS13 = ['jaw_width', 'chin_height', 'philtrum_length', 'nose_length', 'eye_spacing', 'eye_width', 'eye_height',
         'upper_lip_height', 'lower_lip_height', 'brow_height', 'iris_spacing', 'iris_drop_nasion', 'iris_rise_menton']
KEYS = ['ok', 'moved_mm_p95', 'quality', 'cleared_deltas', 'text']
MIX_CANON = ('face.mix_region is pending its region-relative redesign: absolute placement can move the eyes 26 mm off '
             'the nasion (SPEC v3.4)')
CLEARED_NOTE = ('face.fit_measured: cleared {} face deltas (the fit replaces them; mixes stay; cg.doc.undo(cells=1) '
                'brings them back)')


def _fixed():
    """Fit arguments that need no render: targets at fixed pool z-scores of Sim2's prior, fixed SEs."""
    out = {}
    for i, f in enumerate(OBS13):
        mu, sd = ME.SIM2_POOL[f]
        out[f'{f}_mm'] = round(mu + sd * (0.6, -0.4, 0.9)[i % 3], 2)
    for i, f in enumerate(OBS13):
        out[f'{f}_se_mm'] = round(0.4 + 0.15 * i, 2)
    return out


FIXED = _fixed()


def world(seed=5, budget=400, **kw):
    return S.Server(ME.Sim2(seed=seed, **kw), budget=budget)


def ok(r):
    if 'error' in r:
        raise AssertionError(r['error'])
    return r['ok']


def r2(v):
    return round(float(v), 2) + 0.0


def expected(pre, post, cleared):
    """The fit reply recomputed here, apart from proto/fit_reply.py: Sim2's face (sim2_face) of the document before
    the call and of the document after it, numpy's percentile over the 39 modelled features, % formatting."""
    import numpy as np
    f0, f1 = ME.sim2_face(pre), ME.sim2_face(post)
    fit = post.face_fit
    tg = {f: float(fit[f + '_mm']) for f in OBS13 if fit.get(f + '_mm') is not None}
    se = {f: float(fit.get(f + '_se_mm') or 1.0) for f in tg}
    q = {f: {'before': r2((f0[f] - tg[f]) / se[f]), 'after': r2((f1[f] - tg[f]) / se[f])} for f in tg}
    moved = r2(np.percentile(np.array([abs(f1[x] - f0[x]) for x in f0], np.float64), 95))
    text = ('face.fit_measured: the head moved %.2f mm (p95) from the face before this call; cleared %d face deltas; '
            'residual (face - target) / se, before -> after: ' % (moved, cleared)
            + ', '.join('%s %+.2f -> %+.2f' % (f, v['before'], v['after']) for f, v in q.items()))
    return {'ok': True, 'moved_mm_p95': moved, 'quality': q, 'cleared_deltas': cleared, 'text': text}


def start(L):
    ok(L.one('face.start_from'))


def shape_args(L):
    """compare_shape's fit arguments from two P2 views, as the agent gets them."""
    ids = [x['image_id'] for x in ok(L.one('render', views=['match:ref1', 'match:ref3'], tier='P2'))]
    return ok(L.one('measure.compare_shape', refs=['ref1', 'ref3'], renders=ids))['value']['fit_args']


def shifted(fa, d):
    return {k: (round(v + d, 2) if k.endswith('_mm') and not k.endswith('_se_mm') else v) for k, v in fa.items()}


def differs(a, b, tol=0.05):
    """True if two replies differ by more than tol in moved_mm_p95 or in some feature's before."""
    return abs(a['moved_mm_p95'] - b['moved_mm_p95']) > tol or \
        any(abs(a['quality'][f]['before'] - b['quality'][f]['before']) > tol for f in a['quality'])


# ------------------------------------------------------------------------------------------------- the fit reply
class FitReplySim2(unittest.TestCase):
    def assert_shape(self, r, kw):
        self.assertEqual(list(r), KEYS)
        self.assertIs(r['ok'], True)
        self.assertIs(type(r['cleared_deltas']), int)
        self.assertEqual(list(r['quality']), [f for f in OBS13 if kw.get(f + '_mm') is not None])
        nums = [r['moved_mm_p95']]
        for q in r['quality'].values():
            self.assertEqual(list(q), ['before', 'after'])
            nums += [q['before'], q['after']]
        for v in nums:
            self.assertIs(type(v), float)
            self.assertEqual(v, round(v, 2))
            self.assertEqual(math.copysign(1.0, v), 1.0 if v >= 0 else -1.0)      # never -0.0
        self.assertGreaterEqual(r['moved_mm_p95'], 0.0)
        text = ('face.fit_measured: the head moved %.2f mm (p95) from the face before this call; cleared %d face '
                'deltas; residual (face - target) / se, before -> after: ' % (r['moved_mm_p95'], r['cleared_deltas'])
                + ', '.join('%s %+.2f -> %+.2f' % (f, q['before'], q['after']) for f, q in r['quality'].items()))
        self.assertEqual(r['text'], text)

    def test_reply_shape_rounding_and_text(self):
        srv = world(5)
        L = Local(srv)
        start(L)
        fa = shape_args(L)
        pre = srv.doc
        r = ok(L.one('face.fit_measured', **fa))
        self.assert_shape(r, fa)
        self.assertEqual(r, expected(pre, srv.doc, 0))
        self.assertGreater(r['moved_mm_p95'], 0.0)

    def test_rounding_pins_minus_zero(self):
        """Residuals of -0.004 round to 0.00, never -0.00 (rulings note 5 item 4: 2-decimal rounding is pinned)."""
        srv = world(5)
        L = Local(srv)
        start(L)
        kw = {f'{f}_mm': ME.SIM2_POOL[f][0] + 0.004 for f in OBS13}
        kw.update({f'{f}_se_mm': 1.0 for f in OBS13})
        r = ok(L.one('face.fit_measured', **kw))
        self.assert_shape(r, kw)
        vals = [v for q in r['quality'].values() for v in (q['before'], q['after'])]
        self.assertEqual(vals, [0.0] * 26)
        self.assertNotIn('-0.00', r['text'])

    def test_fit_then_fit_plus_half_mm(self):
        srv = world(5)
        L = Local(srv)
        start(L)
        d_start = srv.doc
        fa = shape_args(L)
        ok(L.one('face.fit_measured', **fa))
        pre = srv.doc
        r = ok(L.one('face.fit_measured', **shifted(fa, 0.5)))
        self.assertEqual(r, expected(pre, srv.doc, 0))
        self.assertGreater(r['moved_mm_p95'], 0.0)
        self.assertTrue(differs(r, expected(d_start, srv.doc, 0)), r)      # not measured from the start face

    def test_fit_then_another_fit(self):
        srv = world(6)
        L = Local(srv)
        start(L)
        d_start = srv.doc
        fa = shape_args(L)
        ok(L.one('face.fit_measured', **fa))
        pre = srv.doc
        r = ok(L.one('face.fit_measured', **FIXED))
        self.assertEqual(r, expected(pre, srv.doc, 0))
        self.assertTrue(differs(r, expected(d_start, srv.doc, 0)), r)

    def test_deltas_then_fit(self):
        """Three delta calls on two features, one outside the 13 and one that moves an iris measure: cleared 3, and
        before is the face with the deltas."""
        srv = world(7)
        L = Local(srv)
        start(L)
        d_start = srv.doc
        fa = shape_args(L)
        replies, end = L.cell([('face.adjust_forehead_height', {'delta_mm': 1.0}),
                               ('face.adjust_eye_spread', {'delta_mm': 0.5}),
                               ('face.adjust_forehead_height', {'delta_mm': 0.5})])
        self.assertTrue(end['ok'], end)
        pre = srv.doc
        self.assertEqual(len(pre.face_ops), 3)
        r = ok(L.one('face.fit_measured', **fa))
        self.assertEqual(r['cleared_deltas'], 3)
        self.assertEqual(r, expected(pre, srv.doc, 3))
        self.assertTrue(differs(r, expected(d_start, srv.doc, 3)), r)
        self.assertEqual(srv.doc.face_ops, ())

    def test_mix_then_deltas_then_fit(self):
        """R1-13, on E7's rules (v3.3 serves a mix on a started face): a nose mix, two delta calls, then the fit.
        before is the face with the mix and the deltas, cleared_deltas counts the 2 delta calls only, the fit keeps the
        mix (after is read with it), and a twin world with the same deltas and no mix gives another reply."""
        replies = []
        for mix in (True, False):
            srv = world(12)
            L = Local(srv)
            start(L)
            calls = [('face.adjust_nose_width', {'delta_mm': 1.0}), ('face.adjust_eye_height', {'delta_mm': -0.5})]
            if mix:
                calls.insert(0, ('face.mix_region', {'region': 'nose', 'preset': sorted(srv.catalogue['preset'])[0],
                                                     'share': 0.4}))
            rs, end = L.cell(calls)
            self.assertTrue(end['ok'], end)
            pre = srv.doc
            self.assertEqual((len(pre.face_ops), set(pre.face_mix)), (2, {'nose'} if mix else set()))
            r = ok(L.one('face.fit_measured', **FIXED))
            self.assertEqual(r['cleared_deltas'], 2)
            self.assertEqual(r, expected(pre, srv.doc, 2))
            self.assertEqual((srv.doc.face_ops, set(srv.doc.face_mix)), ((), {'nose'} if mix else set()))
            if mix:                       # the mix moves an observed feature both before and after the fit
                bare = ME.sim2_face({'face_start': pre.face_start, 'face_fit': srv.doc.face_fit})
                self.assertNotEqual(ME.sim2_face(srv.doc)['nose_length'], bare['nose_length'])
            replies.append(r)
            srv.close()
        self.assertTrue(differs(replies[0], replies[1]), replies)

    def test_a_zero_target_is_kept(self):
        """R1-15: a target of exactly 0.0 mm (inside upper_lip_height_mm's range) is a target: quality lists all 13
        features and the reply equals the recompute."""
        srv = world(13)
        L = Local(srv)
        start(L)
        lo, hi = S.LANG.prims['face.fit_measured']['upper_lip_height_mm']['range']
        self.assertLess(lo, 0.0)
        self.assertLess(0.0, hi)
        kw = dict(FIXED, upper_lip_height_mm=0.0)
        pre = srv.doc
        r = ok(L.one('face.fit_measured', **kw))
        self.assertEqual(srv.doc.face_fit['upper_lip_height_mm'], 0.0)
        self.assert_shape(r, kw)
        self.assertEqual(list(r['quality']), OBS13)
        self.assertEqual(r, expected(pre, srv.doc, 0))

    def test_fit_delta_undo_then_fit(self):
        srv = world(8)
        L = Local(srv)
        start(L)
        fa = shape_args(L)
        ok(L.one('face.fit_measured', **fa))
        ok(L.one('face.adjust_eye_height', delta_mm=1.0))
        ok(L.one('doc.undo', cells=1))
        pre = srv.doc
        self.assertEqual(pre.face_ops, ())
        r = ok(L.one('face.fit_measured', **shifted(fa, -0.5)))
        self.assertEqual(r, expected(pre, srv.doc, 0))

    def test_the_same_fit_twice(self):
        srv = world(9)
        L = Local(srv)
        start(L)
        fa = shape_args(L)
        r1 = ok(L.one('face.fit_measured', **fa))
        v = srv.version
        r = ok(L.one('face.fit_measured', **fa))
        self.assertEqual(srv.version, v)                                   # no change, and still a reply
        self.assert_shape(r, fa)
        self.assertEqual((r['moved_mm_p95'], r['cleared_deltas']), (0.0, 0))
        self.assertEqual([q['before'] for q in r['quality'].values()], [q['after'] for q in r['quality'].values()])
        self.assertEqual([q['after'] for q in r['quality'].values()], [q['after'] for q in r1['quality'].values()])

    def test_only_the_fit_replies(self):
        srv = world(10)
        L = Local(srv)
        r = L.one('face.fit_measured', **FIXED)                            # no start: refused, no reply
        self.assertIn('error', r)
        self.assertNotIn('ok', r)
        replies, end = L.cell([('face.start_from', {}), ('face.fit_measured', dict(FIXED)),
                               ('face.adjust_nose_length', {'delta_mm': 1.0}),
                               ('hair.grow_style', {'style': 'bob_straight'})])
        self.assertTrue(end['ok'], end)
        self.assertIsNone(replies[0]['ok'])
        self.assertEqual(list(replies[1]['ok']), KEYS)
        self.assertIsNone(replies[2]['ok'])
        self.assertIsNone(replies[3]['ok'])
        self.assertNotIn('basis', replies[1])                              # not a measure: never stamped
        for name in S.LANG.prims:
            if name != 'face.fit_measured':
                self.assertIsNone(ME.Sim2.prim_reply(name, {}, srv.doc, srv), name)

    def test_replay_after_fits(self):
        srv = world(11)
        L = Local(srv)
        start(L)
        fa = shape_args(L)
        ok(L.one('face.fit_measured', **fa))
        ok(L.one('face.adjust_chin_height', delta_mm=-1.0))
        ok(L.one('face.fit_measured', **shifted(fa, 0.25)))
        same, detail, _ = srv.verify_replay()
        self.assertTrue(same, detail)
        self.assertEqual(T.answers(srv), T.answers(T.rebuilt(srv)))


class FitReplyForms(SandboxCase):
    def test_code_form_gets_the_dict(self):
        srv = world(31, budget=100)
        self.servers.append(srv)
        srv, k = self.kernel(srv)
        r = k.run('ids = cg.render(views=["match:ref1", "match:ref3"], tier="P2")\n'
                  's = cg.measure.compare_shape(refs=["ref1", "ref3"], renders=ids)\n'
                  'cg.face.adjust_nose_length(delta_mm=1.0)\ncg.face.adjust_brow_height(delta_mm=-1.5)')
        self.assertTrue(r['ok'], r['text'])
        pre = srv.doc
        r = k.run('import json\nr = cg.face.fit_measured(**s["fit_args"])\nprint(type(r).__name__)\n'
                  'print(json.dumps(r))\nprint(r["text"])')
        self.assertTrue(r['ok'], r['text'])
        lines = r['text'].splitlines()
        self.assertEqual(lines[0], 'dict')
        got = json.loads(lines[1])
        self.assertEqual(list(got), KEYS)
        self.assertEqual(got, expected(pre, srv.doc, 2))
        self.assertEqual(lines[2], got['text'])
        self.assertIn(CLEARED_NOTE.format(2), lines[3:])

    def test_xml_form_prints_the_text_first(self):
        import chargen
        from harness import XmlTools
        srv = world(32, budget=100)
        self.servers.append(srv)
        X = XmlTools(srv, chargen)
        self.assertEqual(X.call('face.start_from', {})['text'].splitlines()[0], 'ok')
        self.assertEqual(X.call('face.adjust_nose_length', {'delta_mm': 1.0})['text'].splitlines()[0], 'ok')
        pre = srv.doc
        lines = X.call('face.fit_measured', dict(FIXED))['text'].splitlines()
        self.assertEqual(lines[0], expected(pre, srv.doc, 1)['text'])
        self.assertEqual(lines[1], CLEARED_NOTE.format(1))

    def test_import_and_fit_open_no_model_or_d_file(self):
        """S44's lazy import with the reply: importing make_example, a v3.4 world, a fit and a refused mix open no
        file under the model folder or /data, load no lazy table and import no numpy."""
        code = r'''
import json, os, sys
sys.path[:0] = [os.environ['T_PROTO'], os.environ['T_HERE']]
import dsl, chargen, server as S, kernel, harness, catalogue, jinja2, tokenizers
np0 = 'numpy' in sys.modules
opened = []
def hook(ev, args):
    if ev == 'open' and args and isinstance(args[0], str):
        opened.append(os.path.abspath(args[0]))
sys.addaudithook(hook)
import make_example as ME
srv = S.Server(ME.Sim2(seed=4, rules='v3.4'), budget=100)
tok = srv.attach('t')
def call(n, **kw):
    srv.begin('c', client=tok)
    r = srv.handle(n, kw, client=tok)
    srv.end('error' not in r)
    return r
call('face.start_from')
call('face.adjust_nose_length', delta_mm=1.0)
r = call('face.fit_measured', **ME.Sim2(seed=4).fit_args())
m = call('face.mix_region', region='nose', preset=sorted(srv.catalogue['preset'])[0], share=0.4)
print(json.dumps({'opened': opened, 'keys': list(r['ok']), 'cleared': r['ok']['cleared_deltas'], 'mix': m,
                  'numpy': [np0, 'numpy' in sys.modules], 'lazy': sorted(ME._LAZY),
                  'model': os.path.abspath(ME.MODEL)}))
'''
        env = dict(os.environ, T_PROTO=PROTO, T_HERE=HERE, CHARGEN_LAPTOP='1')
        p = subprocess.run([sys.executable, '-I', '-B', '-c', code], env=env, capture_output=True, text=True,
                           timeout=120)
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        rep = json.loads(p.stdout.strip().splitlines()[-1])
        bad = [f for f in rep['opened'] if f.startswith(rep['model'] + os.sep) or f.startswith('/data/')]
        self.assertEqual(bad, [])
        self.assertEqual((rep['keys'], rep['cleared'], rep['mix']), (KEYS, 1, {'error': MIX_CANON}))
        self.assertEqual(rep['numpy'], [False, False])
        self.assertEqual(rep['lazy'], [])


# ------------------------------------------------------------------------------------------------- no hidden truth
class NoLeak(unittest.TestCase):
    def test_the_reply_is_the_same_in_every_world(self):
        """Worlds with other targets, biases, noise draws, looks and rules: the same calls give byte-identical
        replies (the dict and the XML text), so the reply carries nothing of the world's hidden state."""
        import chargen
        from harness import XmlTools
        worlds = [dict(seed=1), dict(seed=2, age='old', light='window', form='pair'),
                  dict(seed=3, rules='v3.4', light='window'), dict(seed=4, age='middle', look=ME.Sim2.draw_look(99))]
        calls = [('face.start_from', {}), ('face.adjust_nose_length', {'delta_mm': 1.0}),
                 ('face.adjust_eye_spread', {'delta_mm': 0.5}), ('face.fit_measured', dict(FIXED)),
                 ('face.adjust_chin_height', {'delta_mm': -1.0}), ('face.fit_measured', shifted(FIXED, 0.75))]
        got, xml, targets = set(), set(), set()
        for w in worlds:
            srv = world(budget=100, **w)
            targets.add(json.dumps(srv.sim.target, sort_keys=True))
            L = Local(srv)
            replies = [r for r in (ok(L.one(n, **kw)) for n, kw in calls) if r is not None]
            got.add(json.dumps(replies))
            srv2 = world(budget=100, **w)
            X = XmlTools(srv2, chargen)
            texts = []
            for n, kw in calls:
                t = X.call(n, dict(kw))['text']
                self.assertFalse(t.startswith('error'), t)
                if n == 'face.fit_measured':
                    texts.append(t)
            self.assertEqual([t.splitlines()[0] for t in texts], [r['text'] for r in replies])
            xml.add(json.dumps(texts))
            srv.close()
            srv2.close()
        self.assertEqual(len(targets), len(worlds))
        self.assertEqual(len(got), 1, got)
        self.assertEqual(len(xml), 1, xml)
        self.assertEqual([r['cleared_deltas'] for r in json.loads(next(iter(got)))], [2, 1])


# ------------------------------------------------------------------------------------------ Sim2's known differences
class Sim2Gaps(unittest.TestCase):
    """Sim2's fit reply differs from the real server's in what its numbers are (the coordinator's rulings on R1-2 and
    R1-11, 14 Nov: no calibration and no Sim2 fit refusal for now; make_example.py's block comment). These tests pin
    the differences, so a later calibration, refusal or drift fails here and its docs change with it."""

    def started(self, seed, rules='v3.4'):
        srv = world(seed, rules=rules)
        L = Local(srv)
        ok(L.one('face.start_from'))
        return srv, L

    @staticmethod
    def changes(pre, post):
        f0, f1 = ME.sim2_face(pre), ME.sim2_face(post)
        return {x: abs(f1[x] - f0[x]) for x in f0}

    def test_moved_is_the_p95_of_39_value_changes(self):
        """Not a head p95 over 24,049 vertices: the p95 of the |change| of Sim2's 39 modelled values (sorted, index
        0.95 x 38 = 36.1), so the 3rd-largest change plus a tenth of its gap to the 2nd largest; this first fit on a
        bare start moves exactly the 13 observed ones (a fit after deltas also moves the features whose deltas it
        clears)."""
        for rules in ME.SIM2_RULE_SETS:
            srv, L = self.started(21, rules=rules)
            pre = srv.doc
            r = ok(L.one('face.fit_measured', **FIXED))
            ch = self.changes(pre, srv.doc)
            self.assertEqual(len(ch), 39)
            self.assertEqual({x for x, c in ch.items() if c}, set(OBS13))
            top = sorted(ch.values(), reverse=True)
            self.assertEqual(r['moved_mm_p95'], r2(top[2] + 0.1 * (top[1] - top[2])), rules)
            self.assertEqual(r, expected(pre, srv.doc, 0))
            srv.close()

    def test_one_and_two_target_refits(self):
        """A refit that moves one target (jaw_width_mm + 2.0) moves only the jaw and reads 0.00 (the real server read
        0.25-0.45 mm on such refits, triage probe p_real); one that also moves chin_height_mm reads a tenth of the
        smaller of the two changes."""
        srv, L = self.started(22)
        ok(L.one('face.fit_measured', **FIXED))
        kw = dict(FIXED, jaw_width_mm=round(FIXED['jaw_width_mm'] + 2.0, 2))
        pre = srv.doc
        r = ok(L.one('face.fit_measured', **kw))
        ch = self.changes(pre, srv.doc)
        self.assertEqual({x for x, c in ch.items() if c}, {'jaw_width'})
        self.assertGreater(ch['jaw_width'], 1.0)
        self.assertEqual(r['moved_mm_p95'], 0.0)
        self.assertEqual(r, expected(pre, srv.doc, 0))
        kw2 = dict(kw, chin_height_mm=round(kw['chin_height_mm'] + 3.0, 2))
        pre = srv.doc
        r = ok(L.one('face.fit_measured', **kw2))
        ch = self.changes(pre, srv.doc)
        self.assertEqual({x for x, c in ch.items() if c}, {'chin_height'})      # the jaw target is unchanged now
        kw3 = dict(kw2, jaw_width_mm=round(FIXED['jaw_width_mm'] - 1.0, 2),
                   chin_height_mm=round(FIXED['chin_height_mm'] + 1.0, 2))                # both targets move
        pre = srv.doc
        r = ok(L.one('face.fit_measured', **kw3))
        ch = self.changes(pre, srv.doc)
        moved = sorted(c for c in ch.values() if c)
        self.assertEqual(({x for x, c in ch.items() if c}, len(moved)), ({'jaw_width', 'chin_height'}, 2))
        self.assertGreater(moved[0], 0.5)
        self.assertEqual(r['moved_mm_p95'], r2(0.1 * moved[0]))
        self.assertEqual(r, expected(pre, srv.doc, 0))
        srv.close()

    def test_a_range_end_fit_is_served(self):
        """Sim2 never refuses a fitted face: every target at its low or its high range end, se 0.05, is served
        under both rule sets with the reply as computed and Sim2's own d2 warning in the cell's notes. The real server
        refuses a fitted face that fails its placed guard (G1-G3) and prints no d2 note. The coordinator's follow-up:
        a Sim2 fit refusal calibrated against the real guard, before any pre-check depends on fits."""
        A = S.LANG.prims['face.fit_measured']
        for rules in ME.SIM2_RULE_SETS:
            for end in (0, 1):
                srv, L = self.started(24, rules=rules)
                kw = {f'{f}_mm': A[f'{f}_mm']['range'][end] for f in OBS13}
                kw.update({f'{f}_se_mm': 0.05 for f in OBS13})
                pre = srv.doc
                rs, res = L.cell([('face.fit_measured', kw)])
                self.assertTrue(res['ok'], res)
                r = ok(rs[0])
                self.assertEqual(r, expected(pre, srv.doc, 0))
                self.assertGreater(r['moved_mm_p95'], 10.0)
                d2 = [n for n in res['notes'] if re.fullmatch(r'face: prior d2 [0-9.]+ is above the pool p99 27\.7 '
                                                              r'\(warning\)', n)]
                self.assertEqual(len(d2), 1, res['notes'])
                srv.close()

    def test_the_docs_keep_sim2_to_dry_runs_and_mechanics(self):
        """R1-1 (raised to must) and the coordinator's ruling 3a: make_example.py's block comment, Sim2's docstring,
        fit_reply.py's docstring and this module's docstring keep Sim2 fit replies to dry runs and R1 pre-checks,
        never training data, and pre-checks to the replies' mechanics, never a metric or a decision; the comment and
        this docstring call the parity shape-and-definition parity; r1's claims that Sim2 data shows the agent what
        the real server shows, with the same meaning, are gone."""
        import fit_reply as FR

        def flat(s):
            return ' '.join(s.split())
        with open(ME.__file__, encoding='utf-8') as f:
            src = f.read()
        with open(FR.__file__, encoding='utf-8') as f:
            fr_src = f.read()
        comments = flat(' '.join(x.strip()[1:] for x in src.splitlines() if x.strip().startswith('#')))
        docs = {'make_example.py comments': comments, 'Sim2': flat(ME.Sim2.__doc__), 'fit_reply.py': flat(FR.__doc__),
                'test_sim2_parity.py': flat(__doc__)}
        for name, text in docs.items():
            self.assertIn('dry runs and R1 pre-checks only, never training data', text, name)
            self.assertIn('mechanics only', text, name)
            self.assertRegex(text, r"never for a metric or a decision|no pre-check metric or decision may depend on "
                                   r"Sim2's fit numbers", name)
        for name in ('make_example.py comments', 'test_sim2_parity.py'):
            self.assertIn('shape-and-definition parity', docs[name], name)
        for gone in ('shows the agent what the real server shows', 'before any training data that uses Sim2',
                     'the same meaning on another face model', 'so SFT and RL observe the same thing'):
            for name, text in (('make_example.py', comments + ' ' + flat(src)), ('fit_reply.py', flat(fr_src)),
                               ('test_sim2_parity.py', flat(__doc__))):
                self.assertNotIn(gone, text, name)


# ------------------------------------------------------------------------------------- post-E7 rules and record meta
class RulesAndMeta(unittest.TestCase):
    def test_post_e7_worlds(self):
        """R1-3: sim2_post_e7() is the post-E7 way in: rules v3.4 (SIM2_RULES_POST_E7) and the pair form, Sim2's other
        arguments passed through, no rules argument; Sim2() alone keeps E7's rules (test_sim2.py, pinned by E7)."""
        s = ME.sim2_post_e7(seed=12, age='old', light='window')
        twin = ME.Sim2(seed=12, age='old', light='window', rules='v3.4')
        self.assertIs(type(s), ME.Sim2)
        self.assertEqual((s.rules, s.form), (ME.SIM2_RULES_POST_E7, 'pair'))
        self.assertEqual((s.target, s.bias, s.light_bias, s.look), (twin.target, twin.bias, twin.light_bias, twin.look))
        for rules in ME.SIM2_RULE_SETS:
            with self.assertRaises(TypeError):
                ME.sim2_post_e7(seed=1, rules=rules)
        self.assertEqual(ME.Sim2().rules, 'v3.3')

    def test_record_meta_names_world_rules_and_reply(self):
        """R1-4: the metadata a record of a Sim2 world carries: the world, the rules and the reply version, from the
        sim and from the server's control endpoint; a new dict each time."""
        for rules in ME.SIM2_RULE_SETS:
            srv = world(14, rules=rules)
            m = srv.record_meta()
            self.assertEqual(m, {'world': 'sim2', 'rules': rules, 'reply': 'fit_reply_v2'})
            self.assertEqual(ME.Sim2(rules=rules).record_meta(), m)
            m['world'] = 'real'
            self.assertEqual(srv.record_meta()['world'], ME.SIM2_WORLD)
            self.assertEqual(srv.sim.record_meta()['world'], 'sim2')
            srv.close()
        self.assertEqual(ME.sim2_post_e7().record_meta()['rules'], 'v3.4')
        for sim in (TestSim(), ME.Sim()):                       # they name no world: no metadata
            srv = S.Server(sim, budget=10)
            self.assertIsNone(srv.record_meta())
            srv.close()

    def test_reply_version_is_pinned_to_the_reply(self):
        """fit_reply.VERSION is the literal 'fit_reply_v2', and it names this reply: a fingerprint of KEYS, OBSERVED
        and the reply built on fixed inputs (v2, P13 item 5: plus the reply of a fit given no iris argument, which
        carries iris='held_at_start'). A change to the reply's shape or text that keeps the version fails here: give
        the new reply a new VERSION and pin it."""
        import hashlib
        import fit_reply as FR
        before = {f: 40.0 + 1.25 * i for i, f in enumerate(OBS13)}
        after = {f: 40.5 + 1.25 * i - 0.004 * (i % 3) for i, f in enumerate(OBS13)}
        kw = {f'{f}_mm': 40.25 + 1.25 * i for i, f in enumerate(OBS13[:12])}
        kw.update({f'{f}_se_mm': (0.5, 0.0, 1.45)[i % 3] for i, f in enumerate(OBS13[:12])})
        held = {k: v for k, v in kw.items() if not k.startswith('iris_')}
        blob = json.dumps([list(FR.KEYS), list(FR.OBSERVED), FR.reply(1.23456, before, after, kw, 3),
                           FR.text_of(0.0, {}, 0), [FR.IRIS_KEY, FR.IRIS_HELD],
                           FR.reply(1.23456, before, after, held, 3)])
        self.assertNotIn(FR.IRIS_KEY, FR.reply(1.23456, before, after, kw, 3))     # 2 iris targets given: not held
        self.assertEqual(FR.VERSION, 'fit_reply_v2')
        self.assertEqual(ME.Sim2.REPLY, FR.VERSION)
        self.assertEqual(hashlib.sha256(blob.encode()).hexdigest(), PINNED_REPLY[FR.VERSION])

    def test_the_metadata_stays_outside_the_reply(self):
        """record_meta() changes nothing, and no model-visible text carries it: the fit reply keeps the real server's
        keys and equals the recompute; no reply, note, XML text or export holds 'sim2', the reply version or the
        metadata's keys; the exporter's training view of a record that carries it in 'meta' drops it; the agent's
        endpoint has no such call."""
        import chargen
        from harness import XmlTools
        sys.path.insert(0, os.path.join(HERE, 'dataengine'))
        try:
            import exporter as E
        finally:
            sys.path.remove(os.path.join(HERE, 'dataengine'))
        calls = [('face.start_from', {}), ('face.adjust_eye_height', {'delta_mm': 1.0}),
                 ('face.fit_measured', dict(FIXED))]
        for rules in ME.SIM2_RULE_SETS:
            srv = world(15, budget=100, rules=rules)
            L = Local(srv)
            rs, end = L.cell(calls[:2])
            self.assertTrue(end['ok'], end)
            before = snapshot(srv)
            meta = srv.record_meta()
            self.assertEqual(snapshot(srv), before)
            pre = srv.doc
            rs2, end2 = L.cell(calls[2:])
            r = ok(rs2[0])
            self.assertEqual(list(r), KEYS)
            self.assertEqual(r, expected(pre, srv.doc, 1))
            no_call = L.one('record_meta')
            self.assertEqual(set(no_call), {'error'})
            srv_x = world(15, budget=100, rules=rules)
            X = XmlTools(srv_x, chargen)
            texts = [X.call(n, dict(kw))['text'] for n, kw in calls]
            self.assertEqual(texts[2].splitlines()[0], r['text'])
            seen = json.dumps([rs, end, rs2, end2, texts, ok(L.one('doc.export'))])
            for w in ('sim2', 'fit_reply', 'record_meta', '"world"'):
                self.assertNotIn(w, seen, (w, rules))
            rec = {'provenance': {'model': 'qwen3.8-27b', 'run_id': 'dry-0001', 'seed': 15}, 'task': 't',
                   'turns': [{'role': 'tool', 'content': r['text']}], 'meta': dict(meta, rules=rules)}
            view, dropped = E.training_view(rec)
            self.assertNotIn('meta', view)
            self.assertIn('meta', dropped)
            self.assertEqual(view['turns'][0]['content'], r['text'])
            self.assertNotIn('sim2', json.dumps(view))
            srv.close()
            srv_x.close()


# fit_reply.VERSION -> sha256 of RulesAndMeta.test_reply_version_is_pinned_to_the_reply's fingerprint (a new reply
# shape or text gets a new VERSION and a new entry here; R1-4)
PINNED_REPLY = {'fit_reply_v1': 'c15fb66dba74b0dc857c79b7c8dc8dd55a8ec0e950ae18e43aeb852760f62c4a',
                'fit_reply_v2': 'd190916d17893ae5167e4d4fad2e6b15bca741196a8d5aaba55b8dd2b847b12c'}


# ------------------------------------------------------------------------------------------------- the real server
def _scene_or_skip(case):
    if not os.path.isfile(os.path.join(SCENE, 'backend.py')):
        case.skipTest('scene_server/ is not beside design/ (a mutation copy): the real server is not here')


CROSS = r'''
import importlib.util, json, os, random, sys
opened = []
def hook(ev, args):
    if ev == 'open' and args and isinstance(args[0], str):
        opened.append(os.path.abspath(args[0]))
sys.addaudithook(hook)
sys.path.insert(0, os.environ['T_SCENE'])
import numpy as np
import backend as B
import fit_measured as FMx
spec = importlib.util.spec_from_file_location('fit_reply_under_test', os.path.join(os.environ['T_PROTO'], 'fit_reply.py'))
FR = importlib.util.module_from_spec(spec)
spec.loader.exec_module(FR)


class Ev:                          # a FaceEval stand-in: W carries the 13 observed values, rest the 9 meshes' rows (cm)
    def __init__(self, obs, rest):
        self.W, self.t_place, self.rest = np.array(obs, np.float64), None, rest


class Fitter:
    def observe_placed(self, W, t_place):
        return np.array(W, np.float64)


class Stub:                        # FaceAuthority's self, as fit_report uses it
    def fitter(self):
        return Fitter()

    def rest64(self, ev):
        return ev.rest


nh = B.MESH_COUNTS[B.HEAD_MESH]
feats = list(FMx.OBSERVED)
rng = random.Random(20261114)
bad, shapes, zeros = [], [], []
for case in range(62):
    use = feats if case % 4 == 0 else rng.sample(feats, rng.randint(1, 13))
    kw = {}
    for f in feats:
        kw[f + '_mm'] = round(rng.uniform(-30.0, 130.0), rng.choice([1, 2, 3, 6])) if f in use else None
        if f in use and case % 5 == 1 and rng.random() < 0.5:
            if rng.random() < 0.5:
                kw[f + '_se_mm'] = 0.0                 # zero: 1.0 mm (a missing one too: the other branch)
        else:
            kw[f + '_se_mm'] = rng.choice([0.05, 0.5, 1.0, 1.45, 3.0, 10.0, round(rng.uniform(0.05, 10.0), 3)])
    if case >= 60:                                     # R1-15: a target of exactly 0.0 and -0.0 mm is a target
        kw['iris_drop_nasion_mm'] = (0.0, -0.0)[case - 60]
    tg, se = FR.fit_targets(kw)
    y0, y1 = [], []
    for f in feats:
        t, s = tg.get(f, 50.0), se.get(f, 1.0)
        c0 = rng.choice([-0.004, 0.004, 0.005, -0.005, 1.005, -2.675, 0.125, -0.125, 0.0, rng.uniform(-6, 6)])
        c1 = rng.choice([-0.004, 0.015, -1.115, 0.0, rng.uniform(-3, 3)])
        y0.append(t + c0 * s)
        y1.append(t + c1 * s)
    k = rng.choice([0, 1, 7, 9845])
    pre = np.zeros((nh + k, 3))
    pre[:] = rng.uniform(-10.0, 10.0)
    post = pre.copy()
    m = rng.choice([1, 2, 5, 100, 1203, 24049])
    rows = rng.sample(range(nh), m)
    post[rows] += np.array([[rng.uniform(-0.5, 0.5) for _ in range(3)] for _ in rows])
    if k:
        post[nh:] += 50.0                              # rows past the head: neither side counts them
    if case % 7 == 3:
        post = pre.copy()                              # nothing moved
    cleared = rng.randint(0, 17)
    real = B.FaceAuthority.fit_report(Stub(), Ev(y0, pre), Ev(y1, post), kw, cleared)
    moved = (10.0 * np.linalg.norm((post - pre)[:nh], axis=1)).tolist()
    mine = FR.reply(FR.percentile(moved, 95), dict(zip(feats, y0)), dict(zip(feats, y1)), kw, cleared)
    types = lambda d: [type(d[x]).__name__ for x in d]
    if json.dumps(real) != json.dumps(mine) or list(real) != list(mine) or types(real) != types(mine) or \
            [types(q) for q in real['quality'].values()] != [types(q) for q in mine['quality'].values()]:
        bad.append({'case': case, 'real': real, 'mine': mine})
    shapes.append((m, k, len(tg)))
    if case >= 60:
        zeros.append([repr(kw['iris_drop_nasion_mm']), 'iris_drop_nasion' in real['quality'],
                      'iris_drop_nasion' in mine['quality']])
print(json.dumps({'bad': bad[:3], 'n_bad': len(bad), 'n_cases': len(shapes), 'm_seen': sorted({s[0] for s in shapes}),
                  'k_seen': sorted({s[1] for s in shapes}), 'partial': sum(s[2] < 13 for s in shapes),
                  'observed': feats, 'mix': B.mix_refusal_text(), 'nh': nh, 'zeros': zeros,
                  'opened_d': [o for o in opened if o.startswith('/data/')]}))
'''


class FitReplyMath(unittest.TestCase):
    def test_percentile_is_numpys_bit_for_bit(self):
        """fit_reply.percentile equals np.percentile (method 'linear', numpy's _lerp) on every float bit: sizes 1 to
        24,049, ties and zeros, p from 0 to 100."""
        import numpy as np
        import fit_reply as FR
        rng = random.Random(20261114)
        n_pct = 0
        for n in list(range(1, 41)) + [100, 255, 1000, 24049]:
            for _ in range(3 if n < 1000 else 1):
                arr = np.array([rng.choice([0.0, rng.uniform(0.0, 5.0), rng.expovariate(1.0), round(rng.uniform(0, 3), 2)])
                                for _ in range(n)], np.float64)
                for p in (95, 95.0, 0, 5, 50, 99, 100, rng.uniform(0.0, 100.0)):
                    a, b = float(np.percentile(arr, p)), FR.percentile(arr.tolist(), p)
                    self.assertEqual(a.hex(), b.hex(), (n, p))
                    n_pct += 1
        self.assertEqual(n_pct, 1024)
        with self.assertRaises(ValueError):
            FR.percentile([], 95)

    def test_percentile_switch_at_one_half(self):
        """R1-N11: at a virtual-index fraction of exactly 0.5 numpy interpolates down from the upper value
        (b - d * (1 - t)); n 2 at p 50, n 3 at p 25, n 5 at p 12.5 and n 9 at p 6.25 put t at 0.5. On neighbours
        where the two interpolation forms give different floats, fit_reply.percentile still equals np.percentile."""
        import numpy as np
        import fit_reply as FR
        rng = random.Random(20261115)
        split = 0
        for n, p in ((2, 50), (3, 25), (5, 12.5), (9, 6.25)):
            self.assertEqual((n - 1) * (p / 100.0) % 1.0, 0.5)
            for _ in range(200):
                xs = sorted(round(rng.uniform(0.0, 9.0), rng.choice([1, 2, 3, 17])) for _ in range(n))
                a, b = xs[0], xs[1]
                split += (a + (b - a) * 0.5) != (b - (b - a) * 0.5)
                self.assertEqual(float(np.percentile(np.array(xs, np.float64), p)).hex(), FR.percentile(xs, p).hex(),
                                 (xs, p))
        self.assertGreater(split, 50)                     # the cases where the switch shows did occur

    def test_round2_and_text(self):
        import fit_reply as FR
        self.assertEqual([FR.round2(x) for x in (-0.004, 0.005, -0.0, 2.675, 1.005)], [0.0, 0.01, 0.0, 2.67, 1.0])
        self.assertEqual(math.copysign(1.0, FR.round2(-0.004)), 1.0)
        q = {'jaw_width': {'before': -1.5, 'after': 0.0}, 'iris_spacing': {'before': 0.25, 'after': -0.1}}
        self.assertEqual(FR.text_of(1.0, q, 3), 'face.fit_measured: the head moved 1.00 mm (p95) from the face before '
                                                'this call; cleared 3 face deltas; residual (face - target) / se, '
                                                'before -> after: jaw_width -1.50 -> +0.00, iris_spacing +0.25 -> -0.10')


class CrossBackend(unittest.TestCase):
    def test_fit_reply_equals_the_real_fit_report(self):
        _scene_or_skip(self)
        env = dict(os.environ, T_SCENE=SCENE, T_PROTO=PROTO)
        p = subprocess.run([sys.executable, '-I', '-B', '-c', CROSS], env=env, capture_output=True, text=True,
                           timeout=300)
        self.assertEqual(p.returncode, 0, p.stderr[-3000:])
        rep = json.loads(p.stdout.strip().splitlines()[-1])
        self.assertEqual((rep['n_bad'], rep['bad']), (0, []))
        self.assertEqual(rep['n_cases'], 62)
        self.assertEqual(rep['zeros'], [['0.0', True, True], ['-0.0', True, True]])
        self.assertEqual(rep['m_seen'], [1, 2, 5, 100, 1203, 24049])
        self.assertEqual(rep['k_seen'], [0, 1, 7, 9845])
        self.assertGreater(rep['partial'], 20)
        self.assertEqual(rep['nh'], 24049)
        self.assertEqual(rep['observed'], OBS13)
        self.assertEqual(rep['mix'], MIX_CANON)
        self.assertEqual(rep['opened_d'], [])

    def test_observed_lists_and_texts_agree(self):
        import fit_reply as FR
        self.assertEqual(list(FR.OBSERVED), OBS13)
        self.assertEqual(ME.SIM2_OBS, OBS13)
        self.assertEqual(list(FR.KEYS), KEYS)
        self.assertEqual(ME.SIM2_MIX_REFUSED, MIX_CANON)
        self.assertEqual((ME.Sim2.REPLY, FR.VERSION), ('fit_reply_v2', 'fit_reply_v2'))   # RulesAndMeta pins its reply
        fm = os.path.join(HERE, 'serverlib', 'fit_measured.py')
        if os.path.isfile(fm):                                 # a mutation copy has no serverlib/
            with open(fm, encoding='utf-8') as f:
                tree = ast.parse(f.read())
            lists = {t.id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                     for t in n.targets if isinstance(t, ast.Name) and t.id in ('NAMED', 'IRIS')}
            self.assertEqual(lists['NAMED'] + lists['IRIS'], OBS13)

    def test_the_real_backend_defines_no_prim_reply(self):
        """The proto's reply hook (server.py Server._prim) asks the sim for prim_reply; the real backend must have
        none, or it would answer before bind()'s fit report. An AST read: nothing is imported."""
        _scene_or_skip(self)
        with open(os.path.join(SCENE, 'backend.py'), encoding='utf-8') as f:
            tree = ast.parse(f.read())
        names = [n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
        for n in ast.walk(tree):
            for t in (n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, ast.AnnAssign) else []):
                names += [t.id] if isinstance(t, ast.Name) else [t.attr] if isinstance(t, ast.Attribute) else []
        self.assertNotIn('prim_reply', names)
        self.assertFalse(any(isinstance(n, ast.Constant) and n.value == 'prim_reply' for n in ast.walk(tree)))
        bb = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'BlenderBackend']
        self.assertEqual(len(bb), 1)
        self.assertEqual(bb[0].bases, [])
        self.assertNotIn('__getattr__', [n.name for n in bb[0].body if isinstance(n, ast.FunctionDef)])


# ------------------------------------------------------------------------------------------------- the v3.4 rules
class V34Rules(SandboxCase):
    def preset(self, srv):
        return sorted(srv.catalogue['preset'])[0]

    def test_rules_and_defaults(self):
        self.assertEqual((ME.Sim2().rules, ME.Sim2().form), ('v3.3', 'abs'))         # E7's rules stay the default
        self.assertEqual((ME.Sim2(rules='v3.4').rules, ME.Sim2(rules='v3.4').form), ('v3.4', 'pair'))
        self.assertEqual(ME.SIM2_RULES_POST_E7, 'v3.4')
        with self.assertRaises(ValueError):
            ME.Sim2(rules='v3.4', form='abs')
        with self.assertRaises(ValueError):
            ME.Sim2(rules='v3.5')
        self.assertEqual(ME.Sim2(rules='v3.4').fork().rules, 'v3.4')

    def test_mix_region_is_refused_on_a_started_face(self):
        srv = world(5, rules='v3.4')
        self.servers.append(srv)
        L = Local(srv)
        start(L)
        p = self.preset(srv)
        L.begin('mix')
        before = snapshot(srv)
        r = L.h('face.mix_region', region='nose', preset=p, share=0.4)
        self.assertEqual(r, {'error': MIX_CANON})
        self.assertEqual(snapshot(srv), before)
        srv.end(True)
        self.assertEqual(srv.doc.face_mix, {})
        old = world(5, budget=10)                                            # E7's rules (v3.3) serve it
        self.servers.append(old)
        L3 = Local(old)
        start(L3)
        self.assertIsNone(ok(L3.one('face.mix_region', region='nose', preset=p, share=0.4)))
        self.assertEqual(set(old.doc.face_mix), {'nose'})
        # the code form: the cell fails with the text and its other calls are undone
        srv2 = world(6, budget=100, rules='v3.4')
        self.servers.append(srv2)
        srv2, k = self.kernel(srv2)
        res = k.run(f'cg.face.adjust_nose_length(delta_mm=1.0)\ncg.face.mix_region(region="nose", preset="{p}", '
                    f'share=0.4)')
        self.assertFalse(res['ok'])
        self.assertIn('ChargenError: ' + MIX_CANON, res['text'])
        self.assertEqual((srv2.doc.face_ops, srv2.doc.face_mix), ((), {}))
        # the XML form
        import chargen
        from harness import XmlTools
        srv4 = world(7, budget=100, rules='v3.4')
        self.servers.append(srv4)
        X = XmlTools(srv4, chargen)
        X.call('face.start_from', {})
        self.assertEqual(X.call('face.mix_region', {'region': 'nose', 'preset': p, 'share': 0.4})['text'],
                         'error: ' + MIX_CANON)

    def test_no_mix_calls_stay_legal(self):
        """share 0 makes no mix and reset_region has none to remove (no-ops, as on the real server); a mix made before
        any start is accepted (as the real server, which has no start face to place it on) and start_from clears it."""
        srv = world(5, rules='v3.4')
        self.servers.append(srv)
        L = Local(srv)
        p = self.preset(srv)
        self.assertIsNone(ok(L.one('face.mix_region', region='nose', preset=p, share=0.4)))
        self.assertEqual(set(srv.doc.face_mix), {'nose'})
        start(L)
        self.assertEqual(srv.doc.face_mix, {})
        v = srv.version
        self.assertIsNone(ok(L.one('face.mix_region', region='nose', preset=p, share=0.0)))
        self.assertIsNone(ok(L.one('face.reset_region', region='mouth')))
        self.assertEqual(srv.version, v)
        self.assertIsNone(ok(L.one('face.adjust_nose_length', delta_mm=1.0)))

    def test_compare_shape_takes_the_pair_form(self):
        vals = []
        for w in (dict(rules='v3.4'), dict(form='pair')):
            srv = world(9, **w)
            self.servers.append(srv)
            L = Local(srv)
            start(L)
            ok(L.one('face.adjust_nose_length', delta_mm=1.5))
            ids = [x['image_id'] for x in ok(L.one('render', views=['match:ref1', 'match:ref3'], tier='P2'))]
            vals.append(ok(L.one('measure.compare_shape', refs=['ref1', 'ref3'], renders=ids))['value_all'])
        self.assertEqual(vals[0], vals[1])                               # v3.4 is v3.3's pair form
        for f in OBS13:
            s, i, sd, mdc = ME.SIM2_CAL[f]
            self.assertEqual(vals[0][f]['se_mm'], round(math.hypot(ME.SIM2_K_PAIR * sd, mdc / 2), 2), f)

    def edit(self, srv, edits, view='front', tier='P2'):
        self.servers.append(srv)
        L = Local(srv)
        start(L)
        a, = [x['image_id'] for x in ok(L.one('render', views=[view], tier=tier))]
        replies, end = L.cell([(f'face.adjust_{f}', {'delta_mm': d}) for f, d in edits])
        self.assertTrue(end['ok'], end)
        b, = [x['image_id'] for x in ok(L.one('render', views=[view], tier=tier))]
        return ok(L.one('measure.compare_edit', image_a=a, image_b=b))['value']

    def test_chin_and_jaw_print_a_reading_only(self):
        flags = ('seen', 'not_seen_applied', 'star', 'not_checkable')
        for s, f in enumerate(('chin_height', 'jaw_width')):
            for d in (2.0, 4.0, -4.0, 6.0):
                row = self.edit(world(40 + s, budget=1000, rules='v3.4'), [(f, d)])[f]
                self.assertEqual(tuple(row[k] for k in flags), (False,) * 4, (f, d, row))
                self.assertEqual(row['threshold_mm'], 0.0)
                self.assertEqual(row['asked_mm'], d)
                self.assertIs(type(row['reading_mm']), float)
                self.assertNotEqual(row['reading_mm'], 0.0)
        row = self.edit(world(1, budget=1000), [('chin_height', 4.0)])['chin_height']        # E7's rules: a verdict
        self.assertTrue(row['seen'] or row['not_seen_applied'])
        row = self.edit(world(1, budget=1000, rules='v3.4'), [('chin_height', 4.0)], view='left34')['chin_height']
        self.assertTrue(row['not_checkable'])
        seen = sum(self.edit(world(s, budget=1000, rules='v3.4'), [('eye_height', 1.5)])['eye_height']['seen']
                   for s in range(30))
        self.assertGreaterEqual(seen, 28)

    def test_x1_random_sequences_on_v34(self):
        """X1 (test_sim2.X1Sim2.run_x1, unchanged) on v3.4 worlds: no mismatch; the refusal comes on mix_region calls
        only, with api.json's text; no served call ever leaves a mix on a started face."""
        refused, held = [], []

        class V34(ME.Sim2):
            def __init__(self, *a, **kw):
                kw.setdefault('rules', 'v3.4')
                super().__init__(*a, **kw)

            def on_prim(self, name, kw, server):
                try:
                    out = super().on_prim(name, kw, server)
                except S.Refused as e:
                    refused.append((name, str(e)))
                    raise
                if server.doc.face_start is not None and server.doc.face_mix:
                    held.append(name)
                return out

        saved = ME.Sim2
        ME.Sim2 = V34
        try:
            total = int(os.environ.get('X1_CELLS_V34', '240'))
            for seed in (20261113, 8, 98):
                mism, n = T.X1Sim2.run_x1(self, seed, max(1, total // 3), 'pair')
                self.assertEqual(mism, [], seed)
                self.assertGreater(n['replays'], 0)
                d = self.servers[-1].doc
                self.assertFalse(d.face_start is not None and d.face_mix, seed)
        finally:
            ME.Sim2 = saved
        mixes = [t for n, t in refused if t == MIX_CANON]
        self.assertGreater(len(mixes), 3)
        self.assertEqual({n for n, t in refused if t == MIX_CANON}, {'face.mix_region'})
        self.assertEqual(held, [])


if __name__ == '__main__':
    unittest.main(verbosity=2)
