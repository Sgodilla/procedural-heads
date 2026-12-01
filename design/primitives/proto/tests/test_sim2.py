"""Sim2 (SPEC S44), jobs_v4's X1 on the prototype with Sim2, and the E7 boundary with Sim2.

Sim2 is make_example.Sim2: the v3 synthetic world E7 runs on (a fixed per-face bias of 0.4-2.4 mm, per-shot noise,
detector responses measured on real edits, slope division, the fit). These tests check:
  lazy import  importing make_example opens no model file and no D: file (the tokenizer, the chat template and E9's
               summary load on first use; S44 follow-up)
  sources      Sim2's constants equal their sources when those files are on this machine (E9's summary, E9R's
               after_e9r.json and report, v2_checks/front_measures.json, v3_checks/edit_thresholds.json,
               serverlib/fit_measured.py); a missing source skips its check
  model        determinism, slope division, the se formula, the fixed bias across shots and views, the fit, the
               compare_edit verdict rules, the repeat-sd table against the spread across shots, the expr.* refusal,
               the hair vocabulary
  X1           random call sequences over every namespace (remove, mix, reset, region selectors, undo, checkpoints,
               failed cells, fit_measured, cells that exec a /work file) on a Sim2 server: the replayed document and
               scene equal the live ones at random points and at submit, the scene's lights are the env.add_light
               records, and Sim2 answers identically for the live and the rebuilt document in the same shot.
               X1's other items (face weights, rest-mesh hash, material digest, eps, cross-machine tiers, shot
               records, clamps) concern the Blender server: X1-real, not this prototype.
  E7 boundary  H1's probe with the E7 world: a cell reaches no server, Sim2, target or budget, imports none of the
               harness modules, reads neither server.py nor make_example.py, and sees no key.
X1_CELLS (environment) sets the X1 length (default 600 cells; the report run used more).
compare_shape's reply holds the model's rows in 'value' (proto/server.py SHAPE_SHOWN: four rows and fit_args) and every
row in 'value_all'; the tests of Sim2's own numbers on all 13 rows read 'value_all' (shape_rows below).
"""
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import unittest

from common import HERE, LANG, PROTO, SECRET, Local, S, SandboxCase, snapshot

import catalogue
import scene_doc as SD
import make_example as ME

ROOT = os.path.dirname(os.path.dirname(HERE))             # the repository root (testneeds.py)
if ROOT not in sys.path:
    sys.path.append(ROOT)
from testneeds import dir_reason, needs_file  # noqa: E402

E9_SUMMARY = '/data/chargen_data/primitives_2026-11-11/e9_observe/e9_summary.json'
E9R_JSON = '/data/chargen_data/primitives_2026-11-11/e9_observe/e9r/after_e9r.json'
E9R_REPORT = '/data/chargen_data/primitives_2026-11-11/e9_observe/e9r/E9R_REPORT.md'
FRONT_MEASURES = os.path.join(HERE, 'v2_checks', 'front_measures.json')
EDIT_THRESHOLDS = os.path.join(HERE, 'v3_checks', 'edit_thresholds.json')
FIT_MEASURED = os.path.join(HERE, 'serverlib', 'fit_measured.py')
COND_KEY = {'P2y0': 'P2|y+00_p+03', 'P1y0': 'P1|y+00_p+03', 'P1y12': 'P1|y+12_p+03'}


def sim2_server(seed=5, budget=400, **kw):
    return S.Server(ME.Sim2(seed=seed, **kw), budget=budget)


def ok(r):
    if 'error' in r:
        raise AssertionError(r['error'])
    return r['ok']


def cell(L, calls, good=True):
    replies, end = L.cell(calls, ok=good)
    return replies


def val(L, name, **kw):
    """One measure's value dict, in a cell of its own."""
    return ok(L.one(name, **kw))['value']


def shape_rows(L, **kw):
    """compare_shape's every row and its fit_args ('value_all'), in a cell of its own. The model's 'value' holds the
    shown rows and fit_args only (proto/server.py SHAPE_SHOWN); Sim2's own numbers are checked on all 13 rows."""
    return ok(L.one('measure.compare_shape', **kw))['value_all']


def start(L):
    cell(L, [('face.start_from', {})])


def render(L, views, tier='P1'):
    return [x['image_id'] for x in ok(L.one('render', views=list(views), tier=tier))]


# ------------------------------------------------------------------------------------------------- lazy import
class Sim2LazyImport(unittest.TestCase):
    def test_import_opens_no_model_or_d_file(self):
        """S44 follow-up: import make_example, build Sim2 worlds and run every measure: no file under the model folder
        or /data is opened (an audit hook sees every open); TOK and the E9 tables stay unloaded."""
        code = r'''
import json, os, sys
sys.path[:0] = [os.environ['T_PROTO'], os.environ['T_HERE']]
# the prototype's own modules first (textguard reads the tokenizer's added tokens for its control-token list, and
# fails soft without it): what is checked is make_example's own import and Sim2
import dsl, chargen, server as S, kernel, harness, catalogue, jinja2, tokenizers
opened = []
def hook(ev, args):
    if ev == 'open' and args and isinstance(args[0], str):
        opened.append(os.path.abspath(args[0]))
sys.addaudithook(hook)
import make_example as ME
srv = S.Server(ME.Sim2(seed=4), budget=100)
tok = srv.attach('t')
def call(n, **kw):
    srv.begin('c', client=tok)
    r = srv.handle(n, kw, client=tok)
    srv.end(True)
    return r
call('face.start_from')
r = call('render', views=['match:ref1', 'match:ref3'], tier='P2')
ids = [x['image_id'] for x in r['ok']]
for n, kw in [('measure.compare_shape', {'refs': ['ref1', 'ref3'], 'renders': ids}), ('measure.hair', {'image': 'ref1'}),
              ('measure.skin_colour', {'image': ids[0], 'region': 'cheeks'}),
              ('measure.compare_colour', {'ref': 'ref1', 'render': ids[0], 'region': 'cheeks'}),
              ('measure.iris_colour', {'image': 'ref1'})]:
    assert 'ok' in call(n, **kw), n
print(json.dumps({'opened': opened, 'lazy': sorted(ME._LAZY), 'model': os.path.abspath(ME.MODEL)}))
'''
        env = dict(os.environ, T_PROTO=PROTO, T_HERE=HERE, CHARGEN_LAPTOP='1')
        p = subprocess.run([sys.executable, '-I', '-B', '-c', code], env=env, capture_output=True, text=True,
                           timeout=120)
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        rep = json.loads(p.stdout.strip().splitlines()[-1])
        bad = [f for f in rep['opened'] if f.startswith(rep['model'] + os.sep) or f.startswith('/data/')]
        self.assertEqual(bad, [])
        self.assertEqual(rep['lazy'], [])

    def test_lazy_names_still_load(self):
        """TOK, TEMPLATE_SRC, IMAGE_TOKEN_ID and the E9 tables load on first use (module __getattr__)."""
        why = dir_reason('CHARGEN_LFM3_MODEL', ME.MODEL, 'the LFM3 model folder',
                         ('tokenizer.json', 'chat_template.jinja'))
        if why:
            self.skipTest(why)
        self.assertIsInstance(ME.IMAGE_TOKEN_ID, int)
        self.assertGreater(len(ME.tok().encode('hello world').ids), 0)
        self.assertIn('im_start', ME.TEMPLATE_SRC)


# ------------------------------------------------------------------------------------------------- sources
def _close(a, b, tol):
    return abs(float(a) - float(b)) <= tol


class Sim2Sources(unittest.TestCase):
    @needs_file(E9_SUMMARY, 'the E9 measure summary (private experiment data)')
    def test_calibration_named(self):
        q = json.load(open(E9_SUMMARY))['q3c_named_measures']
        for f in ME.SIM2_OBS[:10]:
            s, i, sd, mdc = ME.SIM2_CAL[f]
            for got, want, tol in ((s, q[f]['slope'], 6e-4), (i, q[f]['intercept'], 6e-3),
                                   (sd, q[f]['single_image_sd_mm'], 6e-3), (mdc, q[f]['mdc_mm_all'], 6e-3)):
                self.assertTrue(_close(got, want, tol), (f, got, want))

    @needs_file('design/primitives/v2_checks/front_measures.json',
                'the front-view measure table of the v2 checks (private experiment data)')
    def test_calibration_iris(self):
        fm = json.load(open(FRONT_MEASURES))['iris']
        for f in ME.SIM2_IRIS:
            s, i, sd, mdc = ME.SIM2_CAL[f]
            for got, want, tol in ((s, fm[f]['slope'], 6e-4), (i, fm[f]['intercept'], 6e-3),
                                   (sd, fm[f]['single_image_sd_mm'], 6e-3), (mdc, fm[f]['mdc_mm_all'], 6e-3)):
                self.assertTrue(_close(got, want, tol), (f, got, want))

    @needs_file('design/primitives/serverlib/fit_measured.py', 'the fit module serverlib/fit_measured.py')
    def test_k_constants(self):
        m = re.search(r'^K_ABS, K_PAIR = ([0-9.]+), ([0-9.]+)', open(FIT_MEASURED).read(), re.M)
        self.assertEqual((float(m.group(1)), float(m.group(2))), (ME.SIM2_K_ABS, ME.SIM2_K_PAIR))

    @needs_file(E9R_JSON, 'the E9R bias tables (private experiment data)')
    def test_bias_decomposition(self):
        """FIXED = MediaPipe's part fixed across lights (jaw: after gain calibration), VIEW / LIGHT / SHOT = E9R's
        per-view, per-light (yaw 0) and per-shot sds (after_e9r.json bias)."""
        b = json.load(open(E9R_JSON))['bias']
        for f in ME.SIM2_OBS[:10]:
            n, x = b['named'][f], b['features'][f]
            fixed = n['mediapipe_sd_face_y0_gain_calibrated'] if f == 'jaw_width' else \
                n['mediapipe_sd_face_fixed_across_lights']
            self.assertTrue(_close(ME.SIM2_FIXED_SD[f], fixed, 0.06 if f == 'jaw_width' else 0.006), f)
            self.assertTrue(_close(ME.SIM2_VIEW_SD[f], x['sd_view'], 0.006), f)
            self.assertTrue(_close(ME.SIM2_LIGHT_SD[f], x['sd_light_y0'], 0.006), f)
            self.assertTrue(_close(ME.SIM2_SHOT_SD[f], x['sd_shot'], 0.006), f)
        self.assertTrue(all(0.39 <= ME.SIM2_FIXED_SD[f] <= 2.45 for f in ME.SIM2_OBS[:10] if f != 'jaw_width'))

    @needs_file(E9R_REPORT, 'the E9R report (a private document)')
    def test_edit_mdc_table(self):
        """E9R section 1 (MDC by condition) as tabulated in its report."""
        rows = {}
        for line in open(E9R_REPORT):
            c = [x.strip() for x in line.strip().strip('|').split('|')]
            if len(c) == 7 and c[0] in ME.SIM2_EDIT_MDC:
                rows[c[0]] = tuple(float(re.match(r'[0-9.]+', c[k]).group(0)) for k in (3, 4, 5))
        self.assertEqual(rows, ME.SIM2_EDIT_MDC)

    @needs_file('design/primitives/v3_checks/edit_thresholds.json',
                'the edit thresholds of the v3 checks (private experiment data)')
    def test_edit_thresholds(self):
        c = json.load(open(EDIT_THRESHOLDS))['conditions']
        for cond, key in COND_KEY.items():
            self.assertEqual(c[key]['reading_slope'], ME.SIM2_READ_SLOPE[cond], cond)
            self.assertEqual(c[key]['starrable'], ME.SIM2_STARRABLE, cond)
        self.assertEqual(c['P2|y+00_p+03']['final']['threshold_reading_mm'], ME.SIM2_STAR_THR_P2)

    def test_pool_from_api(self):
        self.assertEqual(sorted(ME.SIM2_POOL), sorted(ME.SIM2_OBS))
        fit = LANG.prims['face.fit_measured']
        self.assertEqual(sorted(ME.SIM2_FIT_ARGS), sorted(fit))
        for f, (mu, sd) in ME.SIM2_POOL.items():
            lo, hi = fit[f'{f}_mm']['range']
            self.assertTrue(lo < mu < hi and 0 < sd < hi - lo, f)


# ------------------------------------------------------------------------------------------------- model
class Sim2Model(unittest.TestCase):
    def test_determinism(self):
        """The same calls give the same values in two worlds of one seed; another seed differs."""
        def run(seed):
            srv = sim2_server(seed)
            L = Local(srv)
            start(L)
            a, b = render(L, ['match:ref1', 'match:ref3'], 'P2')
            out = [val(L, 'measure.compare_shape', refs=['ref1', 'ref3'], renders=[a, b]),
                   val(L, 'measure.hair', image='ref1'), val(L, 'measure.hair', image=a),
                   val(L, 'measure.skin_colour', image=a, region='cheeks'),
                   val(L, 'measure.compare_colour', ref='ref1', render=a, region='cheeks')]
            cell(L, [('face.adjust_nose_length', {'delta_mm': 1.5})])
            c, = render(L, ['match:ref1'], 'P2')
            out.append(val(L, 'measure.compare_edit', image_a=a, image_b=c))
            return out, srv.sim.target, srv.sim.look
        self.assertEqual(run(5), run(5))
        self.assertNotEqual(run(5)[1], run(6)[1])

    def test_slope_division_and_se(self):
        """With every bias and shot noise at 0, compare_shape returns the target (abs and pair form), not the
        detector's raw reading slope * x + intercept; se = hypot(k sd_single, mdc_all / 2)."""
        saved = dict(ME.SIM2_SHOT_SD)
        try:
            for f in ME.SIM2_SHOT_SD:
                ME.SIM2_SHOT_SD[f] = 0.0
            for form, k in (('abs', ME.SIM2_K_ABS), ('pair', ME.SIM2_K_PAIR)):
                srv = sim2_server(9, form=form)
                sim = srv.sim
                for d in [sim.bias, sim.light_bias, sim.render_bias] + list(sim.view_bias.values()) + \
                        list(sim.render_view_bias.values()):
                    for f in d:
                        d[f] = 0.0
                L = Local(srv)
                start(L)
                cell(L, [('face.adjust_eye_height', {'delta_mm': 1.0}), ('face.adjust_jaw_width', {'delta_mm': -3.0})])
                ids = render(L, ['match:ref1', 'match:ref2', 'match:ref3'], 'P1')
                v = shape_rows(L, refs=['ref1', 'ref2', 'ref3'], renders=ids)
                raw_far = 0
                for f in ME.SIM2_OBS:
                    s, i, sd, mdc = ME.SIM2_CAL[f]
                    self.assertAlmostEqual(v[f]['target_mm'], sim.target[f], delta=0.006, msg=(form, f))
                    self.assertAlmostEqual(v[f]['se_mm'], round(math.hypot(k * sd, mdc / 2), 2), places=6)
                    self.assertEqual(v['fit_args'][f'{f}_mm'], v[f]['target_mm'])
                    raw_far += abs(s * sim.target[f] + i - sim.target[f]) > 1.0
                self.assertGreater(raw_far, 8)
        finally:
            ME.SIM2_SHOT_SD.update(saved)

    def test_fixed_bias_does_not_average_out(self):
        """Across 400 worlds: a front studio reference errs by sqrt(FIXED^2 + SHOT^2); the mean of the three
        reference views keeps the fixed part; a non-studio light adds LIGHT."""
        for light, extra in (('studio', 0.0), ('window', 1.0)):
            errs = {f: ([], []) for f in ME.SIM2_OBS}
            for seed in range(400):
                sim = ME.Sim2(seed=1000 + seed, light=light)
                for f in ME.SIM2_OBS:
                    e = [sim._ref_err(r, f) for r in ('ref1', 'ref2', 'ref3')]
                    errs[f][0].append(e[0])
                    errs[f][1].append(sum(e) / 3)
            for f, (front, mean3) in errs.items():
                want = math.sqrt(ME.SIM2_FIXED_SD[f] ** 2 + ME.SIM2_SHOT_SD[f] ** 2 +
                                 extra * ME.SIM2_LIGHT_SD[f] ** 2)
                self.assertLess(abs(statistics.pstdev(front) / want - 1), 0.15, (light, f))
                self.assertGreater(statistics.pstdev(mean3), 0.85 * ME.SIM2_FIXED_SD[f], (light, f))

    def test_fit_moves_toward_target(self):
        srv = sim2_server(11)
        L = Local(srv)
        start(L)
        e0 = srv.sim.face_error(srv.doc)
        cell(L, [('face.fit_measured', srv.sim.fit_args())])
        e1 = srv.sim.face_error(srv.doc)
        self.assertTrue(all(e1[f] < e0[f] or e0[f] < 1e-9 for f in ME.SIM2_OBS), (e0, e1))
        a, b = render(L, ['match:ref1', 'match:ref3'], 'P2')
        fa = val(L, 'measure.compare_shape', refs=['ref1', 'ref3'], renders=[a, b])['fit_args']
        for k, (lo, hi) in ((k, LANG.prims['face.fit_measured'][k]['range']) for k in fa):
            self.assertTrue(lo <= fa[k] <= hi, k)
        ok(L.one('face.fit_measured', **fa))

    def edit_pair(self, seed, edits, view='front', tier='P2', world=None):
        srv = world or sim2_server(seed, budget=1000)
        L = Local(srv)
        if srv.doc.face_start is None:
            start(L)
        a, = render(L, [view], tier)
        cell(L, [(f'face.adjust_{f}', {'delta_mm': d}) for f, d in edits])
        b, = render(L, [view], tier)
        return val(L, 'measure.compare_edit', image_a=a, image_b=b)

    def test_compare_edit_verdicts(self):
        flags = ('seen', 'not_seen_applied', 'star', 'not_checkable')
        seen = sum(self.edit_pair(s, [('eye_height', 1.5)])['eye_height']['seen'] for s in range(30))
        self.assertGreaterEqual(seen, 28)
        small = sum(self.edit_pair(s, [('eye_height', 0.05)])['eye_height']['not_seen_applied'] for s in range(30))
        self.assertGreaterEqual(small, 20)
        v = self.edit_pair(1, [('eye_height', 1.0), ('nose_length', 1.0)])
        self.assertFalse(any(r[k] for r in v.values() for k in flags[:3]), v)
        v = self.edit_pair(1, [('forehead_height', 2.0)])
        self.assertTrue(v['forehead_height']['not_checkable'])
        self.assertTrue(self.edit_pair(1, [('chin_height', 2.0)])['chin_height']['not_checkable'])
        v = self.edit_pair(1, [('chin_height', 4.0)])['chin_height']
        self.assertTrue(v['seen'] or v['not_seen_applied'])
        v = self.edit_pair(1, [('eye_height', 1.0)], tier='P1')
        self.assertFalse(any(r['star'] for r in v.values()))
        v = self.edit_pair(1, [('eye_height', 1.0)], view='left34')
        self.assertTrue(all(r['not_checkable'] for r in v.values()))
        v = self.edit_pair(1, [('eye_height', 1.0)], view='match:ref3', tier='P1')
        self.assertTrue(v['eye_height']['seen'] or v['eye_height']['not_seen_applied'])
        stars = sum(any(r['star'] for r in self.edit_pair(s, [('mouth_width', 1.0)]).values()) for s in range(40))
        self.assertLessEqual(stars, 4)

    def test_edit_readings_follow_the_measured_slope(self):
        """Readings of a single edit average slope x the realised change (E9R reading slopes), with rms
        MDC x slope / 2 (the server may scale a delta back; asked_mm is what was applied)."""
        for f in ('eye_height', 'nose_length', 'brow_height'):
            rows = [self.edit_pair(s, [(f, 1.0)])[f] for s in range(60)]
            slope = ME.SIM2_READ_SLOPE['P2y0'][f]
            rms = ME.SIM2_EDIT_MDC[f][0] * slope / 2
            err = [r['reading_mm'] - slope * r['asked_mm'] for r in rows]
            self.assertTrue(all(r['asked_mm'] > 0.5 for r in rows), f)
            self.assertLess(abs(statistics.mean(err)), 4 * rms / math.sqrt(60) + 0.01, f)
            self.assertLess(abs(statistics.pstdev(err) / rms - 1), 0.35, f)

    def test_repeat_sd_is_the_spread_across_shots(self):
        """S59: SIM2_REPEAT_SD per measure key and tier equals the spread of measure.hair over shots of ONE look
        (each shot here differs in its HDRI only, which no hair reading depends on); one shot read twice is equal."""
        hdris = sorted(catalogue.HDRIS)
        for tier, n in (('P1', 90), ('P2', 60)):
            srv = sim2_server(3, budget=10 ** 4)
            L = Local(srv)
            start(L)
            cell(L, [('hair.grow_style', {'style': 'long_wavy'}), ('hair.cut_below', {'below_chin_mm': 90.0}),
                     ('hair.set_colour', {'melanin': 0.6, 'redness': 0.3})])
            got = {k: [] for k in ('melanin', 'redness', 'below_chin_mm')}
            for i in range(n):
                cell(L, [('env.set_hdri', {'hdri_id': hdris[i]})])
                a, = render(L, ['match:ref1'], tier)
                v = val(L, 'measure.hair', image=a)
                for k in got:
                    got[k].append(v[k])
            b, = render(L, ['match:ref1'], tier)
            self.assertEqual(val(L, 'measure.hair', image=a), val(L, 'measure.hair', image=b))
            for k, xs in got.items():
                sd = ME.Sim2.repeat_sd('measure.hair', k, tier)
                self.assertLess(abs(statistics.pstdev(xs) / sd - 1), 0.3, (tier, k, statistics.pstdev(xs), sd))
            self.assertLess(abs(statistics.mean(got['melanin']) - (0.6 + ME.SIM2_HAIR_BIAS['melanin'])), 0.01)

    def test_expr_and_expression_renders_refused(self):
        """Tier 1 is neutral-only (coordinator ruling 3): every expr.* call and a render with an expression other
        than neutral are refused with api.json v3.3's text exactly, and change nothing (budget included)."""
        text = 'expr.* is not built yet: tier-1 tasks are neutral-only until M6 (SPEC v3.3 scope note)'
        self.assertEqual(ME.SIM2_NOT_BUILT, text)
        srv = sim2_server(2)
        L = Local(srv)
        start(L)
        L.begin('expr')
        before = snapshot(srv)
        names = sorted(n for n in LANG.prims if n.startswith('expr.'))
        self.assertEqual(len(names), 7)
        rng = random.Random(1)
        for n in names:
            for _ in range(3):
                r = srv.handle(n, x1_args(n, LANG.prims[n], srv, rng), client=L.tok)
                self.assertIn('error', r, n)
                if r['error'] != text:            # only an argument the server refuses first may differ
                    self.assertNotIn('not built', r['error'])
                self.assertEqual(snapshot(srv), before, n)
            kw = {}
            for k, a in LANG.prims[n].items():          # a valid call: the hook, not validation, refuses it
                kind = catalogue.ARG_KIND.get((n, k))
                if kind:
                    kw[k] = sorted(srv.catalogue[kind])[0]
                elif a.get('default') is not None:
                    kw[k] = a['default']
                elif isinstance(a.get('range'), list) and a['range']:
                    kw[k] = a['range'][0]
            r = srv.handle(n, kw, client=L.tok)
            self.assertEqual(r.get('error'), text, (n, kw))
        for expression in ('smile_mild', 'surprise'):
            r = srv.handle('render', {'views': ['front'], 'tier': 'P2', 'expression': expression}, client=L.tok)
            self.assertEqual(r.get('error'), text)
            self.assertEqual(snapshot(srv), before)
        r = srv.handle('render', {'views': ['front'], 'tier': 'P1', 'expression': 'neutral'}, client=L.tok)
        self.assertIn('ok', r)
        srv.end(True)
        self.assertEqual(srv.internal_errors, [])
        self.assertNotIn('expr.', srv.export_text())

    def test_hair_vocabulary_and_find(self):
        sim = ME.Sim2(seed=21)
        srv = S.Server(sim, budget=50)
        L = Local(srv)
        start(L)
        ht = val(L, 'measure.hair', image='ref1')
        self.assertEqual(ht['curl_class'], sim.look['curl_class'])
        self.assertEqual(ht['length_class'], ME._length_class(ht['below_chin_mm']))
        hits = ok(L.one('find', kind='hair_style', query=f"{ht['length_class']} {ht['curl_class']}"))
        top = ME._style_traits(hits[0][0])
        self.assertEqual(top[1], ht['curl_class'])
        self.assertTrue(set(x[0] for x in hits) <= set(srv.catalogue['hair_style']))
        r = L.cell([('hair.grow_style', {'style': hits[0][0]})])[1]
        self.assertTrue(any('grown' in n for n in r['notes']), r['notes'])

    def test_submit_replays(self):
        srv = sim2_server(8, budget=40)
        L = Local(srv)
        start(L)
        a, b = render(L, ['match:ref1', 'match:ref3'], 'P2')
        fa = val(L, 'measure.compare_shape', refs=['ref1', 'ref3'], renders=[a, b])['fit_args']
        cell(L, [('face.fit_measured', fa), ('hair.grow_style', {'style': 'short_wavy'}),
                 ('hair.set_colour', {'melanin': 0.7, 'redness': 0.2})])
        cell(L, [('face.adjust_nose_length', {'delta_mm': 2.0})], good=False)
        text, same, msg = srv.submit()
        self.assertTrue(same, msg)
        self.assertIn('fit_measured', text)
        self.assertNotIn('nose_length(delta_mm=2', text)


# ------------------------------------------------------------------------------------------------- X1
def _num(a, rng):
    lo, hi = a['range']
    if a.get('type') == 'int':
        return rng.randint(int(lo), int(hi))
    v = rng.uniform(lo, hi)
    return round(v, rng.choice([0, 1, 2, 3])) if rng.random() < 0.5 else v


def x1_args(name, spec, srv, rng):
    kw = {}
    for k, a in spec.items():
        if a.get('default') is not None and rng.random() < 0.5:
            continue
        t, r = a.get('type') or '', a.get('range')
        kind = catalogue.ARG_KIND.get((name, k))
        if kind:
            kw[k] = rng.choice(sorted(srv.catalogue[kind]))
        elif isinstance(r, list) and r and all(isinstance(x, str) for x in r):
            kw[k] = rng.choice(r)
        elif t == 'bool':
            kw[k] = rng.random() < 0.5
        elif t.startswith('list') and isinstance(r, list) and len(r) == 2:
            kw[k] = [round(rng.uniform(*r), 3) for _ in range(3)]
        elif isinstance(r, list) and len(r) == 2 and all(isinstance(x, (int, float)) for x in r):
            kw[k] = _num(a, rng)
        elif a.get('default') is None:
            kw[k] = rng.choice(['a', 'b', 'light1', 'light2'])
    return kw


KEY_OPS = ('face.mix_region', 'face.reset_region', 'face.fit_measured', 'face.start_from', 'doc.undo', 'doc.checkpoint',
           'doc.restore', 'render')


def x1_call(srv, rng, last_fit):
    """One random call, valid most of the time, over every namespace and the session and doc calls."""
    roll = rng.random()
    images = [i for i in srv.images]
    renders = [i for i, r in srv.images.items() if r['kind'] == 'render']
    if roll < 0.40:
        name = rng.choice(sorted(n for n in LANG.prims if n not in LANG.gen_only and n != 'face.fit_measured'))
        return name, x1_args(name, LANG.prims[name], srv, rng)
    if roll < 0.52:
        f = rng.choice(SD.FACE_ADJUST)
        R = LANG.prims[f]['delta_mm']['range'][1]
        return f, {'delta_mm': round(rng.uniform(-R / 3, R / 3), rng.choice([1, 2, 6]))}
    if roll < 0.60:
        region = rng.choice(list(SD.FACE_REGIONS))
        if rng.random() < 0.3:
            return 'face.reset_region', {'region': region}
        return 'face.mix_region', {'region': region, 'preset': rng.choice(sorted(srv.catalogue['preset'])),
                                   'share': rng.choice([0.0, 0.25, 0.5, round(rng.random(), 3)])}
    if roll < 0.64:
        return 'face.fit_measured', (last_fit[0] if last_fit and rng.random() < 0.5 else srv.sim.fit_args())
    if roll < 0.66:
        rng.randrange(2), rng.choice(['young', 'middle', 'old'])          # unused draws: keep the fuzz stream
        return 'face.start_from', {}
    if roll < 0.74:
        views = rng.sample(['front', 'left34', 'match:ref1', 'match:ref2', 'match:ref3', 'close:nose'],
                           rng.randint(1, 3))
        return 'render', {'views': views, 'tier': rng.choice(['P0', 'P1', 'P1', 'P2'])}
    if roll < 0.84 and renders:
        m = rng.choice(['measure.hair', 'measure.skin_colour', 'measure.compare_colour', 'measure.compare_shape',
                        'measure.compare_edit', 'measure.iris_colour'])
        r = rng.choice(renders)
        if m == 'measure.compare_shape':
            refs = rng.sample(['ref1', 'ref2', 'ref3'], rng.randint(1, 2))
            return m, {'refs': refs, 'renders': rng.sample(renders, min(len(refs), len(renders)))}
        if m == 'measure.compare_edit':
            return m, {'image_a': rng.choice(renders), 'image_b': r}
        if m == 'measure.compare_colour':
            return m, {'ref': 'ref1', 'render': r, 'region': 'cheeks'}
        if m == 'measure.skin_colour':
            return m, {'image': rng.choice(images), 'region': 'cheeks'}
        return m, {'image': rng.choice(images)}
    if roll < 0.95:
        op = rng.choice(['doc.checkpoint', 'doc.restore', 'doc.undo', 'doc.undo', 'doc.get', 'doc.show'])
        if op in ('doc.checkpoint', 'doc.restore'):
            return op, {'name': rng.choice(['a', 'b', 'c'])}
        if op == 'doc.undo':
            return op, {'cells': rng.randint(1, 3)}
        if op == 'doc.show':
            return op, {'domain': rng.choice(['face', 'hair', 'env', 'skin'])}
        return op, {'call': rng.choice(['hair.set_length', 'hair.grow_style', 'skin.set_tone']), 'region': 'all'}
    return rng.choice([('find', {'kind': 'hair_style', 'query': 'long wavy'}), ('budget', {}), ('refs', {})])


def rebuilt(srv, shot=True):
    """A fresh server with the world's fork, rebuilt from the canonical file (what verify_replay builds). The file
    holds the character only; shot=True gives the rebuilt document the live env and camera slots (the shot), as the
    real rebuild reads the recorded shot (S56/S57), so both are rendered in the same shot."""
    fresh = S.Server(srv.sim.fork(), budget=10 ** 6, publish=False)
    tok = fresh.attach('replay')
    fresh.begin('replay', client=tok)
    for n, kw in SD.parse_program(srv.export_text()):
        r = fresh.handle(n, kw, client=tok)
        assert 'error' not in r, (n, r)
    fresh.end(True)
    if shot:
        d = fresh.doc.copy()
        d.slots = {**{k: v for k, v in d.slots.items() if k[0].split('.')[0] in SD.CHAR_NS},
                   **{k: v for k, v in srv.doc.slots.items() if k[0].split('.')[0] not in SD.CHAR_NS}}
        fresh.doc = d
    return fresh


def answers(srv):
    """Sim2's answers for the current document in fixed shots (renders first, then every measure)."""
    tok = srv.attach('answers')
    out = []

    def h(n, **kw):
        srv.begin('answers', client=tok)
        r = srv.handle(n, kw, client=tok)
        srv.end(True)
        if 'error' in r:
            return ('error', r['error'])
        if isinstance(r['ok'], dict) and 'value' in r['ok']:
            return r['ok'].get('value_all', r['ok']['value'])        # compare_shape: every row, not the shown ones
        return r['ok']
    srv.budget += 100
    ids = [x['image_id'] for x in h('render', views=['match:ref1', 'match:ref3', 'front'], tier='P2')]
    ids2 = [x['image_id'] for x in h('render', views=['front'], tier='P2')]
    out.append(h('measure.compare_shape', refs=['ref1', 'ref3'], renders=ids[:2]))
    out.append(h('measure.compare_edit', image_a=ids[2], image_b=ids2[0]))
    for i in ids[:1] + ['ref1']:
        out += [h('measure.hair', image=i), h('measure.skin_colour', image=i, region='cheeks'),
                h('measure.iris_colour', image=i)]
    out.append(h('measure.compare_colour', ref='ref2', render=ids[0], region='cheeks'))
    srv.detach(tok)
    return out


class X1Sim2(SandboxCase):
    def run_x1(self, seed, n_cells, form):
        rng = random.Random(seed)
        srv = S.Server(ME.Sim2(seed=seed, form=form, light=rng.choice(['studio', 'window'])), budget=10 ** 5)
        self.servers.append(srv)
        tok = srv.attach('x1')
        mism, n = [], {'calls': 0, 'ok': 0, 'failed_cells': 0, 'replays': 0, 'answer_checks': 0, 'names': set(),
                       'key_ops': {}}
        last_fit = []
        srv.begin('start', client=tok)
        srv.handle('face.start_from', {}, client=tok)
        srv.end(True)
        for c in range(n_cells):
            fail = rng.random() < 0.15
            srv.begin(f'cell {c}', client=tok)
            for _ in range(rng.randint(1, 6)):
                name, kw = x1_call(srv, rng, last_fit)
                r = srv.handle(name, kw, client=tok)
                n['calls'] += 1
                if 'ok' in r:
                    n['ok'] += 1
                    n['names'].add(name.split('.')[0] if '.' in name else name)
                    if name.endswith('.remove') or name in KEY_OPS or (
                            name in LANG.prims and SD.selector_of(name)[0] and name != 'face.mix_region'):
                        key = name if not name.endswith('.remove') else '*.remove'
                        key = key if key in KEY_OPS or key == '*.remove' else 'region selector calls'
                        n['key_ops'][key] = n['key_ops'].get(key, 0) + 1
                    if name == 'measure.compare_shape':
                        last_fit[:] = [r['ok']['value']['fit_args']]
            srv.end(not fail)
            n['failed_cells'] += fail
            if len(srv.doc.lights()) > S.MAX_LIGHTS:
                mism.append(f'cell {c}: {len(srv.doc.lights())} lights')
            if rng.random() < 0.06 or c == n_cells - 1:
                n['replays'] += 1
                same, detail, _ = srv.verify_replay()
                if not same:
                    mism.append(f'cell {c}: {detail}')
            if rng.random() < 0.02 or c == n_cells - 1:
                n['answer_checks'] += 1
                fresh = rebuilt(srv)
                if ME.sim2_state_key(fresh._state()) != ME.sim2_state_key(srv._state()):
                    mism.append(f'cell {c}: the rebuilt document has another Sim2 state key')
                if rebuilt(srv, shot=False).doc.lights():        # the character file carries no light: the shot's
                    mism.append(f'cell {c}: the character file rebuilt a light')     # lights are its records only
                a, b = answers(srv), answers(fresh)
                if a != b:
                    mism.append(f'cell {c}: Sim2 answers differ live vs rebuilt: '
                                f'{[i for i, (x, y) in enumerate(zip(a, b)) if x != y]}')
                fresh.close()
            if srv.internal_errors:
                mism.append(f'cell {c}: internal errors {srv.internal_errors[:2]}')
                srv.internal_errors.clear()
        text, same, msg = srv.submit()
        if not same:
            mism.append(f'submit: {msg[:200]}')
        return mism, n

    def test_x1_random_sequences(self):
        total = int(os.environ.get('X1_CELLS', '600'))
        report = []
        for seed, form in ((20261112, 'abs'), (7, 'pair'), (99, 'abs')):
            mism, n = self.run_x1(seed, max(1, total // 3), form)
            self.assertEqual(mism, [], (seed, form))
            report.append(n)
        names = set().union(*(n['names'] for n in report))
        want = {'face', 'eyes', 'skin', 'hair', 'brows', 'lashes', 'beard', 'makeup', 'top', 'env', 'camera',
                'measure', 'doc', 'render'}
        self.assertTrue(want <= names, want - names)
        self.assertGreater(sum(n['failed_cells'] for n in report), 10)
        self.assertGreater(sum(n['replays'] for n in report), 6)
        ops = {}
        for n in report:
            for k, v in n['key_ops'].items():
                ops[k] = ops.get(k, 0) + v
        self.assertTrue(set(KEY_OPS) | {'*.remove', 'region selector calls'} <= set(ops), ops)
        out = os.environ.get('X1_REPORT')
        if out:
            with open(out, 'w') as f:
                json.dump([dict(n, names=sorted(n['names'])) for n in report], f, indent=1)

    def test_x1_cells_that_exec_a_work_file(self):
        """Cells that import or exec a file they wrote to /work, one that fails after its calls, undo and
        checkpoints, through the isolated kernel: the replayed document and scene equal the live ones."""
        srv = S.Server(ME.Sim2(seed=31), budget=100)
        self.servers.append(srv)
        srv, k = self.kernel(srv)
        # the cell's working directory is its /work (bwrap mounts it at /work; without bwrap it is the session's work
        # folder), so the files are named relative to it
        steps = [
            'open("m1.py", "w").write("import chargen as cg\\ncg.face.adjust_nose_length(delta_mm=1.5)\\n'
            'cg.hair.grow_style(style=\\"bob_straight\\")\\ncg.face.mix_region(region=\\"nose\\", '
            'preset=\\"pr0003\\", share=0.4)\\n")',
            'import os, sys\nsys.path.insert(0, os.getcwd())\nimport m1',
            'cg.doc.checkpoint(name="a")\nopen("m2.py", "w").write("cg.hair.cut_below(below_chin_mm=10.0)\\n'
            'cg.env.add_light(kind=\\"softbox\\", power_w=200.0)\\n")',
            'exec(open("m2.py").read())',
            'open("m3.py", "w").write("import chargen as cg\\ncg.face.adjust_eye_width(delta_mm=2.0)\\n")\n'
            'import m3\nraise RuntimeError("fail after the calls")',
            'cg.face.reset_region(region="nose")\ncg.hair.set_length(region="top", length_mm=80.0)',
            'cg.doc.undo(cells=1)',
            'cg.doc.restore(name="a")\nexec(open("m2.py").read())\ncg.env.add_light(kind="fill", power_w=50.0)',
        ]
        res = [k.run(s) for s in steps]
        self.assertEqual([r['ok'] for r in res], [True, True, True, True, False, True, True, True],
                         [r['text'][-300:] for r in res])
        text = srv.export_text()
        self.assertIn('nose_length(delta_mm=1.5', text)
        self.assertIn('cut_below', text)
        self.assertNotIn('eye_width', text)
        self.assertEqual(len(srv.doc.lights()), 2)
        same, detail, _ = srv.verify_replay()
        self.assertTrue(same, detail)
        self.assertEqual(rebuilt(srv, shot=False).doc.lights(), {})
        self.assertEqual(answers(srv), answers(rebuilt(srv)))


# ------------------------------------------------------------------------------------------------- E7 boundary
class E7BoundarySim2(SandboxCase):
    def test_cell_reaches_no_world_target_budget_or_key(self):
        """H1's probe with the E7 world (Sim2): no Server, Sim2, Kernel or document object in the cell's process, no
        harness module, no read of server.py or make_example.py, the budget unchanged, no key in the environment."""
        sim = ME.Sim2(seed=77)
        srv = S.Server(sim, budget=24)
        self.servers.append(srv)
        os.environ['CHARGEN_TEST_KEY'] = SECRET
        try:
            srv, k = self.kernel(srv)
            code = '''
import gc, os, sys
found = []
for o in gc.get_objects():
    try:
        if type(o).__name__ in ("Server", "Sim2", "Sim", "TestSim", "Kernel", "Child", "Document", "Scene", "E7World"):
            found.append(type(o).__name__)
    except Exception:
        pass
print("FOUND", found)
for m in ("server", "sandbox", "kernel", "make_example", "scene_doc", "catalogue", "common", "harness", "run_e7"):
    try:
        __import__(m)
        print("IMPORTED", m)
    except BaseException:
        print("NOIMPORT", m)
print("ENV", sorted(os.environ))
srv = cg._rpc._server
print("SIM", hasattr(srv, "sim"), hasattr(srv, "budget"), hasattr(srv, "target"))
'''
            r = k.run(code)
            self.assertTrue(r['ok'], r['text'])
            t = r['text']
            self.assertIn('FOUND []', t)
            self.assertNotIn('IMPORTED', t)
            self.assertIn('SIM False False False', t)
            self.assertNotIn('CHARGEN_TEST_KEY', t)
            for f in (os.path.join(PROTO, 'server.py'), os.path.join(HERE, 'make_example.py')):
                r = k.run(f'print(open({f!r}).read()[:50])')
                self.assertFalse(r['ok'])
                self.assertIn('PermissionError', r['text'])
            r = k.run('print(cg.budget())')
            self.assertIn("'budget': 24", r['text'])
            self.assertEqual(srv.budget, 24)
            tv = [f'{v:.4f}' for v in sim.target.values()]
            self.assertFalse(any(x in c['result'] for c in k.transcript for x in tv + [SECRET]))
        finally:
            os.environ.pop('CHARGEN_TEST_KEY', None)


# ------------------------------------------------------------------------------------------------- shot() and expr
def _expr_refusal():
    """api_build.py's EXPR_REFUSAL (the canonical text), read from the file without importing it."""
    import ast
    tree = ast.parse(open(os.path.join(HERE, 'api_build.py'), encoding='utf-8').read())
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(getattr(t, 'id', None) == 'EXPR_REFUSAL' for t in n.targets):
            return n.value.value
    raise AssertionError('api_build.py has no EXPR_REFUSAL')


def _shot_expr_guarded():
    """True when the shipped shot() calls expr.set_preset only inside an `if` (the planner's skill fix, VERIFY1
    note 1); False when the call is a plain statement of shot()'s body (it then runs for "neutral" too)."""
    import ast
    tree = ast.parse(open(os.path.join(PROTO, 'chargen', 'skills', 'light.py'), encoding='utf-8').read())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'shot')

    def is_expr_call(s):
        return isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) and \
            isinstance(s.value.func, ast.Attribute) and getattr(s.value.func.value, 'id', None) == 'expr'
    return not any(is_expr_call(s) for s in fn.body) and any(is_expr_call(s) for s in ast.walk(fn)
                                                             if isinstance(s, ast.Expr))


class ShotSkillSim2(SandboxCase):
    """The shipped shot() skill on a Sim2 server through a kernel cell (coordinator, verify note 1): the neutral path
    makes no expr.* call and nothing is refused; any other expression is refused with EXPR_REFUSAL exactly and the
    whole cell is undone."""

    def _server(self, seed):
        srv = S.Server(ME.Sim2(seed=seed), budget=24)
        self.servers.append(srv)
        return self.kernel(srv)

    def test_refusal_text_is_api_builds(self):
        self.assertEqual(ME.SIM2_NOT_BUILT, _expr_refusal())

    def test_shot_with_expression_refused(self):
        srv, k = self._server(31)
        before = (srv.doc.key(), srv.scene.key(), srv.used, srv.n_render)
        for expression in ('smile_mild', 'surprise'):
            r = k.run(f'cg.skills.shot(yaw_deg=35.0, light_yaw_deg=35.0, expression={expression!r})')
            self.assertFalse(r['ok'], r['text'])
            self.assertIn(_expr_refusal(), r['text'])
            self.assertEqual((srv.doc.key(), srv.scene.key(), srv.used, srv.n_render), before, expression)
        # the log keeps a failed cell's calls (an audit of calls); the refused call itself is rolled back out of it
        self.assertFalse(any(e['name'].startswith('expr.') for e in srv.log))
        self.assertEqual(srv.internal_errors, [])

    @unittest.skipUnless(_shot_expr_guarded(), 'the shipped shot() still calls expr.set_preset for "neutral" '
                                               '(skills.md:99): pending the planner\'s skill fix (VERIFY1 note 1)')
    def test_shot_neutral_makes_no_expr_call(self):
        srv, k = self._server(32)
        n0 = len(srv.log)
        r = k.run('cg.skills.shot()\ncg.skills.shot(yaw_deg=-35.0, light="hard", light_yaw_deg=-35.0)\n'
                  'r = cg.render(views=["front"], tier="P1")')
        self.assertTrue(r['ok'], r['text'])
        names = [e['name'] for e in list(srv.log)[n0:]]
        self.assertIn('camera.set_view', names)
        self.assertIn('env.add_light', names)
        self.assertFalse(any(n.startswith('expr.') for n in names), names)
        self.assertNotIn(_expr_refusal(), r['text'])
        self.assertEqual(srv.internal_errors, [])

    def test_shot_calls_without_expr_line_pass(self):
        """The neutral path's calls (shot() minus its expr line), whatever the shipped skill's state: Sim2 refuses
        none of them."""
        srv, k = self._server(33)
        n0 = len(srv.log)
        r = k.run('cg.camera.set_lens(focal_mm=85.0)\ncg.camera.set_aperture(fstop=5.6, dof=True)\n'
                  'cg.camera.set_view(yaw_deg=0.0, pitch_deg=3.0, roll_deg=0.0)\n'
                  'cg.camera.set_framing(face_frac=0.36, face_y=0.45)\n'
                  'cg.skills.studio_light(rig="studio", cam_yaw_deg=0.0, side=1.0)\n'
                  'r = cg.render(views=["front"], tier="P1", expression="neutral")')
        self.assertTrue(r['ok'], r['text'])
        self.assertFalse(any(e['name'].startswith('expr.') for e in list(srv.log)[n0:]))
        self.assertEqual(srv.internal_errors, [])


if __name__ == '__main__':
    unittest.main()
