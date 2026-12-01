"""P5 pure tests of the eyes part's authority side (prim/eyes.py), the worker's plain-Python checks (worker.py: the
eyes spec, BUILT, VERSION, render's UNKNOWN refusal), the api files (api_build.py -> api.json, cheat sheets) and
x1_expected/p5.json. P5 PREREG draft 2 §8.1 (S-1 .. S-18; S-21, the 12:59 must's start row, on the rebase). chargen
scene_server, 15 Nov 2026. Plain Python, no Blender; under 60 s. Reads D: (the pattern index) where named; those
tests skip without D:.

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_eyes_pure_test.py

Seeds and ids (P5 block 20261500-20261599; draft 2 §8.7): S-5 cids "p5_s5_kkkk" (salt 'iris_v1'), S-15 draw_iris
seeds 20261550-20261552 with episode ids "p5_s15_kkkk". mh_look/mh_eyes.py is pure Python at import (hashlib, math,
os), so it is imported here.
"""
import ast
import json
import math
import os
import re
import stat
import sys
import tempfile
import unittest

for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
sys.dont_write_bytecode = True

TESTS = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(TESTS)
ROOT = os.path.dirname(SS)
PRIMS = os.path.join(ROOT, 'design', 'primitives')
for _p in (SS, os.path.join(PRIMS, 'proto'), PRIMS):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if os.path.join(ROOT, 'mh_look') not in sys.path:
    sys.path.append(os.path.join(ROOT, 'mh_look'))
if ROOT not in sys.path:
    sys.path.append(ROOT)

import cache as C  # noqa: E402
import worker as WK  # noqa: E402          (plain-Python parts only)
from prim import eyes as E  # noqa: E402
from prim import skin as SKIN  # noqa: E402
import scene_doc as SD  # noqa: E402
import mh_eyes as ME  # noqa: E402
from testneeds import file_reason, needs_file, needs_modules  # noqa: E402

API = os.path.join(PRIMS, 'api.json')
PATTERNS_DIR = '/data/chargen_data/metahuman/lib_2026-11-10/mh_lib/eyes/patterns'
HAVE_D = os.path.isfile(os.path.join(PATTERNS_DIR, E.INDEX_FILE))


def api():
    with open(API) as f:
        return json.load(f)


def api_rows():
    return {p['name']: p for p in api()['primitives'] if p['namespace'] == 'eyes'}


def nondefault(key):
    """A value inside the range that is not the default."""
    if key == 'pattern':
        return 'Iris004'
    lo, hi = E.RANGES[key]
    d = E.DEFAULTS[key]
    v = lo + 0.37 * (hi - lo)
    return v if v != d else lo + 0.61 * (hi - lo)


def doc_of(calls):
    """A scene_doc Document with the calls applied as the proto applies them (canonical selector, slot merge)."""
    d = SD.Document(sums=True)
    for i, (n, kw) in enumerate(calls):
        d.apply(n, SD.canon(n, dict(kw)), i + 1)
    return d


def table_fixture():
    return {n: f'{i:064x}' for i, n in enumerate(E.PATTERNS, 1)}


def keyed(slots, gen=None, table=None):
    face = {'template': 'topo:L2_1048', 'rest_sha256': None, 'source': None}
    return dict(C.with_keys({'face': face, 'eyes': E.eyes_spec(slots, gen or {}, table)}))


class Rows(unittest.TestCase):
    def test_s01_rows_equal_api(self):
        """S-1: ROWS = api.json's eye rows (args, types, ranges, defaults, enum); set_eye_occlusion's args =
        api.json generator_only; the replies are {ok}; the pupil row carries the tier1 refusal, word for word."""
        rows = api_rows()
        self.assertEqual(sorted(rows), sorted(list(E.ROWS) + list(E.REFUSED_ROWS)))
        for row, pairs in E.ROWS.items():
            args = {a['name']: a for a in rows[row]['args']}
            self.assertEqual([a for a, _ in pairs], [a['name'] for a in rows[row]['args']], row)
            self.assertEqual(rows[row]['returns'], '{ok}', row)
            self.assertEqual(rows[row].get('tier1', 'yes'), 'yes', row)
            for arg, key in pairs:
                a = args[arg]
                self.assertEqual(a['default'], E.DEFAULTS[key], (row, arg))
                if key == 'pattern':
                    self.assertEqual(a['type'], 'enum')
                    self.assertEqual(a['range'], [E.OWN] + list(E.PATTERNS))
                else:
                    self.assertEqual(a['type'], 'float', (row, arg))
                    self.assertEqual(tuple(a['range']), E.RANGES[key], (row, arg))
        self.assertEqual(sorted(E.KEYS), sorted(k for p in E.ROWS.values() for _, k in p))
        gen = {g['name']: g for g in api()['generator_only']}
        occ = {a['name']: a for a in gen[E.OCC_CALL]['args']}
        self.assertEqual(tuple(occ), E.OCC_ARGS)
        for k in E.OCC_ARGS:
            self.assertEqual(tuple(occ[k]['range']), E.OCC_RANGE)
            self.assertEqual(occ[k]['default'], E.OCC_DEFAULT[k])
        pupil = rows['eyes.set_pupil_diameter']
        m = re.search(r'refused with "([^"]+)"', pupil['tier1'])
        self.assertTrue(pupil['tier1'].startswith('not built until M1b'))
        self.assertEqual(m.group(1), E.PUPIL_REFUSAL)
        # Q10: the topo refusal of an eye row, word for word (it holds m0_refusal_test's 'not built yet')
        self.assertEqual(E.NOT_ON_TEMPLATE, '{name}: not built on this template (not built yet without an eye map; the MetaHuman template builds the eyes)')
        self.assertIn('not built yet', E.NOT_ON_TEMPLATE)

    def test_s02_defaults_only_equals_no_call(self):
        """S-2: per row, a defaults-only call and no call give equal resolved values, specs and keys."""
        base = keyed({})
        for row, pairs in E.ROWS.items():
            d = doc_of([(row, {a: E.DEFAULTS[k] for a, k in pairs})])
            self.assertIn((row, ()), d.slots)
            self.assertEqual(E.resolve(d.slots), E.resolve({}), row)
            self.assertEqual(keyed(d.slots)['eyes']['key'], base['eyes']['key'], row)
            for a, k in pairs:                      # one argument alone, at its default
                d1 = doc_of([(row, {a: E.DEFAULTS[k]})])
                self.assertEqual(keyed(d1.slots)['eyes']['key'], base['eyes']['key'], (row, a))

    def test_s03_each_row_changes_only_its_keys(self):
        """S-3: each argument moves only its own parameter; every other stays the default; the key changes. A partial
        call keeps the arguments it leaves out (the slot merge)."""
        tab = table_fixture()
        base = E.resolve({})
        for row, pairs in E.ROWS.items():
            for a, k in pairs:
                d = doc_of([(row, {a: nondefault(k)})])
                r = E.resolve(d.slots)
                self.assertEqual({x for x in E.KEYS if r[x] != base[x]}, {k}, (row, a))
                self.assertNotEqual(keyed(d.slots, table=tab)['eyes']['key'], keyed({})['eyes']['key'])
            if len(pairs) == 2:
                (a0, k0), (a1, k1) = pairs
                d = doc_of([(row, {a0: nondefault(k0), a1: nondefault(k1)}), (row, {a1: E.DEFAULTS[k1]})])
                r = E.resolve(d.slots)
                self.assertEqual((r[k0], r[k1]), (nondefault(k0), E.DEFAULTS[k1]), row)

    def test_s04_defaults_and_world_equal_the_generator(self):
        """S-4: api defaults = mh_eyes.IRIS_DEFAULTS; the world constants = IRIS_DEFAULTS', OCC_DEFAULTS' and
        WET_DEFAULTS' (pinned both ways, so drift on either side fails); the occlusion defaults = OCC_DEFAULTS."""
        for k in E.KEYS:
            g = 'pattern_map' if k == 'pattern' else k
            want = None if k == 'pattern' else E.DEFAULTS[k]
            self.assertEqual(ME.IRIS_DEFAULTS[g], want, k)
        world = {k for k in ME.IRIS_DEFAULTS if k not in E.KEYS and k != 'pattern_map'} - {'category'}
        self.assertEqual(world, set(E.WORLD_IRIS))
        for k in world:
            self.assertEqual(ME.IRIS_DEFAULTS[k], E.WORLD_IRIS[k], k)
        self.assertEqual(dict(E.WORLD_OCC, **E.OCC_DEFAULT), ME.OCC_DEFAULTS)
        self.assertEqual(E.WORLD_WET, ME.WET_DEFAULTS)
        self.assertEqual(E.iris_params({'iris': E.resolve({})}, None),
                         {k: v for k, v in ME.IRIS_DEFAULTS.items() if k != 'category'})
        self.assertEqual(E.occlusion_params({'occlusion': dict(E.OCC_DEFAULT)}), ME.OCC_DEFAULTS)

    def test_s05_sampler_draws_inside_api_ranges(self):
        """S-5: 4,000 sample_iris draws (the generator's look.iris form: salt iris_v1, the 9 patterns, tones T1-T4)
        all map inside api.json's ranges, so the converter's calls need no clamp."""
        n = 0
        for k in range(4000):
            tone = E.IRIS_TONES[k % 4]
            cat, p = ME.sample_iris(f'p5_s5_{k:04d}', tone, patterns=list(E.PATTERNS))
            for key in E.KEYS:
                v = p['pattern_map'] if key == 'pattern' else p[key]
                E._check(key, v)                  # raises outside the range
                n += 1
            self.assertEqual(p['prior_group'], tone)
        self.assertEqual(n, 4000 * len(E.KEYS))

    def test_s06_refusals(self):
        """S-6: resolve refuses an eye row the real server does not build (the pupil row), an unknown argument, a
        value outside the range, a non-number, an unknown pattern; the proto refuses an unknown pattern as an enum
        value before any of it."""
        R = E.EyesRefused
        with self.assertRaises(R):
            E.resolve({('eyes.set_pupil_diameter', ()): {'mm': 4.0}})
        with self.assertRaises(R):
            E.resolve({('eyes.set_iris_melanin', ()): {'od550': 1.0, 'oops': 1}})
        for bad in (6.0001, -0.1, float('nan'), float('inf'), True, '1.0', None):
            with self.assertRaises(R, msg=repr(bad)):
                E.resolve({('eyes.set_iris_melanin', ()): {'od550': bad}})
        with self.assertRaises(R):
            E.resolve({('eyes.set_iris_pattern', ()): {'pattern': 'Iris010'}})
        import dsl
        with self.assertRaises(dsl.DSLError):
            dsl.check_value(SD.LANG.prims['eyes.set_iris_pattern']['pattern'], 'Iris010', 'eyes.set_iris_pattern')
        with self.assertRaises(R):                     # a named pattern needs the table
            E.eyes_spec({('eyes.set_iris_pattern', ()): {'pattern': 'Iris001'}}, {}, None)

    def test_s07_set_eye_occlusion_values(self):
        """S-7: world.set_eye_occlusion's values: a defaults-only call is no call (None); a partial call keeps the
        other value; out of range is refused, never clamped; the eyes spec follows gen and its key changes."""
        self.assertIsNone(E.occlusion_set(None, {'top_strength': 0.8, 'bottom_strength': 0.25}))
        self.assertIsNone(E.occlusion_set(None, {'top_strength': 0.8}))
        v = E.occlusion_set(None, {'top_strength': 0.0})
        self.assertEqual(v, {'top_strength': 0.0, 'bottom_strength': 0.25})
        self.assertEqual(E.occlusion_set(v, {'bottom_strength': 0.0}), {'top_strength': 0.0, 'bottom_strength': 0.0})
        self.assertIsNone(E.occlusion_set(v, {'top_strength': 0.8}))
        for bad in ({'top_strength': 1.0001}, {'bottom_strength': -1e-9}, {'top_strength': float('nan')},
                    {'top_strength': True}, {'top_strength': '0.5'}, {'middle': 0.5}, {}):
            with self.assertRaises(E.EyesRefused, msg=repr(bad)):
                E.occlusion_set(None, bad)
        with self.assertRaises(E.EyesRefused):
            E.occlusion_values({E.GEN_KEY: {'top_strength': 2.0, 'bottom_strength': 0.25}})
        k0 = keyed({})['eyes']
        k1 = keyed({}, gen={E.GEN_KEY: v})['eyes']
        self.assertEqual(k1['occlusion'], v)
        self.assertNotEqual(k0['key'], k1['key'])
        self.assertEqual(keyed({}, gen={E.GEN_KEY: None})['eyes']['key'], k0['key'])

    def test_s07b_agent_endpoint_refuses_set_eye_occlusion(self):
        """S-7 (proto): the agent endpoint refuses world.set_eye_occlusion with the proto's words; the document and
        the scene are unchanged."""
        sys.path.insert(0, TESTS)
        from m0_common import Driver, new_server, snapshot
        from unittest import mock
        s, b = new_server()
        before = snapshot(s)
        reached, real = [], getattr(type(b), '_replay_occlusion', None)

        def spy(self_, name, kw, server):                 # the backend turn's own gate (defence in depth) refuses
            reached.append(name)                          # with the same words, so the server's gate is seen by this
            return real(self_, name, kw, server)
        if real is None:                                  # the main diff alone (state A): the proto's gate only
            r = Driver(s).one('world.set_eye_occlusion', top_strength=0.0, bottom_strength=0.0)
        else:
            with mock.patch.object(type(b), '_replay_occlusion', spy):
                r = Driver(s).one('world.set_eye_occlusion', top_strength=0.0, bottom_strength=0.0)
        self.assertEqual(r.get('error'), 'world.set_eye_occlusion is not available to the agent')
        self.assertEqual(reached, [], 'the proto server must refuse before the backend sees the call')
        self.assertEqual(snapshot(s)[:2], before[:2])

    @needs_modules(('jinja2', 'tokenizers'))          # make_example (Sim2) imports both
    def test_s08_find_is_sim2s(self):
        """S-8: find('iris_pattern', q) equals Sim2's answer for every query (the 8-hit cap kept: Q3)."""
        import make_example as M
        for q in ('', 'iris', 'Iris', 'Iris00', '9', 'Iris009', 'x', '00 1', 'Iris001,Iris002', '_'):
            self.assertEqual(E.find(E.PATTERNS, q), M.sim2_find('iris_pattern', q), q)
        self.assertEqual(len(E.find(E.PATTERNS, '')), 8)
        self.assertNotIn('Iris009', [x[0] for x in E.find(E.PATTERNS, '')])
        self.assertEqual(E.find(E.PATTERNS, '9'), [['Iris009', 'iris_pattern Iris009']])


class IrisOff(unittest.TestCase):
    def test_s09_iris_scored(self):
        """S-9: False on every tone until G24's verdict; True on T1-T4 under a fixture verdict; False on a gated deep
        tone even when a verdict names it; an unknown tone and a malformed verdict raise."""
        self.assertIsNone(E.G24_VERDICT)
        for t in E.IRIS_TONES:
            self.assertFalse(E.iris_scored(t))
        v = {'record': 'fixture (not a registered verdict)', 'tones': list(E.IRIS_TONES)}
        for t in E.IRIS_TONES:
            self.assertTrue(E.iris_scored(t, v))
        self.assertFalse(E.iris_scored('T4_deep', {'record': 'fixture', 'tones': ['T1_light']}))
        old = SKIN.DEEP_TONE
        SKIN.DEEP_TONE = ('T5_fixture_deep', 's4')
        try:
            self.assertFalse(E.iris_scored('T5_fixture_deep', dict(v, tones=list(E.IRIS_TONES) + ['T5_fixture_deep'])))
            self.assertFalse(E.iris_scored('T5_fixture_deep'))
        finally:
            SKIN.DEEP_TONE = old
        for bad in ('T5_dark', 't1_light', '', None):
            with self.assertRaises(E.EyesRefused, msg=repr(bad)):
                E.iris_scored(bad, v)
        for bad in ({'tones': ['T1_light']}, {'record': '', 'tones': []}, {'record': 'x', 'tones': 'T1_light'}, 3):
            with self.assertRaises(E.EyesRefused, msg=repr(bad)):
                E.iris_scored('T1_light', bad)

    def test_s10_strict_tone(self):
        """S-10: strict_tone takes IRIS_PRIOR's rows only; a pin on mh_eyes.tone_group's silent fallback."""
        self.assertEqual(E.IRIS_TONES, tuple(ME.IRIS_PRIOR))
        for t in E.IRIS_TONES:
            self.assertEqual(E.strict_tone(t), t)
        for bad in ('T5_dark', 't1_light', 'T5_fixture_deep', '', None, 4):
            with self.assertRaises(E.EyesRefused, msg=repr(bad)):
                E.strict_tone(bad)
        self.assertEqual(ME.tone_group('T5_dark'), 'T2_medium')       # the trap strict_tone guards against


def _prod_files():
    out = []
    for dp, dn, fn in os.walk(SS):
        dn[:] = sorted(d for d in dn if d not in ('tests', '__pycache__', 'x1_expected'))
        out += [os.path.join(dp, f) for f in sorted(fn) if f.endswith('.py')]
    return out


class Static(unittest.TestCase):
    def test_s11_no_cornea_call_in_server_code(self):
        """S-11: no production file of scene_server calls or names apply_cornea, cornea_geometry, cornea_material,
        t_look_cornea or mhc_look.cornea, nor holds the string 'look.cornea' (an AST scan; the scan is shown to
        catch each form on a fixture)."""
        def hits(src):
            out = []
            for n in ast.walk(ast.parse(src)):
                if isinstance(n, ast.Name) and n.id in E.CORNEA_CALLS:
                    out.append(n.id)
                elif isinstance(n, ast.Attribute) and (n.attr in E.CORNEA_CALLS or (
                        n.attr == 'cornea' and isinstance(n.value, ast.Name) and n.value.id == 'mhc_look')):
                    out.append(n.attr)
                elif isinstance(n, ast.Constant) and isinstance(n.value, str) and 'look.cornea' in n.value:
                    out.append('look.cornea')
                elif isinstance(n, (ast.Import, ast.ImportFrom)):
                    out += [a.name for a in n.names if a.name in E.CORNEA_CALLS]
            return out
        for bad in ('me.apply_cornea(h)', 'apply_cornea(h)', 'from mh_eyes import apply_cornea',
                    'mhc_look.cornea(s)', 'x = "look.cornea"', 'f = me.cornea_material'):
            self.assertTrue(hits(bad), bad)
        files = _prod_files()
        self.assertGreaterEqual(len(files), 12)
        self.assertIn(os.path.join(SS, 'prim', 'eyes_build.py'), files)
        for p in files:
            with open(p) as f:
                self.assertEqual(hits(f.read()), [], p)

    def test_s11b_fixture_never_in_production(self):
        """S-11b (Q3 must, 20:50): no production file uses the test fixture's eye material (mh_parts, eye_material) or
        makes its UV map (uv_layers.new), except inside test-only 'stub' template code. On the bb908f3 rebase: the one
        UV-map creation in production is P6's stub template (Q27: worker._topo_head under `if uvs:`, reached only as
        load_template('stub') with --test-stub), pinned here as the only site; reading a template's own UV map by
        name (P6's skin chain on the MetaHuman template) is not the fixture. The Blender half (B-14) checks a topo
        head has neither."""
        def is_new_uv(n):
            return (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'new' and
                    isinstance(n.func.value, ast.Attribute) and n.func.value.attr == 'uv_layers')

        def hits(src, sites=None):
            out = []

            def walk(n, stub, fn):
                if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                    fn, stub = n.name, stub or 'stub' in n.name.lower()
                if isinstance(n, ast.Name) and n.id in ('mh_parts', 'eye_material'):
                    out.append(n.id)
                elif isinstance(n, ast.Attribute) and n.attr in ('eye_material',):
                    out.append(n.attr)
                elif isinstance(n, (ast.Import, ast.ImportFrom)) and any(
                        a.name in ('mh_parts', 'eye_material') for a in n.names):
                    out.append('import')
                elif not stub and is_new_uv(n):
                    if sites is None:
                        out.append('uv_layers.new')
                    else:
                        sites.append((fn, n.lineno))
                for c in ast.iter_child_nodes(n):
                    walk(c, stub, fn)
            walk(ast.parse(src), False, '')
            return out
        for bad in ('import mh_parts', 'mh_parts.eye_material(m, P, i, "x")', 'me.uv_layers.new(name="DiffuseUV")',
                    'def build(me):\n    me.data.uv_layers.new(name="DiffuseUV")'):
            self.assertTrue(hits(bad), bad)
        self.assertEqual(hits('def _stub_head():\n    me.uv_layers.new(name="DiffuseUV")'), [])
        self.assertEqual(hits('uv = [u.name for u in me.uv_layers]\nif "DiffuseUV" in uv:\n    m = "DiffuseUV"'), [])
        made = []
        for p in _prod_files():
            with open(p) as f:
                src = f.read()
            sites = []
            self.assertEqual(hits(src, sites), [], p)
            made += [(os.path.relpath(p, SS), fn, ln) for fn, ln in sites]
        self.assertEqual([(f, fn) for f, fn, _ in made], [('worker.py', '_topo_head')], made)
        with open(os.path.join(SS, 'worker.py')) as f:
            src = f.read()
        top = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == '_topo_head']
        self.assertEqual(len(top), 1)
        under = [c for n in ast.walk(top[0]) if isinstance(n, ast.If) and isinstance(n.test, ast.Name) and
                 n.test.id == 'uvs' for b in n.body for c in ast.walk(b) if is_new_uv(c)]
        self.assertEqual([c.lineno for c in under], [made[0][2]])           # only under `if uvs:`
        self.assertEqual(src.count('self._topo_head('), 1)
        self.assertEqual(src.count("uvs=(kind == 'stub'))"), 1)            # and uvs only for the stub template

class Spec(unittest.TestCase):
    def test_s12_spec_and_worker_checks(self):
        """S-12: a document without eye slots gives the defaults spec (never ABSENT); worker.spec_problems refuses
        each bad field (unknown, missing, out of range, wrong type, unknown pattern, bad sha, cornea on, world,
        occlusion out of range, the own/sha cross rule, a wrong upstream)."""
        sp = E.eyes_spec({}, {})
        self.assertEqual(sp, {'version': E.VERSION, 'iris': E.resolve({}), 'pattern_sha256': None,
                              'occlusion': dict(E.OCC_DEFAULT), 'world': E.WORLD_VERSION, 'cornea': 'off'})
        order = C.with_keys({'face': {'template': 't', 'rest_sha256': None, 'source': None}, 'eyes': sp})
        self.assertIsNone(WK.spec_problems(order, C.PartCache()))

        def bad(mut, want):
            s = json.loads(json.dumps(sp))
            mut(s)
            o = C.with_keys({'face': {'template': 't', 'rest_sha256': None, 'source': None}, 'eyes': s})
            msg = WK.spec_problems(o, C.PartCache())
            self.assertIsNotNone(msg, want)
            self.assertIn(want, msg)
        bad(lambda s: s.update(extra=1), 'unknown spec fields')
        bad(lambda s: s.pop('cornea'), 'spec field cornea')
        bad(lambda s: s.update(cornea='on'), 'spec field cornea')
        bad(lambda s: s.update(world='eyes_world_v0'), 'spec field world')
        bad(lambda s: s.update(version='eyes_v0'), 'spec field version')
        bad(lambda s: s['iris'].update(melanin=6.5), 'spec field iris')
        bad(lambda s: s['iris'].update(melanin=2), 'spec field iris')             # an int: not the canonical type
        bad(lambda s: s['iris'].update(pattern='Iris010'), 'spec field iris')
        bad(lambda s: s['iris'].pop('sclera_gain'), 'spec field iris')
        bad(lambda s: s['iris'].update(extra=1.0), 'spec field iris')
        bad(lambda s: s.update(pattern_sha256='ab' * 31), 'spec field pattern_sha256')
        bad(lambda s: s.update(pattern_sha256='AB' * 32), 'spec field pattern_sha256')
        bad(lambda s: s['occlusion'].update(top_strength=1.5), 'spec field occlusion')
        bad(lambda s: s['occlusion'].pop('bottom_strength'), 'spec field occlusion')
        bad(lambda s: s.update(pattern_sha256='ab' * 32), 'pattern_sha256 must be None for pattern own')
        bad(lambda s: s['iris'].update(pattern='Iris003'), 'pattern_sha256 must be None for pattern own')
        o = C.with_keys({'eyes': sp})                       # no face: the upstream key is None
        self.assertIn('needs part face', WK.spec_problems(o, C.PartCache()))
        self.assertEqual(C.DEPENDS['eyes'], ('face',))

    def test_s14_pattern_table(self):
        """S-14: load_table refuses an index that is not the pinned one, or that names other patterns or no sha256
        (synthetic indexes, made up here); on D: the real index matches INDEX_SHA256 and names Iris001-009 (names
        and the match only; no hash is printed)."""
        d = tempfile.mkdtemp(prefix='p5s14-', dir=os.environ.get('TMPDIR') or '/var/tmp')
        self.addCleanup(lambda: (os.path.exists(os.path.join(d, E.INDEX_FILE)) and
                                 os.unlink(os.path.join(d, E.INDEX_FILE)), os.rmdir(d)))
        with open(os.path.join(d, E.INDEX_FILE), 'w') as f:
            json.dump({'variants': {n: {'sha256': f'{i:064x}'} for i, n in enumerate(E.PATTERNS)}}, f)
        with self.assertRaisesRegex(E.EyesRefused, 'not the pinned one'):
            E.load_table(d)
        with self.assertRaisesRegex(E.EyesRefused, 'no patterns folder'):
            E.load_table(None)
        with self.assertRaisesRegex(E.EyesRefused, 'cannot be read'):
            E.load_table(os.path.join(d, 'missing'))
        if not HAVE_D:
            self.skipTest(file_reason(os.path.join(PATTERNS_DIR, E.INDEX_FILE), 'the MetaHuman library'))
        t = E.load_table(PATTERNS_DIR)
        self.assertEqual(sorted(t), list(E.PATTERNS))
        self.assertTrue(all(E._hex64(v) for v in t.values()))
        self.assertEqual(len(set(t.values())), 9)
        sp = E.eyes_spec({('eyes.set_iris_pattern', ()): {'pattern': 'Iris005'}}, {}, t)
        self.assertEqual(sp['pattern_sha256'], t['Iris005'])
        self.assertEqual(E.pattern_path(PATTERNS_DIR, 'Iris005'), os.path.join(PATTERNS_DIR, 'Iris005',
                                                                               'Eyes_Color.png'))
        with self.assertRaises(E.EyesRefused):
            E.pattern_path(PATTERNS_DIR, '../Iris005')

    def test_s16_iris_key(self):
        """S-16: K_iris changes with every input apply_iris reads (each value, the pattern sha, the eye map's sha,
        the world version) and with nothing else (the occlusion values do not enter it)."""
        tab = table_fixture()
        sp = E.eyes_spec({}, {}, tab)
        k0 = E.iris_key(sp, 'a' * 64)
        self.assertEqual(k0, E.iris_key(json.loads(json.dumps(sp)), 'a' * 64))
        self.assertNotEqual(k0, E.iris_key(sp, 'b' * 64))
        seen = {k0}
        for key in E.KEYS:
            s = json.loads(json.dumps(sp))
            s['iris'][key] = nondefault(key)
            if key == 'pattern':
                s['pattern_sha256'] = tab['Iris004']
            seen.add(E.iris_key(s, 'a' * 64))
        self.assertEqual(len(seen), 1 + len(E.KEYS))
        s = json.loads(json.dumps(sp))
        s['iris']['pattern'], s['pattern_sha256'] = 'Iris004', 'c' * 64
        self.assertNotEqual(E.iris_key(s, 'a' * 64), E.iris_key(dict(s, pattern_sha256='d' * 64), 'a' * 64))
        s = json.loads(json.dumps(sp))
        s['occlusion'] = {'top_strength': 0.0, 'bottom_strength': 0.0}
        self.assertEqual(E.iris_key(s, 'a' * 64), k0)
        self.assertNotEqual(E.iris_key(dict(sp, world='eyes_world_v9'), 'a' * 64), k0)


class StartDraw(unittest.TestCase):
    def test_s15_draw_iris(self):
        """S-15: draw_iris is sample_iris with cid "{seed}|{episode_id}", salt p5_start_iris_v1, the 9 patterns and
        the strict tone; always the 6 rows with every argument, rotation 0; values inside the ranges; the same inputs
        give the same calls; every pattern and several categories appear over 400 draws; bad inputs are refused."""
        seen_p, seen_c = set(), set()
        for k in range(400):
            seed, eid, tone = 20261550 + k % 3, f'p5_s15_{k:04d}', E.IRIS_TONES[k % 4]
            calls = E.draw_iris(seed, eid, tone)
            self.assertEqual([n for n, _ in calls], list(E.START_ROWS))
            for n, kw in calls:
                self.assertEqual(list(kw), [a for a, _ in E.ROWS[n]], n)
            self.assertEqual(calls, E.draw_iris(seed, eid, tone))
            cat, p = ME.sample_iris(f'{seed}|{eid}', tone, salt='p5_start_iris_v1', patterns=list(E.PATTERNS))
            want = {'eyes.set_iris_melanin': {'od550': p['melanin']},
                    'eyes.set_iris_pheomelanin': {'share': p['pheo_share']},
                    'eyes.set_iris_scatter': {'strength': p['scatter'], 'power': p['scatter_power']},
                    'eyes.set_iris_ring': {'od550': p['ring_melanin'], 'radius_share': p['ring_radius']},
                    'eyes.set_limbal_ring': {'width_share': p['limbal_width'], 'strength': p['limbal_strength']},
                    'eyes.set_iris_pattern': {'pattern': p['pattern_map'], 'rotation_deg': 0.0}}
            self.assertEqual(dict(calls), want)
            d = doc_of(calls)                                  # the calls pass the proto's own value checks unclamped
            for n, kw in calls:
                for a, v in kw.items():
                    v2, msg = __import__('dsl').check_value(SD.LANG.prims[n][a], v, n)
                    self.assertEqual((v2, msg), (v, ''), (n, a))
            E.resolve(d.slots)
            seen_p.add(p['pattern_map'])
            seen_c.add(cat)
        self.assertEqual(seen_p, set(E.PATTERNS))
        self.assertGreaterEqual(len(seen_c), 4)
        self.assertNotEqual(E.draw_iris(20261550, 'a', 'T1_light'), E.draw_iris(20261550, 'b', 'T1_light'))
        for args in ((True, 'e', 'T1_light'), (-1, 'e', 'T1_light'), (2 ** 64, 'e', 'T1_light'), (1, '', 'T1_light'),
                     (1, 'x' * 513, 'T1_light'), (1, 'e', 'T5_dark'), (1, 'e', None), (1.0, 'e', 'T1_light')):
            with self.assertRaises(E.EyesRefused, msg=repr(args)):
                E.draw_iris(*args)
        r = E.start_record(20261551, 'p5_s15_rec', 'T3_tan')
        self.assertEqual((r['version'], r['salt']), (E.START_VERSION, E.START_SALT))
        self.assertEqual(r['calls'], [[n, kw] for n, kw in E.draw_iris(20261551, 'p5_s15_rec', 'T3_tan')])

    def test_s15b_start_rows_follow_built(self):
        """S-15b (P6 N5): the iris start draw is skipped exactly when 'eyes' is not in the episode's built
        set: a topo-style built set gives no eye rows and no draw at all; a built set with eyes gives all 6 rows;
        the draw reads and moves no shared random state, so skipping it moves no other part's draw (the start
        document's own test, on P6's episode code, is in the backend-turn patch)."""
        import random
        import numpy as np
        seed, eid, tone = 20261553, 'p5_s15b_0000', 'T2_medium'
        topo = tuple(C.M0_PARTS)                              # default_built('topo') at d3e9a27: no eyes
        mh = tuple(C.M0_PARTS) + ('eyes', 'skin')
        self.assertEqual(E.start_rows(seed, eid, tone, mh), E.draw_iris(seed, eid, tone))
        self.assertEqual([n for n, _ in E.start_rows(seed, eid, tone, list(mh))], list(E.START_ROWS))
        real = E.iris_draw

        def no_draw(*a, **k):
            raise AssertionError('the iris was drawn for an episode whose built set has no eyes')
        E.iris_draw = no_draw
        try:
            self.assertEqual(E.start_rows(seed, eid, tone, topo), [])
            self.assertEqual(E.start_rows(seed, eid, tone, frozenset(topo)), [])
            self.assertIsNone(E.start_record(seed, eid, tone, topo))
            self.assertEqual(E.start_rows(seed, eid, 'not a tone', topo), [])       # nothing drawn, nothing checked
        finally:
            E.iris_draw = real
        for bad in ('eyes', None, {'eyes': 1}, ('eyes', 3), b'eyes'):
            with self.assertRaises(E.EyesRefused, msg=repr(bad)):
                E.start_rows(seed, eid, tone, bad)
        random.seed(20261554)
        np.random.seed(20261554)
        r0, n0 = random.getstate(), np.random.get_state()
        for k in range(20):
            E.start_rows(seed, f'p5_s15b_{k:04d}', E.IRIS_TONES[k % 4], mh)
        self.assertEqual(random.getstate(), r0)
        n1 = np.random.get_state()
        self.assertEqual((n1[0], n1[2:]), (n0[0], n0[2:]))
        self.assertTrue(np.array_equal(n1[1], n0[1]))
        self.assertEqual(E.start_record(seed, eid, tone, mh)['calls'],
                         [[n, kw] for n, kw in E.draw_iris(seed, eid, tone)])

    def test_s21_start_defaults_set_the_sclera_row(self):
        """S-21 (the 12:59 must for R3a): start_defaults gives eyes.set_sclera_brightness at api.json's
        default when the eyes are built, nothing otherwise (N5), never an iris row; the row at its default keys
        the same spec as no row (a no-op for the scene); a malformed built set is refused."""
        mh = tuple(C.M0_PARTS) + ('eyes', 'skin')
        gain = api_rows()['eyes.set_sclera_brightness']['args'][0]['default']
        want = [('eyes.set_sclera_brightness', {'gain': gain})]
        self.assertEqual(want, [('eyes.set_sclera_brightness', {'gain': 1.0})])
        for built in (mh, list(mh), set(mh), frozenset(mh), ('eyes',)):
            self.assertEqual(E.start_defaults(built), want, built)
        for built in ((), ('face',), tuple(C.M0_PARTS) + ('skin',), frozenset(C.M0_PARTS)):
            self.assertEqual(E.start_defaults(built), [], built)
        self.assertEqual(E.START_DEFAULT_ROWS, ('eyes.set_sclera_brightness',))
        iris = set(E.START_ROWS) | {'eyes.set_iris_texture'}
        self.assertFalse(iris & {n for n, _ in E.start_defaults(mh)})
        self.assertEqual(keyed(doc_of(want).slots), keyed(doc_of([]).slots))
        self.assertNotEqual(keyed(doc_of([('eyes.set_sclera_brightness', {'gain': 0.9})]).slots),
                            keyed(doc_of([]).slots))
        for bad in ('eyes', None, {'eyes': 1}, ('eyes', 3), b'eyes'):
            with self.assertRaises(E.EyesRefused, msg=repr(bad)):
                E.start_defaults(bad)


class WorkerPlain(unittest.TestCase):
    def test_s17_worker_parts_and_version(self):
        """S-17: the worker builds eyes (BUILT, beside P6's skin), checks its spec with prim/eyes.py's fields, and its
        VERSION is bumped once from main's (O3: P6's v3 -> v4)."""
        self.assertEqual(WK.BUILT, C.M0_PARTS + ('eyes', 'hair', 'brows', 'skin'))     # R3b: + hair and brows
        self.assertIs(WK.SPEC_FIELDS['eyes'], E.SPEC_FIELDS)
        self.assertEqual(WK.VERSION, 'scene_worker_m0_v7')             # v4 P5, v5 P4, v6 P3, v7 P6b (O3)
        self.assertEqual(C.PARTS.index('eyes'), 1)

    def test_s18_render_refuses_unknown_parts(self):
        """S-18 (20:50): render is refused while any part is UNKNOWN (a failed build), fail closed; with every
        built part OK it gets past the check (to the next one, which needs Blender: no template here)."""
        d = tempfile.mkdtemp(prefix='p5s18-', dir=os.environ.get('TMPDIR') or '/var/tmp')
        raw = os.path.join(d, 'raw')
        os.mkdir(raw, 0o700)                               # mkdtemp's own dir is 0700 already
        self.addCleanup(lambda: (os.rmdir(raw), os.rmdir(d)))
        w = WK.Worker({'device': 'CPU', 'lib': '/nonexistent', 'out': d, 'raw': raw})
        w.episode = 'p5'
        for p in C.M0_PARTS:
            w.cache.commit(p, 'k' + p)

        def refusal():                                      # past the check the render needs Blender: any other
            try:                                            # exception is 'not refused', asserted (a kill), never
                w.op_render([], tier='P0', views=['front'])  # an error
            except WK.Refusal as e:
                return str(e)
            except Exception as e:
                return f'not refused (went on to {type(e).__name__})'
            return 'not refused'
        for p in ('eyes', 'skin', 'hair'):
            w.cache.begin(p)
            self.assertRegex(refusal(), f'render: part {p} is UNKNOWN')
            w.cache.commit(p, 'k' + p)
        w.cache.fail('face')
        self.assertRegex(refusal(), 'render: part face is UNKNOWN')
        w.cache.commit('face', 'kface')
        try:                                                # past both checks: the render itself needs Blender
            w.op_render([], tier='P0', views=['front'])
        except WK.Refusal as e:
            self.fail(f'refused with every part OK: {e}')
        except (ImportError, AttributeError):
            pass

    @needs_file('scene_server/x1_expected/p5.json', 'the expected outputs of experiment X1')
    def test_s19_x1_expected_file(self):
        """S-19: x1_expected/p5.json has the PQ schema and the pupil row, with the tier1 text word for word."""
        with open(os.path.join(SS, 'x1_expected', 'p5.json')) as f:
            d = json.load(f)
        self.assertEqual((d['schema'], d['owner']), ('x1_expected_diffs v1', 'P5'))
        self.assertEqual(len(d['rows']), 1)
        r = d['rows'][0]
        self.assertEqual(sorted(r), sorted(['op', 'condition', 'real', 'sim2', 'ruling']))
        self.assertEqual(r['op'], 'eyes.set_pupil_diameter')
        self.assertIn(f'"{E.PUPIL_REFUSAL}"', r['real'])

    def test_s20_cheatsheets_drop_the_pupil_row(self):
        """S-20: the cheat sheets list the 8 built eye rows and not the refused pupil row."""
        for fn in ('cheatsheet.txt', 'cheatsheet_xml.txt'):
            with open(os.path.join(PRIMS, fn)) as f:
                txt = f.read()
            for row in E.ROWS:
                self.assertIn(row.split('.', 1)[1] + '(', txt, (fn, row))
            self.assertNotIn('set_pupil_diameter', txt, fn)


if __name__ == '__main__':
    unittest.main()
