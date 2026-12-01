"""P6 pure tests of the skin chain's authority side: prim/looks.py (TintRecord, the slot table, the chain order) and
prim/skin.py (rows, spec, tones, redness, the start draw). P6 PREREG §9.1 (S-1 .. S-9) and the Q16 stop ruling's
start-draw tests. chargen scene_server, 15 Nov 2026. Plain Python, no data, no Blender; under 30 s.

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_skin_pure_test.py

Seeds (P6 block 20261400-20261499; draft 2 §9.7): S-1 random sequences 20261401, S-7 tint fixtures 20261430 + j,
start-draw samples 20261450 and 20261451.
Generator files are read as text or with ast (never imported: they import bpy or PIL).
"""
import ast
import json
import math
import os
import subprocess
import sys
import unittest

for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
sys.dont_write_bytecode = True

TESTS = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(TESTS)
ROOT = os.path.dirname(SS)
PRIMS = os.path.join(ROOT, 'design', 'primitives')
for _p in (SS, os.path.join(PRIMS, 'proto')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import hashlib  # noqa: E402
import struct  # noqa: E402

import numpy as np  # noqa: E402

from prim import looks as LK  # noqa: E402
from prim import skin as SK  # noqa: E402
import scene_doc as SD  # noqa: E402
import dsl  # noqa: E402

if ROOT not in sys.path:
    sys.path.append(ROOT)
from testneeds import needs_file  # noqa: E402

API = os.path.join(PRIMS, 'api.json')
GEN = {'scalp': os.path.join(ROOT, 'mh_hair', 'mh_scalp.py'), 'beard': os.path.join(ROOT, 'mh_beard', 'mh_beard.py'),
       'tools': os.path.join(ROOT, 'mh_character', 'mhc_tools.py'), 'run': os.path.join(ROOT, 'mh_hair2', 'mh_run.py'),
       'labels': os.path.join(ROOT, 'mh_trial', 'scale', 'skin_labels.py'),
       'assemble': os.path.join(ROOT, 'mh_trial', 'scale', 'assemble_character.py'),
       'mh_skin': os.path.join(ROOT, 'mh_trial', 'blender', 'mh_skin.py'),
       'sim2': os.path.join(PRIMS, 'make_example.py')}
HEX = 'ab' * 32
# Generator files that are not in this copy: each test that reads one skips without it.
needs_labels = needs_file('mh_trial/scale/skin_labels.py', 'the skin-label script (its REGIONS hold the redness boxes)')
needs_tools = needs_file('mh_character/mhc_tools.py', 'the older character generator')
needs_beard = needs_file('mh_beard/mh_beard.py', 'the strand beard generator')
needs_assemble = needs_file('mh_trial/scale/assemble_character.py', 'the character assembly script')
HEX2 = 'cd' * 32


def text(path):
    with open(path, encoding='utf-8') as f:
        return f.read()


def anchor_set_reason(name):
    """The skip reason when the user-built anchor file (mh_anchor_uv_v1.json) or its set `name` is missing."""
    from hairlib import topology as HT
    path = HT.anchors_path()
    if not os.path.exists(path):
        return (f'needs the anchor file built from your own MetaHuman export: {path} is missing (build it with '
                f'mh_hair/build_mh_anchors.py --drawn; set ${HT.ANCHORS_ENV} to the file or its folder)')
    try:
        HT.anchor_set(name)
    except KeyError:
        return f'needs the {name} set in {path} (build the file with mh_hair/build_mh_anchors.py --drawn)'
    return None


def module_assign(path, name):
    """The literal value of a top-level `name = ...` (or `a, b = ...` tuple assignment) in a source file."""
    tree = ast.parse(text(path))
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for t in node.targets:
            if isinstance(t, ast.Name) and t.id == name:
                return ast.literal_eval(node.value)
            if isinstance(t, ast.Tuple) and isinstance(node.value, ast.Tuple):
                for e, v in zip(t.elts, node.value.elts):
                    if isinstance(e, ast.Name) and e.id == name:
                        return ast.literal_eval(v)
    raise KeyError(f'{path}: no top-level {name}')


def api_prims():
    with open(API, encoding='utf-8') as f:
        d = json.load(f)
    return {p['name']: {a['name']: a for a in p.get('args', [])} for p in d['primitives']}


def rec(slot='scalp', nv=40, seed=20261430, **kw):
    rng = np.random.default_rng(seed)
    args = dict(slot=slot, part_key=HEX, w=rng.random(nv).astype(np.float32), rgb=(0.2, 0.1, 0.05),
                params={'strength': 0.6, 'spec_cut': 0.3, 'nested': {'a': [1, 2.5]}})
    if slot == 'scalp':
        args['mottle'] = {'cell_mm': 1.1, 'between': 0.5, 'blotch': 0.25, 'blotch_mm': 14.0}
    args.update(kw)
    return LK.TintRecord(args.pop('slot'), args.pop('part_key'), args.pop('w'), args.pop('rgb'), args.pop('params'),
                         **args)


# ===================================================================================================== looks
class TintRecordRules(unittest.TestCase):
    """S-7: every rule of TintRecord, by its reason."""

    def refused(self, reason, **kw):
        with self.assertRaises(LK.TintError) as cm:
            rec(**kw)
        self.assertEqual(cm.exception.reason, reason, str(cm.exception))

    def test_valid_records(self):
        r = rec('scalp', part_share=np.zeros(40, np.float32), part_rgb=[0.3, 0.2, 0.1], spec_w=np.ones(40, np.float32))
        self.assertEqual((r.slot, r.part, r.nv), ('scalp', 'hair', 40))
        self.assertEqual(rec('brow').part, 'brows')
        self.assertEqual(rec('beard').part, 'beard')
        self.assertIsNone(rec('brow').mottle)
        self.assertEqual(r.mottle, {'cell_mm': 1.1, 'between': 0.5, 'blotch': 0.25, 'blotch_mm': 14.0})

    def test_refusals(self):
        w = np.random.default_rng(20261431).random(40).astype(np.float32)
        self.refused('slot', slot='lashes')
        self.refused('part_key', part_key=HEX.upper())
        self.refused('part_key', part_key='ab' * 31)
        self.refused('type', w=list(map(float, w)))
        self.refused('shape', w=w.reshape(4, 10))
        self.refused('shape', w=np.zeros(0, np.float32))
        self.refused('dtype', w=w.astype(np.float64))
        self.refused('dtype', w=w.astype('>f4'))
        self.refused('contiguous', w=np.repeat(w, 2)[::2])
        bad = w.copy()
        bad[3] = np.nan
        self.refused('finite', w=bad)
        bad[3] = np.inf
        self.refused('finite', w=bad)
        with self.assertRaises(LK.TintError) as cm:
            LK.TintRecord('brow', HEX, w, (0.1, 0.1, 0.1), {}, nv=41)
        self.assertEqual(cm.exception.reason, 'nv')
        self.refused('rgb', rgb=(0.1, 0.2))
        self.refused('rgb', rgb=(0.1, float('nan'), 0.2))
        self.refused('rgb', rgb=(True, 0.1, 0.2))
        self.refused('rgb', rgb=3.0)
        self.refused('params', params=[('a', 1)])
        self.refused('params', params={'a': (1, 2)})
        self.refused('params', params={'a': float('nan')})
        self.refused('params', params={1: 2})
        self.refused('params', params={'a': object()})
        self.refused('part_tone_slot', slot='brow', part_share=w, part_rgb=(0, 0, 0), spec_w=w)
        self.refused('part_tone_partial', part_share=w)
        self.refused('part_tone_partial', part_share=w, part_rgb=(0, 0, 0))
        self.refused('nv', part_share=w[:39].copy(), part_rgb=(0, 0, 0), spec_w=w)
        self.refused('mottle_missing', mottle=None)
        self.refused('mottle_unexpected', slot='beard', mottle={'cell_mm': 1.1})
        self.refused('mottle_keys', mottle={'cell_mm': 1.1, 'between': 0.5, 'blotch': 0.25})
        self.refused('mottle_keys', mottle={'cell_mm': 1.1, 'between': 0.5, 'blotch': 0.25, 'blotch_mm': 14.0, 'x': 1})
        self.refused('mottle_value', mottle={'cell_mm': '1.1', 'between': 0.5, 'blotch': 0.25, 'blotch_mm': 14.0})
        self.refused('mottle_value', mottle={'cell_mm': math.inf, 'between': 0.5, 'blotch': 0.25, 'blotch_mm': 14.0})

    def test_read_only_and_private(self):
        w = np.random.default_rng(20261432).random(40).astype(np.float32)
        r = rec('brow', w=w)
        self.assertFalse(np.shares_memory(r.w, w))       # a private copy; the caller's array stays writeable
        self.assertTrue(w.flags.writeable)
        w[0] = 99.0                                      # the caller's array changes; the record does not
        self.assertNotEqual(float(r.w[0]), 99.0)
        with self.assertRaises(ValueError):
            r.w[0] = 1.0
        t = rec('scalp', seed=20261445, part_share=w, part_rgb=(0.3, 0.2, 0.1), spec_w=w)
        for a in (r.w, t.w, t.part_share, t.spec_w):        # review 1806 MUST 2: numpy refuses to make it writeable
            with self.assertRaises(ValueError):
                a.flags.writeable = True
            self.assertFalse(a.flags.writeable)
            self.assertTrue(a.flags.c_contiguous and a.flags.aligned)
            self.assertEqual(a.dtype, np.dtype('<f4'))
        d = r.digest()
        with self.assertRaises(ValueError):
            r.w.setflags(write=True)
        self.assertEqual(r.digest(), d)
        with self.assertRaises(AttributeError):
            r.rgb = (0, 0, 0)
        with self.assertRaises(AttributeError):
            del r.w
        p = r.params
        p['strength'] = 0.0                              # a copy: the record's params stay
        self.assertEqual(r.params['strength'], 0.6)


    def test_copy_pickle_and_equality(self):
        """Review 1806 item 3: a copy is the record itself; pickling is refused by name; equality and hash are the
        digest's."""
        import copy
        import pickle
        r = rec('scalp', seed=20261446)
        state = {'tint': r, 'other': [1, 2]}
        got = []
        for fn, x in ((copy.copy, r), (copy.deepcopy, r), (copy.deepcopy, state)):   # a part state deep-copies
            try:
                got.append(fn(x))
            except Exception as e:                        # a FAIL, not an ERROR: the rule is the test's subject
                self.fail(f'{fn.__name__} of a TintRecord raised {type(e).__name__}: {str(e)[:80]}')
        self.assertIs(got[0], r)
        self.assertIs(got[1], r)
        d = got[2]
        self.assertIs(d['tint'], r)
        self.assertIsNot(d['other'], state['other'])
        with self.assertRaises(TypeError) as cm:
            pickle.dumps(r)
        self.assertIn('not picklable', str(cm.exception))
        same = rec('scalp', seed=20261446)
        self.assertIsNot(same, r)
        self.assertEqual(same, r)
        self.assertEqual(hash(same), hash(r))
        self.assertEqual(len({r, same}), 1)
        self.assertNotEqual(rec('scalp', seed=20261447), r)
        self.assertNotEqual(r, r.digest())                # never equal to a non-record
        self.assertFalse(r == r.digest())


class TintDigest(unittest.TestCase):
    def test_equal_and_order_free(self):
        a = rec('scalp', seed=20261433)
        b = rec('scalp', seed=20261433, params={'nested': {'a': [1, 2.5]}, 'spec_cut': 0.3, 'strength': 0.6})
        self.assertEqual(a.digest(), b.digest())
        self.assertRegex(a.digest(), r'^[0-9a-f]{64}$')

    def test_every_field_changes_it(self):
        base = dict(seed=20261434, part_share=np.zeros(40, np.float32), part_rgb=(0.3, 0.2, 0.1),
                    spec_w=np.ones(40, np.float32))
        d0 = rec('scalp', **base).digest()
        w = rec('scalp', **base).w.copy()
        w2 = w.copy()
        w2[7] = np.nextafter(w2[7], np.float32(2.0))
        variants = {
            'part_key': dict(part_key=HEX2), 'w': dict(w=w2), 'rgb': dict(rgb=(0.2, 0.1, 0.0500001)),
            'params': dict(params={'strength': 0.6, 'spec_cut': 0.3, 'nested': {'a': [1, 2.5, 0]}}),
            'part_share': dict(part_share=np.full(40, 1e-7, np.float32)), 'part_rgb': dict(part_rgb=(0.3, 0.2, 0.2)),
            'spec_w': dict(spec_w=np.full(40, 0.5, np.float32)),
            'mottle': dict(mottle={'cell_mm': 1.1, 'between': 0.5, 'blotch': 0.25, 'blotch_mm': 14.5}),
        }
        seen = {d0}
        for k, v in variants.items():
            d = rec('scalp', **dict(base, w=w, **v) if k != 'w' else dict(base, **v)).digest()
            self.assertNotIn(d, seen, k)
            seen.add(d)
        no_tone = rec('scalp', seed=20261434, w=w).digest()
        self.assertNotIn(no_tone, seen)
        brow = rec('brow', seed=20261434, w=w).digest()          # slot and part are hashed
        beard = rec('beard', seed=20261434, w=w).digest()
        self.assertEqual(len({no_tone, brow, beard}), 3)

    def test_stable_across_processes(self):
        code = ('import sys; sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2]); '
                'import m1_skin_pure_test as T; print(T.rec("scalp", seed=20261435).digest())')
        out = subprocess.run([sys.executable, '-I', '-B', '-c', code, SS, TESTS], capture_output=True, text=True,
                             timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        self.assertEqual(out.stdout.strip(), rec('scalp', seed=20261435).digest())

    def test_independent_recompute(self):
        """The digest's registered construction (PREREG §6.1), recomputed here from the fields."""
        r = rec('beard', seed=20261436)
        h = hashlib.sha256(b'tint_v1\0')
        for s in ('beard', 'beard', HEX):
            h.update(struct.pack('<I', len(s)) + s.encode())
        h.update(b'arr' + struct.pack('<Q', 40) + r.w.astype('<f4').tobytes())
        h.update(b'none')
        h.update(b'none')
        h.update(json.dumps({'rgb': [0.2, 0.1, 0.05], 'params': r.params, 'part_rgb': None, 'mottle': None},
                            sort_keys=True, separators=(',', ':')).encode())
        self.assertEqual(r.digest(), h.hexdigest())


class TintSlotsAndState(unittest.TestCase):
    @needs_tools
    @needs_beard
    def test_slot_table_matches_generator(self):
        """attr / tag of each slot are the generator's (read as source, never imported)."""
        self.assertEqual(module_assign(GEN['scalp'], 'ATTR'), LK.SLOT['scalp'].attr)
        self.assertEqual(module_assign(GEN['scalp'], 'TAG'), LK.SLOT['scalp'].tag)
        self.assertEqual(module_assign(GEN['beard'], 'ATTR'), LK.SLOT['beard'].attr)
        self.assertEqual(module_assign(GEN['beard'], 'TAG'), LK.SLOT['beard'].tag)
        tools = text(GEN['tools'])
        self.assertIn(f"attr='{LK.SLOT['brow'].attr}', tag='{LK.SLOT['brow'].tag}'", tools)
        self.assertIn('if float(np.max(w)) > 0:', tools)                     # the beard's 'nonzero' rule
        self.assertIn("if bpm.get('skin_tint') and float(bpm['skin_tint'].get('strength', 0)) > 0:", tools)   # brow
        self.assertIn("mh_scalp.apply(head, w, mh_strands.fibre_rgb(bpm['colour']), bpm['skin_tint'], attr=", tools)
        sc = text(GEN['scalp'])
        self.assertIn("pattr = attr + '_part'", sc)
        self.assertIn("sattr = attr + '_spec'", sc)
        self.assertEqual(LK.SLOT['scalp'].extra_attrs, ('mh_scalp_w_part', 'mh_scalp_w_spec'))
        self.assertEqual([s.rule for s in LK.TINT_SLOTS], ['always', 'strength', 'nonzero'])
        self.assertEqual(LK.TINT_ATTRS, ('mh_scalp_w', 'mh_scalp_w_part', 'mh_scalp_w_spec', 'mh_brow_w', 'mh_beard_w'))

    def test_mottle_keys_match_scalp_mottle(self):
        tree = ast.parse(text(GEN['run']))
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'scalp_mottle')
        dicts = [n for n in ast.walk(fn) if isinstance(n, ast.Dict) and
                 any(isinstance(k, ast.Constant) and k.value == 'cell_mm' for k in n.keys)]
        self.assertEqual(len(dicts), 1)
        keys = sorted(k.value for k in dicts[0].keys)
        self.assertEqual(tuple(keys), LK.MOTTLE_KEYS)

    def test_put_clear_tints_of(self):
        hair, brows, beard = {}, {}, {}
        LK.put_tint(beard, rec('beard', seed=20261437))
        LK.put_tint(hair, rec('scalp', seed=20261438))
        LK.put_tint(brows, rec('brow', seed=20261439))
        got = LK.tints_of({'beard': beard, 'brows': brows, 'hair': hair, 'top': {}})
        self.assertEqual([r.slot for r in got], ['scalp', 'brow', 'beard'])
        self.assertEqual([r.slot for r in LK.tints_of({'hair': hair, 'brows': None})], ['scalp'])
        self.assertTrue(LK.clear_tint(brows))
        self.assertFalse(LK.clear_tint(brows))
        self.assertEqual([r.slot for r in LK.tints_of({'hair': hair, 'brows': brows, 'beard': beard})],
                         ['scalp', 'beard'])
        with self.assertRaises(LK.TintError):
            LK.put_tint(hair, {'w': 1})
        with self.assertRaises(LK.TintError) as cm:
            LK.tints_of({'hair': {'tint': rec('brow', seed=20261440)}})
        self.assertEqual(cm.exception.reason, 'part')
        with self.assertRaises(LK.TintError):
            LK.tints_of({'hair': {'tint': 'x'}})

    def test_stale_fails_closed(self):
        r = rec('scalp', seed=20261441)
        LK.check_current([r], {'hair': HEX})
        for keys in ({'hair': HEX2}, {}, {'hair': None}):
            with self.assertRaises(LK.StaleTint):
                LK.check_current([r], keys)

    def test_applies_and_call(self):
        z = np.zeros(40, np.float32)
        self.assertFalse(LK.applies(rec('beard', w=z)))
        self.assertTrue(LK.applies(rec('beard', seed=20261442)))
        self.assertTrue(LK.applies(rec('scalp', w=z)))
        self.assertTrue(LK.applies(rec('scalp', w=z, params={})))
        self.assertTrue(LK.applies(rec('brow', w=z)))                      # the brow's rule reads params, not w
        for params in ({}, {'strength': 0}, {'strength': 0.0}, {'strength': -0.2}, {'spec_cut': 0.3}):
            self.assertFalse(LK.applies(rec('brow', seed=20261442, params=params)), params)   # mhc_tools.py:453
        self.assertTrue(LK.applies(rec('brow', w=z, params={'strength': 1e-6})))
        r = rec('scalp', seed=20261443, part_share=z, part_rgb=(0.3, 0.2, 0.1), spec_w=z + 1)
        args, kw = LK.apply_call(r)
        self.assertIs(args[0], r.w)
        self.assertEqual(args[1], [0.2, 0.1, 0.05])
        self.assertEqual(args[2], r.params)
        self.assertEqual(sorted(kw), ['attr', 'part_rgb', 'part_share', 'spec_w', 'tag'])
        self.assertEqual((kw['attr'], kw['tag']), ('mh_scalp_w', 'mh_scalp_'))
        args, kw = LK.apply_call(rec('beard', seed=20261444))
        self.assertEqual(kw, {'attr': 'mh_beard_w', 'tag': 'mh_beard_'})
        self.assertEqual(LK.tint_digests([r]), [['scalp', r.digest()]])

    def test_chain_order_and_register(self):
        s = LK.STEPS
        order = ['base', 'tone_offset', 'redness', 'scalp_tint', 'scalp_mottle', 'brow_tint', 'beard_tint', 'makeup']
        self.assertEqual([s.index(x) for x in order], sorted(s.index(x) for x in order))       # Q14 (d)
        self.assertLess(s.index('tone_offset'), s.index('skin_dark'))                          # Q21 feeds skin_dark
        self.assertEqual((s[0], s[-1]), ('clear', 'purge'))
        with self.assertRaises(ValueError):
            LK.register('redness', print)
        f, g = (lambda: 1), (lambda: 2)
        try:
            LK.register('garment', f)
            LK.register('garment', f)
            with self.assertRaises(ValueError):
                LK.register('garment', g)
            self.assertIs(LK.registered('garment'), f)
        finally:
            LK._REGISTERED.pop('garment', None)


# ===================================================================================================== skin
def doc_of(calls):
    d = SD.Document()
    for i, (n, kw) in enumerate(calls):
        d.apply(n, SD.canon(n, dict(kw)), i + 1)
    return d


class Tones(unittest.TestCase):
    """S-3."""

    @needs_assemble
    def test_tones(self):
        tg = module_assign(GEN['assemble'], 'TONE_GROUP')
        self.assertEqual(tuple((v[1], k) for k, v in sorted(tg.items())), SK.TONES)
        self.assertEqual(list(SK.tones_active()), api_prims()['skin.set_tone']['tone']['range'])
        self.assertIsNone(SK.DEEP_TONE)
        self.assertEqual([SK.tone_folder(t) for t in SK.tones_active()], ['s0', 's1', 's2', 's3'])
        for bad in ('T5_dark', 't1_light', '', None):
            with self.assertRaises(SK.SkinRefused):
                SK.tone_folder(bad)


class RowsAgainstApi(unittest.TestCase):
    """S-2: ranges and defaults are api.json's; the proto clamps numbers at call time (a note, not a refusal)."""

    def test_ranges_defaults(self):
        P = api_prims()
        self.assertEqual(P['skin.set_texture']['index']['range'], list(SK.RANGES['index']))
        for row, arg, key in (('skin.set_tone_offset', 'lighter_share', 'lighter_share'),
                              ('skin.set_tone_offset', 'warmer_share', 'warmer_share'),
                              ('skin.set_oiliness', 'share', 'oiliness'), ('skin.set_redness', 'share', 'redness'),
                              ('skin.set_detail', 'strength', 'detail')):
            self.assertEqual(P[row][arg]['range'], list(SK.RANGES[key]), row)
            self.assertEqual(P[row][arg]['default'], SK.DEFAULTS[key], row)
        self.assertEqual(P['skin.set_redness']['region']['range'], list(SK.REDNESS_REGIONS))
        self.assertEqual(sorted(n for n in P if n.startswith('skin.')), sorted(SK.ROWS))
        self.assertIsNone(P['skin.set_texture']['index'].get('default'))
        self.assertIsNone(P['skin.set_tone']['tone'].get('default'))
        self.assertEqual({n: tuple(P[n]) for n in SK.ROWS}, SK.ARGS)                 # the args spec_of accepts

    def test_proto_clamps(self):
        a = api_prims()['skin.set_redness']['share']
        v, note = dsl.check_value(a, 0.9, 'skin.set_redness')
        self.assertEqual(v, 0.6)
        self.assertIn('clamped', note)
        a = api_prims()['skin.set_texture']['index']
        self.assertEqual(dsl.check_value(a, 153, 'skin.set_texture')[0], 152)
        with self.assertRaises(dsl.DSLError):
            dsl.check_value(api_prims()['skin.set_tone']['tone'], 'T5_dark', 'skin.set_tone')


class Spec(unittest.TestCase):
    """S-1 and the Q16 source rule."""
    START = [('skin.set_texture', {'index': 17}), ('skin.set_tone', {'tone': 'T3_tan'})]

    def test_refused_without_skin(self):
        for calls, head, words in (([], None, 'no skin is set'),
                                   ([('skin.set_tone', {'tone': 'T1_light'})], None, 'no skin index'),
                                   ([('skin.set_texture', {'index': 3})], None, 'no skin tone'),
                                   ([('skin.set_oiliness', {'share': 0.7})], None, 'no skin is set'),
                                   ([], {'index': 3}, 'no skin tone')):
            with self.assertRaises(SK.SkinRefused) as cm:
                SK.spec_of(doc_of(calls).slots, head)
            self.assertIn(words, str(cm.exception))

    def test_head_record_and_document(self):
        s = SK.spec_of(doc_of([]).slots, {'index': 5, 'tone': 'T2_medium'})
        self.assertEqual((s['index'], s['tone']), (5, 'T2_medium'))
        s = SK.spec_of(doc_of([('skin.set_tone', {'tone': 'T4_deep'})]).slots, {'index': 5, 'tone': 'T2_medium'})
        self.assertEqual((s['index'], s['tone']), (5, 'T4_deep'))               # set_tone keeps the head's index
        s = SK.spec_of(doc_of(self.START).slots, {'index': 5, 'tone': 'T2_medium'})
        self.assertEqual((s['index'], s['tone']), (17, 'T3_tan'))
        with self.assertRaises(SK.SkinRefused):
            SK.spec_of(doc_of([]).slots, {'index': True, 'tone': 'T1_light'})

    def test_defaults_only_equals_no_call(self):
        base = SK.canonical(SK.spec_of(doc_of(self.START).slots))
        defaults = [('skin.set_oiliness', {'share': 0.5}), ('skin.set_detail', {'strength': 1.0}),
                    ('skin.set_tone_offset', {'lighter_share': 0.0, 'warmer_share': -0.0}),
                    ('skin.set_tone_offset', {}), ('skin.set_oiliness', {}), ('skin.set_detail', {})]
        defaults += [('skin.set_redness', {'region': r, 'share': 0.0}) for r in SK.REDNESS_REGIONS]
        defaults += [('skin.set_redness', {'region': 'nose'})]
        for c in defaults:
            self.assertEqual(SK.canonical(SK.spec_of(doc_of(self.START + [c]).slots)), base, c)
        self.assertEqual(SK.canonical(SK.spec_of(doc_of(self.START + defaults).slots)), base)
        z = SK.spec_of(doc_of(self.START + [('skin.set_tone_offset', {'lighter_share': -0.0})]).slots)
        self.assertEqual(math.copysign(1.0, z['tone_offset']['lighter_share']), 1.0)

    def test_partial_and_region_slots(self):
        s = SK.spec_of(doc_of(self.START + [('skin.set_tone_offset', {'lighter_share': 0.1}),
                                            ('skin.set_tone_offset', {'warmer_share': -0.05})]).slots)
        self.assertEqual(s['tone_offset'], {'lighter_share': 0.1, 'warmer_share': -0.05})
        s = SK.spec_of(doc_of(self.START + [('skin.set_redness', {'region': 'chin', 'share': 0.2}),
                                            ('skin.set_redness', {'region': 'cheeks', 'share': 0.3}),
                                            ('skin.set_redness', {'region': 'chin', 'share': 0.4})]).slots)
        self.assertEqual(list(s['redness'].items()), [('cheeks', 0.3), ('chin', 0.4)])
        s2 = SK.spec_of(doc_of(self.START + [('skin.set_redness', {'region': 'cheeks', 'share': 0.3}),
                                             ('skin.set_redness', {'region': 'chin', 'share': 0.4})]).slots)
        self.assertEqual(SK.canonical(s), SK.canonical(s2))

    def test_bad_slots_fail_closed(self):
        good = dict(doc_of(self.START).slots)
        for extra, words in ((('skin.set_gloss', ()), 'does not build'),
                             (('skin.set_redness', (('region', 'neck'),)), 'no known region'),
                             (('skin.set_oiliness', (('region', 'cheeks'),)), 'selector')):
            slots = {**good, extra: {'share': 0.1}}
            with self.assertRaises(SK.SkinRefused) as cm:
                SK.spec_of(slots)
            self.assertIn(words, str(cm.exception))
        for key, kw in ((('skin.set_oiliness', ()), {'share': 1.5}), (('skin.set_detail', ()), {'strength': 0.1}),
                        (('skin.set_tone_offset', ()), {'lighter_share': float('nan')}),
                        (('skin.set_texture', ()), {'index': 153}), (('skin.set_texture', ()), {'index': 2.0}),
                        (('skin.set_tone', ()), {'tone': 'T5_dark'}),
                        (('skin.set_redness', (('region', 'nose'),)), {'share': 0.7})):
            with self.assertRaises(SK.SkinRefused, msg=str((key, kw))):
                SK.spec_of({**good, key: kw})
        # review 1806 item 4: an argument api.json does not define is refused, never read as the default
        for key, kw in ((('skin.set_oiliness', ()), {'shares': 0.9}),
                        (('skin.set_tone_offset', ()), {'lighter': 0.1}),
                        (('skin.set_tone_offset', ()), {'lighter_share': 0.1, 'warmer': 0.0}),
                        (('skin.set_texture', ()), {'index': 3, 'tone': 'T1_light'}),
                        (('skin.set_detail', ()), {'share': 1.2}),
                        (('skin.set_redness', (('region', 'nose'),)), {'region': 'nose', 'shar': 0.2})):
            with self.assertRaises(SK.SkinRefused, msg=str((key, kw))) as cm:
                SK.spec_of({**good, key: kw})
            self.assertIn('api.json does not define', str(cm.exception))
        with self.assertRaises(SK.SkinRefused):                    # the region argument names its own slot
            SK.spec_of({**good, ('skin.set_redness', (('region', 'nose'),)): {'region': 'chin', 'share': 0.2}})
        with self.assertRaises(SK.SkinRefused):
            SK.spec_of({**good, ('skin.set_detail', ()): [('strength', 1.0)]})
        ok = SK.spec_of({**good, ('skin.set_redness', (('region', 'nose'),)): {'region': 'nose', 'share': 0.2}})
        self.assertEqual(ok['redness'], {'nose': 0.2})

    def test_random_sequences_match_a_reference(self):
        """200 random call sequences (seed 20261401) against a last-write-wins model of the slots."""
        rng = np.random.default_rng(20261401)
        tones = list(SK.tones_active())
        for _ in range(200):
            calls = list(self.START)
            ref = {'index': 17, 'tone': 'T3_tan', 'lighter_share': 0.0, 'warmer_share': 0.0, 'oiliness': 0.5,
                   'detail': 1.0, 'red': {}}
            for _ in range(int(rng.integers(0, 12))):
                k = int(rng.integers(0, 7))
                if k == 0:
                    i = int(rng.integers(0, 153))
                    calls.append(('skin.set_texture', {'index': i}))
                    ref['index'] = i
                elif k == 1:
                    t = tones[int(rng.integers(0, len(tones)))]
                    calls.append(('skin.set_tone', {'tone': t}))
                    ref['tone'] = t
                elif k == 2:
                    kw = {}
                    if rng.random() < 0.7:
                        kw['lighter_share'] = ref['lighter_share'] = float(rng.choice([-0.15, -0.05, 0.0, 0.1, 0.15]))
                    if rng.random() < 0.7:
                        kw['warmer_share'] = ref['warmer_share'] = float(rng.choice([-0.1, 0.0, 0.03, 0.1]))
                    calls.append(('skin.set_tone_offset', kw))
                elif k == 3:
                    v = float(rng.choice([0.0, 0.25, 0.5, 0.9, 1.0]))
                    calls.append(('skin.set_oiliness', {'share': v}))
                    ref['oiliness'] = v
                elif k == 4:
                    v = float(rng.choice([0.5, 1.0, 1.25, 1.5]))
                    calls.append(('skin.set_detail', {'strength': v}))
                    ref['detail'] = v
                else:
                    r = SK.REDNESS_REGIONS[int(rng.integers(0, 5))]
                    v = float(rng.choice([0.0, 0.1, 0.6]))
                    calls.append(('skin.set_redness', {'region': r, 'share': v}))
                    ref['red'][r] = v
            want = {'index': ref['index'], 'tone': ref['tone'], 'oiliness': ref['oiliness'], 'detail': ref['detail'],
                    'tone_offset': {'lighter_share': ref['lighter_share'], 'warmer_share': ref['warmer_share']},
                    'redness': {r: v for r, v in ref['red'].items() if v != 0.0}}
            self.assertEqual(SK.canonical(SK.spec_of(doc_of(calls).slots)), SK.canonical(want), calls)


class CheckCall(unittest.TestCase):
    """skin.check_call (R-P1-2; review S3): the head record a call is checked with. The head's own index and tone
    when present, a fill only for what is missing, the document's values win in the spec, bad rows refused."""
    HEAD = {'index': 5, 'tone': 'T3_tan'}

    def test_the_heads_own_record(self):
        self.assertEqual(SK.check_call(doc_of([]).slots, dict(self.HEAD)), self.HEAD)
        self.assertEqual(SK.check_call(doc_of([('skin.set_tone', {'tone': 'T1_light'})]).slots, dict(self.HEAD)),
                         self.HEAD)
        self.assertEqual(SK.check_call(doc_of([]).slots, {'index': 152, 'tone': 'T4_deep'}),
                         {'index': 152, 'tone': 'T4_deep'})

    def test_fills_only_what_is_missing(self):
        first = SK.tones_active()[0]
        self.assertEqual(SK.check_call(doc_of([]).slots, None), {'index': 0, 'tone': first})
        self.assertEqual(SK.check_call(doc_of([]).slots, {'index': 9}), {'index': 9, 'tone': first})
        self.assertEqual(SK.check_call(doc_of([]).slots, {'tone': 'T2_medium'}), {'index': 0, 'tone': 'T2_medium'})
        self.assertEqual(SK.check_call(doc_of([]).slots, {'index': None, 'tone': None}), {'index': 0, 'tone': first})

    def test_document_values_win_in_the_spec(self):
        for calls, want in (([('skin.set_tone', {'tone': 'T1_light'})], (5, 'T1_light')),
                            ([('skin.set_texture', {'index': 40})], (40, 'T3_tan')),
                            ([('skin.set_texture', {'index': 40}), ('skin.set_tone', {'tone': 'T4_deep'})],
                             (40, 'T4_deep'))):
            slots = doc_of(calls).slots
            fill = SK.check_call(slots, dict(self.HEAD))
            s = SK.spec_of(slots, fill)
            self.assertEqual((s['index'], s['tone']), want)
        slots = doc_of([('skin.set_tone', {'tone': 'T1_light'})]).slots       # no head: the fill gives index 0
        self.assertEqual(SK.spec_of(slots, SK.check_call(slots, None))['index'], 0)

    def test_bad_rows_are_refused(self):
        for calls in ([('skin.set_glow', {'share': 0.5})],
                      [('skin.set_oiliness', {'share': 1.5})],
                      [('skin.set_oiliness', {'amount': 0.5})],
                      [('skin.set_tone', {'tone': 'T5_dark'})],
                      [('skin.set_redness', {'region': 'elbow', 'share': 0.3})]):
            with self.subTest(calls=calls[0][0]), self.assertRaises(SK.SkinRefused):
                SK.check_call(doc_of(calls).slots, dict(self.HEAD))
        for head in (['not', 'a', 'mapping'], {'index': True, 'tone': 'T1_light'}, {'index': 153, 'tone': 'T1_light'}):
            with self.assertRaises(SK.SkinRefused):
                SK.check_call(doc_of([]).slots, head)


class Numbers(unittest.TestCase):
    """S-5 (oiliness, detail) and the material params."""

    def test_oiliness(self):
        want = {0.0: (1.2, 0.8), 0.25: (1.1, 0.9), 0.5: (1.0, 1.0), 0.75: (0.925, 1.125), 1.0: (0.85, 1.25)}
        for s, (r, p) in want.items():
            gr, gs = SK.oiliness_gains(s)
            self.assertAlmostEqual(gr, r, places=12)
            self.assertAlmostEqual(gs, p, places=12)
        self.assertEqual(SK.oiliness_gains(0.5), (1.0, 1.0))
        g = np.array([SK.oiliness_gains(s) for s in np.linspace(0, 1, 101)])
        self.assertTrue((np.diff(g[:, 0]) < 0).all() and (np.diff(g[:, 1]) > 0).all())
        with self.assertRaises(SK.SkinRefused):
            SK.oiliness_gains(1.01)

    def test_material_params(self):
        tree = ast.parse(text(GEN['mh_skin']))
        node = next(n.value for n in tree.body if isinstance(n, ast.Assign) and
                    any(isinstance(t, ast.Name) and t.id == 'DEFAULTS' for t in n.targets))
        d = {k.value: v.value for k, v in zip(node.keys, node.values) if isinstance(v, ast.Constant)}
        self.assertEqual((d['spec_mult'], d['normal_strength'], d['roughness_mult']), (1.0, 1.0, 1.0))
        start = Spec.START
        s = SK.spec_of(doc_of(start).slots)
        self.assertEqual(SK.material_params(s, 0.83), {'roughness_mult': 0.83})     # the generator's dict
        s = SK.spec_of(doc_of(start + [('skin.set_oiliness', {'share': 1.0}),
                                       ('skin.set_detail', {'strength': 1.3})]).slots)
        p = SK.material_params(s, 0.8)
        self.assertAlmostEqual(p['roughness_mult'], 0.8 * 0.85, places=12)
        self.assertAlmostEqual(p['spec_mult'], 1.25, places=12)
        self.assertEqual(p['normal_strength'], 1.3)


def lab_to_linear(L, a, b):
    """CIE Lab (D65) -> linear sRGB."""
    fy = (L + 16.0) / 116.0
    fx, fz = fy + a / 500.0, fy - b / 200.0
    e, k = 216.0 / 24389.0, 24389.0 / 27.0
    finv = [f ** 3 if f ** 3 > e else (116.0 * f - 16.0) / k for f in (fx, fy, fz)]
    xyz = np.array(finv) * np.array([0.95047, 1.0, 1.08883])
    M = np.array([[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560],
                  [0.0556434, -0.2040259, 1.0572252]])
    return M @ xyz


def linear_to_lab(rgb):
    M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = (M @ np.asarray(rgb, dtype=np.float64)) / np.array([0.95047, 1.0, 1.08883])
    e, k = 216.0 / 24389.0, 24389.0 / 27.0
    f = np.where(xyz > e, np.cbrt(xyz), (k * xyz + 16.0) / 116.0)
    return np.array([116.0 * f[1] - 16.0, 500.0 * (f[0] - f[1]), 200.0 * (f[1] - f[2])])


class GainMath(unittest.TestCase):
    """S-6: the gains in numpy (the nodes' arithmetic) on Sim2's T1-T4 Lab anchors plus a mid colour."""
    COLOURS = [lab_to_linear(68.0 - 10.0 * i, 11.0 + 1.5 * i, 15.0 + 2.0 * i) for i in range(4)] + \
        [np.array([0.18, 0.18, 0.18])]

    @staticmethod
    def boxes():
        return {'cheeks': [SK.uv_box(b) for b in SK.label_regions(GEN['labels'])['cheek']]}   # one source: skin_labels

    def test_anchors_in_range(self):
        for c in self.COLOURS:
            self.assertTrue(((c > 0.0) & (c * 1.6 < 1.0) & (c * 1.15 * 1.1 < 1.0)).all(), c)   # no clamp here

    @needs_labels
    def test_redness(self):
        self.BOXES = self.boxes()
        (a0, a1, av0, av1), (b0, b1, bv0, bv1) = sorted(self.BOXES['cheeks'])
        u, v = np.array([(a0 + a1) / 2, (b0 + b1) / 2]), np.array([(av0 + av1) / 2, (bv0 + bv1) / 2])   # inside
        for c in self.COLOURS:
            rgb = np.tile(c, (2, 1))
            same = SK.apply_redness(rgb, u, v, {'cheeks': 0.0}, self.BOXES)
            self.assertEqual(same.tobytes(), rgb.tobytes())                        # identity at share 0
            a = [linear_to_lab(SK.apply_redness(rgb, u, v, {'cheeks': s}, self.BOXES)[0])[1]
                 for s in (0.0, 0.15, 0.3, 0.45, 0.6)]
            self.assertTrue((np.diff(a) > 0).all(), a)
            uo = np.array([a1 + SK.FEATHER_UV, (a1 + b0) / 2, a0 - SK.FEATHER_UV - 1e-9])  # at / beyond the feather
            vo = np.full(3, (av0 + av1) / 2)
            self.assertGreater(b0 - a1, 2 * SK.FEATHER_UV)                       # the middle probe is outside both
            out = SK.apply_redness(np.tile(c, (3, 1)), uo, vo, {'cheeks': 0.6}, self.BOXES)
            self.assertEqual(out.tobytes(), np.tile(c, (3, 1)).tobytes())
            with self.assertRaises(SK.SkinRefused):
                SK.apply_redness(rgb, u, v, {'nose': 0.2}, self.BOXES)
        g = SK.apply_redness(np.tile(self.COLOURS[0], (2, 1)), u, v, {'cheeks': 0.6}, self.BOXES)
        self.assertEqual(g[:, 1:].tobytes(), np.tile(self.COLOURS[0], (2, 1))[:, 1:].tobytes())   # G, B unchanged

    def test_mask(self):
        """R3b's soft blob: smoothstep(1 - r2), r2 the squared elliptical radius about the box centre with semi-axes of
        half the box plus the feather: 1 at the centre, 0.5 at r2 = 0.5, 0 on and outside that ellipse."""
        b = [(0.4, 0.6, 0.4, 0.6)]
        f = SK.FEATHER_UV
        a = 0.1 + f                                                  # each semi-axis
        m = SK.redness_mask(np.array([0.5, 0.6, 0.5 + a / math.sqrt(2.0), 0.6 + f, 0.6 + 2 * f, 0.5, 0.5]),
                            np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5 - a / math.sqrt(2.0), 0.6 + 2 * f]), b)
        self.assertEqual(list(m[[0, 4, 6]]), [1.0, 0.0, 0.0])
        x = 1.0 - (0.1 / a) ** 2                                     # on the box's own edge: inside the ellipse
        self.assertAlmostEqual(m[1], x * x * (3.0 - 2.0 * x), places=12)
        self.assertTrue(0.0 < m[1] < 0.5)
        self.assertAlmostEqual(m[2], 0.5, places=12)
        self.assertAlmostEqual(m[3], 0.0, places=12)                 # on the ellipse (the box grown by the feather)
        self.assertAlmostEqual(m[5], 0.5, places=12)
        x = np.linspace(0.55, 0.65, 2001)
        mm = SK.redness_mask(x, np.full_like(x, 0.5), b)
        self.assertTrue((np.diff(mm) <= 0).all() and float(np.max(np.abs(np.diff(mm)))) < 0.01)

    def test_tone_offset(self):
        for c in self.COLOURS:
            self.assertEqual(SK.apply_tone_offset(c, 0.0, -0.0).tobytes(), c.tobytes())
            L = [linear_to_lab(SK.apply_tone_offset(c, l, 0.0))[0] for l in (-0.15, 0.0, 0.15)]
            self.assertTrue(np.diff(L).min() > 0, L)
            b = [linear_to_lab(SK.apply_tone_offset(c, 0.0, w))[2] for w in (-0.1, 0.0, 0.1)]
            self.assertTrue(np.diff(b).min() > 0, b)
        g = SK.tone_gain(0.1, 0.05)
        self.assertTrue(np.allclose(g, [1.1 * 1.05, 1.1, 1.1 * 0.95], rtol=0, atol=1e-15))
        self.assertEqual(SK.tone_gain().tolist(), [1.0, 1.0, 1.0])
        with self.assertRaises(SK.SkinRefused):
            SK.tone_gain(0.2, 0.0)

    def test_skin_dark_and_makeup(self):
        s = SK.spec_of(doc_of(Spec.START).slots)
        alb = np.array([0.31, 0.22, 0.17])
        self.assertEqual(SK.skin_dark_albedo(alb, s).tobytes(), alb.tobytes())
        s2 = SK.spec_of(doc_of(Spec.START + [('skin.set_tone_offset', {'lighter_share': 0.1}),
                                             ('skin.set_redness', {'region': 'chin', 'share': 0.5})]).slots)
        self.assertTrue(np.allclose(SK.skin_dark_albedo(alb, s2), alb * 1.1, rtol=0, atol=1e-15))
        self.assertEqual(SK.makeup_basis(s2), {'index': 17, 'tone': 'T3_tan',
                                               'tone_offset': {'lighter_share': 0.1, 'warmer_share': 0.0}})
        self.assertEqual(SK.skin_dark_albedo([0.31, 0.22, 0.17], s).tolist(), [0.31, 0.22, 0.17])   # the list form
        self.assertEqual(SK.skin_dark_albedo((1, 0, 0), s).tolist(), [1.0, 0.0, 0.0])
        for bad in (None, [0.3, 0.2], [0.3, 0.2, 0.1, 1.0], [0.3, float('nan'), 0.1], [0.3, 0.2, math.inf],
                    [True, 0.2, 0.1], ['0.3', 0.2, 0.1], np.zeros((3, 1)), np.zeros(4), 'abc', {'r': 1}, 0.3,
                    np.array(0.3), np.float64(0.3), np.zeros((0,))):
            with self.assertRaises(SK.SkinRefused, msg=repr(bad)[:40]):            # review 1806 item 6
                SK.skin_dark_albedo(bad, s)


class Regions(unittest.TestCase):
    """S-4: skin_labels' boxes (ast), v = 1 - y, and the feather's reach (draft 2 §5)."""

    @needs_labels
    def test_label_regions(self):
        R = SK.label_regions(GEN['labels'])
        self.assertEqual(R, {k: [tuple(b) for b in v] for k, v in module_assign(GEN['labels'], 'REGIONS').items()})
        self.assertEqual((len(R['cheek']), len(R['chin']), len(R['forehead'])), (2, 1, 1))
        x0, x1, y0, y1 = R['forehead'][0]
        self.assertEqual(SK.uv_box(R['forehead'][0]), (x0, x1, 1.0 - y1, 1.0 - y0))           # v = 1 - y
        self.assertLess(SK.uv_box(R['forehead'][0])[2], 1.0 - y0)
        for bs in R.values():
            for b in bs:
                u0, u1, v0, v1 = SK.uv_box(b)
                self.assertTrue(0 <= u0 < u1 <= 1 and 0 <= v0 < v1 <= 1)
        with self.assertRaises(ValueError):
            SK.uv_box((0.5, 0.4, 0.1, 0.2))

    @needs_labels
    def test_feather_reach(self):
        """FEATHER_UV stays off the lips from the chin box and off the eyes from the cheek and forehead boxes
        (the lip and eye bands are skin_labels' docstring's, read off the 2K maps; redness_regions reads them from
        the anchor file's SKIN_BANDS, so the test skips without that file)."""
        why = anchor_set_reason('SKIN_BANDS')
        if why:
            self.skipTest(why)
        import redness_regions as RR
        (e0, e1), lips = RR.bands()
        src = text(GEN['labels'])
        self.assertIn(f'eyes at y {e0}-{e1}', src)
        self.assertIn(f'lips y {lips[2]}-{lips[3]}', src)
        R = SK.label_regions(GEN['labels'])
        self.assertGreaterEqual(round(R['chin'][0][2] - lips[3], 12), SK.FEATHER_UV)
        self.assertGreaterEqual(round(min(b[2] for b in R['cheek']) - e1, 12), SK.FEATHER_UV)
        self.assertGreaterEqual(round(e0 - R['forehead'][0][3], 12), SK.FEATHER_UV)


# ===================================================================================================== start draw
def chernoff_delta(mu, k, alpha=1e-6):
    """The relative deviation d with P(|X - mu| >= d mu) <= alpha / k for a binomial count of mean mu
    (multiplicative Chernoff: <= 2 exp(-d^2 mu / 3), valid for d <= 1), so all k categories pass together with
    probability >= 1 - alpha for a uniform draw."""
    d = math.sqrt(3.0 * math.log(2.0 * k / alpha) / mu)
    assert d <= 1.0
    return d


def independent_draw(seed, eid, n_tones=4, n_index=153):
    """The registered construction, written out again here (a mutant of skin.py cannot change it). n_index: 153 for
    a person's skin (skin_draw), len(START_TEXTURES) for a build's start (episode_draw, R3b)."""
    e = eid.encode('utf-8')

    def u(c):
        h = hashlib.sha256(b'chargen skin_start v1\x00' + struct.pack('<Q', seed) + struct.pack('<I', len(e)) + e +
                           struct.pack('<I', c)).digest()
        return int.from_bytes(h[:8], 'little')
    return (u(0) * n_index) >> 64, (u(1) * n_tones) >> 64


class StartDraw(unittest.TestCase):
    def test_construction_and_determinism(self):
        tones = SK.tones_active()
        for j in range(50):
            eid = f'r2g-{j}' if j % 2 else f'episode/{j:05d}/ü'
            i, t = SK.skin_draw(20261450, eid)
            ii, ti = independent_draw(20261450, eid)
            self.assertEqual((i, t), (ii, tones[ti]))
            self.assertEqual(SK.skin_draw(20261450, eid), (i, t))
        for j in range(50):                                        # R3b: a build's start draws from the start looks
            eid = f'r2g-{j}' if j % 2 else f'episode/{j:05d}/ü'
            ii, ti = independent_draw(20261450, eid, n_index=len(SK.START_TEXTURES))
            self.assertEqual(SK.episode_draw(20261450, eid), (SK.START_TEXTURES[ii], tones[ti]))
            self.assertEqual(SK.episode_draw(20261450, eid)[1], SK.skin_draw(20261450, eid)[1])     # the same tone
        i1, t1 = SK.episode_draw(20261450, 'e1')
        self.assertEqual(SK.skin_start(20261450, 'e1'), [('skin.set_texture', {'index': i1}),   # the draw, unchanged
                                                         ('skin.set_tone', {'tone': t1}),
                                                         ('skin.set_tone_offset', {'lighter_share': 0.0,   # P6b: the
                                                                                   'warmer_share': 0.0})])  # default
        self.assertEqual(SK.START_DEFAULTS, (('skin.set_tone_offset', {'lighter_share': SK.DEFAULTS['lighter_share'],
                                                                       'warmer_share': SK.DEFAULTS['warmer_share']}),))
        P = api_prims()                                            # the api.json defaults, not drawn values
        self.assertEqual(SK.START_DEFAULTS[0][1], {a: P['skin.set_tone_offset'][a]['default']
                                                   for a in ('lighter_share', 'warmer_share')})
        a = SK.skin_start(20261450, 'e1')
        a[2][1]['lighter_share'] = 0.1                             # a copy each time: START_DEFAULTS is never touched
        self.assertEqual(SK.skin_start(20261450, 'e1')[2][1]['lighter_share'], 0.0)
        r = SK.start_record(20261450, 'e1')
        self.assertEqual((r['version'], r['n_index'], r['tones']), ('skin_start_v1', 153, list(tones)))
        self.assertEqual((r['index'], r['tone']), SK.skin_draw(20261450, 'e1'))

    def test_across_processes(self):
        code = ('import sys; sys.path.insert(0, sys.argv[1]); from prim import skin as S; '
                'print([S.skin_draw(20261451, "ep%d" % j) for j in range(30)])')
        out = subprocess.run([sys.executable, '-I', '-B', '-c', code, SS], capture_output=True, text=True,
                             timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        self.assertEqual(out.stdout.strip(), repr([SK.skin_draw(20261451, 'ep%d' % j) for j in range(30)]))

    def test_inputs(self):
        for seed in (-1, 2 ** 64, True, 1.5, '3', None):
            with self.assertRaises(ValueError, msg=repr(seed)):
                SK.skin_draw(seed, 'e')
        for eid in ('', 3, None, 'x' * 513, '\ud800'):
            with self.assertRaises(ValueError, msg=repr(eid)[:20]):
                SK.skin_draw(1, eid)
        SK.skin_draw(2 ** 64 - 1, 'x' * 512)
        self.assertEqual(SK.skin_draw(np.int64(20261452), 'e'), SK.skin_draw(20261452, 'e'))
        self.assertNotEqual([SK.skin_draw(20261452, f'e{j}') for j in range(20)],
                            [SK.skin_draw(20261453, f'e{j}') for j in range(20)])

    def test_shares(self):
        """153,000 ids (seed 20261450): every index, every tone and every (index, tone) cell within its Chernoff
        bound at a family-wise alpha of 1e-6 (chernoff_delta's docstring; draft 2 §7.3)."""
        n = 153 * 1000
        draws = [SK.skin_draw(20261450, f'id{j}') for j in range(n)]
        tones = SK.tones_active()
        idx = np.bincount([d[0] for d in draws], minlength=153)
        self.assertEqual(idx.shape, (153,))
        mu = n / 153
        self.assertLessEqual(float(np.max(np.abs(idx - mu))), chernoff_delta(mu, 153) * mu)
        tn = np.array([sum(1 for d in draws if d[1] == t) for t in tones])
        mu = n / len(tones)
        self.assertLessEqual(float(np.max(np.abs(tn - mu))), chernoff_delta(mu, len(tones)) * mu)
        ti = {t: k for k, t in enumerate(tones)}
        joint = np.bincount([d[0] * len(tones) + ti[d[1]] for d in draws], minlength=153 * len(tones))
        mu = n / (153 * len(tones))
        self.assertLessEqual(float(np.max(np.abs(joint - mu))), chernoff_delta(mu, joint.size) * mu)

    def test_gated_fifth_tone(self):
        """Once G19 registers its tone the draw is uniform over five (20,000 ids, seed 20261451)."""
        five = SK.tones_active() + ('GATED',)
        n = 20000
        c = np.bincount([five.index(SK.skin_draw(20261451, f'g{j}', tones=five)[1]) for j in range(n)], minlength=5)
        mu = n / 5
        self.assertLessEqual(float(np.max(np.abs(c - mu))), chernoff_delta(mu, 5) * mu)

    def test_the_default_row_is_a_no_op_for_every_draw(self):
        """The 15:05 must and P6b NIT 2, structural (no library): for every draw (153 indices x each active tone)
        under 4 mixes of the other skin rows, the document with the start's default row skin.set_tone_offset(0, 0)
        gives the same spec bytes (canonical JSON: what cache.spec_key hashes and the worker receives) and the same
        material bytes (material_params at two roughness bases) as the document without it, and its gain is the
        identity. (m1_skin_start_test's no-op test adds the library fields on the 4 pinned starts.)"""
        offset = list(SK.START_DEFAULTS)
        mixes = ([], [('skin.set_oiliness', {'share': 0.7})],
                 [('skin.set_detail', {'strength': 1.3}), ('skin.set_redness', {'region': 'nose', 'share': 0.3})],
                 [('skin.set_oiliness', {'share': 0.2}), ('skin.set_detail', {'strength': 0.8})] +
                 [('skin.set_redness', {'region': r, 'share': 0.25}) for r in SK.REDNESS_REGIONS])
        n = 0
        for i in range(153):
            for t in SK.tones_active():
                draw = [('skin.set_texture', {'index': i}), ('skin.set_tone', {'tone': t})]
                for m in mixes:
                    a = SK.spec_of(doc_of(draw + offset + m).slots, None)
                    z = SK.spec_of(doc_of(draw + m).slots, None)
                    self.assertEqual(SK.canonical(a).encode(), SK.canonical(z).encode(), (i, t, len(m)))
                    for rb in (0.35, 0.6):
                        self.assertEqual(json.dumps(SK.material_params(a, rb), sort_keys=True).encode(),
                                         json.dumps(SK.material_params(z, rb), sort_keys=True).encode(), (i, t, rb))
                    self.assertEqual(SK.tone_gain(**a['tone_offset']).tobytes(), SK.tone_gain().tobytes())
                    n += 1
        self.assertEqual(n, 153 * len(SK.tones_active()) * len(mixes))

    def test_start_document_builds(self):
        """The drawn slots alone give a spec (no head record), and the agent can change them as usual."""
        calls = SK.skin_start(20261450, 'ep-a')
        s = SK.spec_of(doc_of(calls).slots, None)
        self.assertEqual((s['index'], s['tone']), SK.episode_draw(20261450, 'ep-a'))
        s = SK.spec_of(doc_of(calls + [('skin.set_texture', {'index': 3})]).slots, None)
        self.assertEqual(s['index'], 3)


# ===================================================================================================== imports
class Imports(unittest.TestCase):
    """S-8 and S-9."""

    def test_canonical_is_cache_canon_json(self):
        import cache
        s = SK.spec_of(doc_of(Spec.START + [('skin.set_redness', {'region': 'chin', 'share': 0.25})]).slots)
        self.assertEqual(SK.canonical(s), cache.canon_json(s))
        self.assertEqual(SK.canonical({'t': 'é'}), cache.canon_json({'t': 'é'}))     # ensure_ascii=False, as cache
        self.assertEqual(SK.canonical({'t': 'é'}), '{"t":"é"}')
        with self.assertRaises(ValueError):
            SK.canonical({'x': float('nan')})

    def test_pure_imports(self):
        code = ('import sys; sys.path.insert(0, sys.argv[1]); import prim.skin, prim.looks; '
                'bad = sorted(m for m in sys.modules if m in ("bpy", "PIL") or m.startswith(("mh_", "bpy.", "PIL."))); '
                'print(bad)')
        out = subprocess.run([sys.executable, '-I', '-B', '-c', code, SS], capture_output=True, text=True, timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        self.assertEqual(out.stdout.strip(), '[]')

    def test_sim2_slot_names(self):
        src = text(GEN['sim2'])
        for key in ("('skin.set_tone', ())", "('skin.set_tone_offset', ())"):
            self.assertIn(key, src)
        self.assertIn("get('lighter_share', 0.0)", src)
        self.assertEqual(SD._sel('skin.set_tone', {'tone': 'T1_light'}), ())
        self.assertEqual(SD._sel('skin.set_tone_offset', {'lighter_share': 0.1}), ())
        self.assertEqual(SD._sel('skin.set_redness', {'region': 'nose', 'share': 0.1}), (('region', 'nose'),))


if __name__ == '__main__':
    unittest.main()
