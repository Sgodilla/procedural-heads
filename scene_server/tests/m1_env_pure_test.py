"""P3 pure tests of the env chain's authority side: prim/env.py (rows, spec, mh_env calls, start env, set_hdri's reply
and text, find) and prim/hdri_manifest.py (the manifest's and the subset's fail-closed checks). P3 PREREG §9.1 (E-1 ..
E-10). chargen scene_server, 15 Nov 2026. Plain Python; no Blender; no HDRI data (the manifests here are synthetic,
with made-up ids); mh_env's env_draw is imported (pure Python) only to compare the start rig's numbers.

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_env_pure_test.py

Seeds (P3 block 20261600-20261699): E-2's random documents 20261601.
"""
import hashlib
import json
import math
import os
import random
import shutil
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
for _p in (os.path.join(PRIMS, 'proto', 'tests'), os.path.join(PRIMS, 'proto'), PRIMS, SS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common import S, SD, TestSim  # noqa: E402  (proto's test world: a synthetic server)
from prim import env as E  # noqa: E402
from prim import hdri_manifest as HM  # noqa: E402
from serverlib import wb_rule  # noqa: E402

API = os.path.join(PRIMS, 'api.json')
SEED = 20261601


def read_bytes(p):
    with open(p, 'rb') as f:
        return f.read()


def api_rows():
    with open(API) as f:
        a = json.load(f)
    out = {}

    def walk(o):
        if isinstance(o, dict):
            if str(o.get('name', '')).startswith('env.') and 'args' in o:
                out[o['name']] = o
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(a)
    return out


def env_draw():
    p = os.path.join(ROOT, 'mh_env')
    if p not in sys.path:
        sys.path.insert(0, p)
    import env_draw as D
    return D


# ------------------------------------------------------------------------------------------- synthetic manifests
def fake_entry(md5, i):
    return {'hdri_id': f'fake_{i:03d}', 'md5': md5, 'map_sha256': hashlib.sha256(f'map{i}'.encode()).hexdigest(),
            'mean_lum': 1.0 + i, 'version': 'v3', 'file': f'fake_{i:03d}_4k.exr', 'size': 1000 + i}


def fake_set(n=4, classes=('studio', 'park_nature')):
    """(manifest bytes, sha256, folder) of n made-up rows, with its subset and maps written to a new folder."""
    d = tempfile.mkdtemp(prefix='m1env-')
    os.makedirs(os.path.join(d, HM.MAPS_DIR))
    rows, stats = [], {}
    for i in range(n):
        md5 = hashlib.md5(f'file{i}'.encode()).hexdigest()
        blob = f'mapbytes{i}'.encode()
        e = fake_entry(md5, i)
        e['map_sha256'] = hashlib.sha256(blob).hexdigest()
        with open(os.path.join(d, HM.MAPS_DIR, HM.map_name(md5)), 'wb') as f:
            f.write(blob)
        stats[HM.stats_key(md5)] = e
        rows.append({'id': e['hdri_id'], 'class': classes[i % len(classes)], 'md5': md5,
                     'files_hash': f'fh{i}', 'whitebalance_k': None if i == 1 else 5000.0 + 500 * i,
                     'map_sha256': e['map_sha256'], 'entry_sha256': HM.sha256_bytes(HM.canonical(e))})
    sub = HM.canonical({'meta': {'n': n}, 'stats': stats})
    with open(os.path.join(d, HM.SUBSET_NAME), 'wb') as f:
        f.write(sub)
    mfst = {'schema': HM.SCHEMA, 'n': n, 'rows': rows, 'subset': {'file': HM.SUBSET_NAME, 'sha256': HM.sha256_bytes(sub)},
           'sources': {k: 'e' * 64 for k in HM.SOURCE_KEYS}, 'builder': {'path': 'x', 'sha256': 'f' * 64}}
    raw = HM.canonical(mfst)
    with open(os.path.join(d, 'hdri_manifest.json'), 'wb') as f:
        f.write(raw)
    return raw, HM.sha256_bytes(raw), d


def doc_of(calls):
    """A scene_doc Document (the real server's form) from (name, kw) calls."""
    d = SD.Document(sums=True)
    for i, (n, kw) in enumerate(calls):
        d.apply(n, dict(kw), i + 1)
    return d


class Rows(unittest.TestCase):
    """E-1: ARGS, DEFAULTS, RANGES and KINDS are api.json's."""

    def test_rows_args_defaults_ranges_are_api_jsons(self):
        rows = api_rows()
        self.assertEqual(sorted(rows), sorted(E.ROWS))
        for n in E.ROWS:
            got = [a['name'] for a in rows[n]['args']]
            self.assertEqual(tuple(got), E.ARGS[n], n)
            for a in rows[n]['args']:
                if n in E.DEFAULTS:
                    self.assertEqual(E.DEFAULTS[n][a['name']], a.get('default'), (n, a['name']))
                r = a.get('range')
                if (n, a['name']) in E.RANGES:
                    self.assertEqual(list(E.RANGES[(n, a['name'])]), r, (n, a['name']))
                elif isinstance(r, list) and r and all(isinstance(x, (int, float)) for x in r) and len(r) == 2:
                    self.fail(f'{n} {a["name"]}: a numeric range prim/env.py does not check')
        self.assertEqual(tuple(rows['env.add_light']['args'][0]['range']), E.KINDS)
        self.assertEqual(tuple(rows['env.add_light']['args'][9]['range']), E.COLOUR_FROM)
        self.assertEqual(E.MAX_LIGHTS, S.MAX_LIGHTS)
        self.assertEqual(E.MAX_STR, S.MAX_STR)

    def test_constants_are_mh_envs_and_wb_rules(self):
        D = env_draw()
        self.assertEqual(E.NEUTRAL_K, D.NEUTRAL_K)
        self.assertEqual(E.NEUTRAL_K, wb_rule.NEUTRAL_K)
        self.assertEqual(E.COLOUR_MODEL, D.COLOUR_MODEL)
        self.assertEqual(HM.STATS_VERSION + '|md5:' + 'a' * 32, HM.stats_key('a' * 32))


class Spec(unittest.TestCase):
    """E-2 .. E-5: the spec from the document."""

    @classmethod
    def setUpClass(cls):
        cls.raw, cls.sha, cls.dir = fake_set()
        cls.mfst = HM.parse(cls.raw, cls.sha)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def spec(self, calls):
        return E.spec_of(doc_of(calls).slots, self.mfst)

    def test_grey_world_and_light_resolve(self):
        s = self.spec([('env.set_grey_world', {}), ('env.add_light', {'kind': 'lamp', 'power_w': 20})])
        self.assertEqual(s['world'], {'kind': 'grey', 'level': 0.35, 'rgb': [0.5, 0.5, 0.52]})
        L = s['lights'][0]
        self.assertEqual(L, {'name': 'light1', 'kind': 'lamp', 'azimuth_deg': 0.0, 'elevation_deg': 10.0,
                             'distance_m': 1.5, 'size_m': 0.5, 'power_w': 20.0, 'colour_k': None,
                             'reference_k': 6500.0, 'rgb': None, 'colour_from': None, 'colour_model': 'bradford'})
        self.assertIs(type(L['power_w']), float)

    def test_hdri_world_reference_k_scene_is_the_rows_whitebalance(self):
        ids = self.mfst.ids
        s = self.spec([('env.set_hdri', {'hdri_id': ids[0]}), ('env.add_light', {'kind': 'lamp', 'power_w': 5,
                                                                                  'colour_k': 3000})])
        w = s['world']
        self.assertEqual((w['kind'], w['md5'], w['rotation_deg'], w['strength']),
                         ('hdri', self.mfst.rows[ids[0]]['md5'], 0.0, 1.0))
        self.assertEqual(w['manifest_sha256'], self.sha)
        self.assertEqual(s['lights'][0]['reference_k'], self.mfst.rows[ids[0]]['whitebalance_k'])
        s1 = self.spec([('env.set_hdri', {'hdri_id': ids[1]}), ('env.add_light', {'kind': 'lamp', 'power_w': 5})])
        self.assertIsNone(self.mfst.rows[ids[1]]['whitebalance_k'])
        self.assertEqual(s1['lights'][0]['reference_k'], 6500.0)          # no whitebalance: 6500 K, never None
        s2 = self.spec([('env.set_hdri', {'hdri_id': ids[0]}),
                        ('env.add_light', {'kind': 'lamp', 'power_w': 5, 'reference_k': 4000})])
        self.assertEqual(s2['lights'][0]['reference_k'], 4000.0)

    def test_defaults_only_equals_no_call_and_explicit_equals_omitted(self):
        """E-3 (P-3 pure half): every defaulted argument, explicit or omitted, gives one spec."""
        base = [('env.set_grey_world', {})]
        light = {'kind': 'fill', 'power_w': 3.0}
        a = self.spec(base + [('env.add_light', light)])
        n_int = 0
        for k, v in E.DEFAULTS['env.add_light'].items():
            if v is None or k == 'name':
                continue
            forms = [v] + ([int(v)] if isinstance(v, float) and v.is_integer() else [])   # JSON 0 arrives as an int
            for f in forms:
                b = self.spec(base + [('env.add_light', dict(light, **{k: f}))])
                self.assertEqual(E.canonical(a), E.canonical(b), f'{k}={f!r}')
            n_int += len(forms) - 1
        self.assertGreater(n_int, 0, 'no integer-valued float default: the int form is not tested')
        for k, v in E.DEFAULTS['env.set_grey_world'].items():
            self.assertEqual(E.canonical(self.spec([('env.set_grey_world', {k: v})])),
                             E.canonical(self.spec(base)), k)
        hid = self.mfst.ids[2]
        h0 = self.spec([('env.set_hdri', {'hdri_id': hid})])
        for k, v in E.DEFAULTS['env.set_hdri'].items():
            if v is not None:
                for f in [v] + ([int(v)] if isinstance(v, float) and v.is_integer() else []):
                    self.assertEqual(E.canonical(self.spec([('env.set_hdri', {'hdri_id': hid, k: f})])),
                                     E.canonical(h0), f'{k}={f!r}')
        # start doc + set_grey_world() changes nothing
        st = E.start_calls()
        self.assertEqual(E.canonical(self.spec(st)), E.canonical(self.spec(st + [('env.set_grey_world', {})])))
        # clear_lights on a document with no light leaves the spec
        self.assertEqual(E.canonical(self.spec(base)), E.canonical(self.spec(base + [('env.clear_lights', {})])))

    def test_removed_equals_never_had(self):
        base = [('env.set_grey_world', {}), ('env.add_light', {'kind': 'lamp', 'power_w': 1.0, 'name': 'a'})]
        one = self.spec(base)
        two = self.spec(base + [('env.add_light', {'kind': 'ring', 'power_w': 2.0, 'name': 'b'}),
                                ('env.remove_light', {'name': 'b'})])
        self.assertEqual(E.canonical(one), E.canonical(two))
        cl = self.spec(base + [('env.clear_lights', {})])
        self.assertEqual(cl['lights'], [])

    def test_auto_names_follow_the_documents_counter(self):
        s = self.spec([('env.set_grey_world', {}), ('env.add_light', {'kind': 'lamp', 'power_w': 1.0}),
                       ('env.add_light', {'kind': 'lamp', 'power_w': 1.0, 'name': 'key'}),
                       ('env.remove_light', {'name': 'light1'}),
                       ('env.add_light', {'kind': 'lamp', 'power_w': 1.0})])
        self.assertEqual([x['name'] for x in s['lights']], ['key', 'light3'])

    def test_refusals_fail_closed(self):
        ids = self.mfst.ids
        bad = {
            'no_world': [('env.add_light', {'kind': 'lamp', 'power_w': 1.0})],
            'gel_and_colour_k': [('env.set_grey_world', {}),
                                 ('env.add_light', {'kind': 'lamp', 'power_w': 1.0, 'colour_k': 3000,
                                                    'gel_rgb': [1, 1, 1]})],
            'no_power': [('env.set_grey_world', {}), ('env.add_light', {'kind': 'lamp'})],
            'kind': [('env.set_grey_world', {}), ('env.add_light', {'kind': 'sun', 'power_w': 1.0})],
            'range': [('env.set_grey_world', {}), ('env.add_light', {'kind': 'lamp', 'power_w': 0.01})],
            'rgb_len': [('env.set_grey_world', {'rgb': [0.5, 0.5]})],
            'nan': [('env.set_grey_world', {'level': float('nan')})],
            'bool': [('env.set_grey_world', {'level': True})],
            'unknown_hdri': [('env.set_hdri', {'hdri_id': 'not_a_row'})],
        }
        for case, calls in bad.items():
            with self.assertRaises(E.EnvRefused, msg=case):
                self.spec(calls)
        slots = dict(doc_of([('env.set_grey_world', {})]).slots)
        slots[('env.set_hdri', ())] = {'hdri_id': ids[0]}
        with self.assertRaises(E.EnvRefused):
            E.spec_of(slots, self.mfst)                                 # two world slots (Q7: never in a document)
        with self.assertRaises(E.EnvRefused):
            E.spec_of({('env.set_hdri', ()): {'hdri_id': ids[0]}}, None)   # no manifest: no HDRI
        slots = dict(doc_of([('env.set_grey_world', {})]).slots)
        for i in range(E.MAX_LIGHTS + 1):
            slots[('env.add_light', (('n', i + 1),))] = {'kind': 'lamp', 'power_w': 1.0}
        with self.assertRaises(E.EnvRefused):
            E.spec_of(slots, self.mfst)
        slots = dict(doc_of([('env.set_grey_world', {})]).slots)
        slots[('env.add_light', (('n', 1),))] = {'kind': 'lamp', 'power_w': 1.0, 'name': 'x'}
        slots[('env.add_light', (('n', 2),))] = {'kind': 'lamp', 'power_w': 1.0, 'name': 'x'}
        with self.assertRaises(E.EnvRefused):
            E.spec_of(slots, self.mfst)

    def test_unknown_hdri_agent_text_is_the_request_layers(self):
        try:
            self.spec([('env.set_hdri', {'hdri_id': 'not_a_row'})])
        except E.EnvRefused as e:
            self.assertEqual(e.agent_text, E.unknown_hdri_text('not_a_row'))
            self.assertNotIn(self.sha[:8], e.agent_text)

    def test_random_documents_spec_is_order_free_and_pure(self):
        """E-2: 200 random env call sequences (seed 20261601): spec_of is a function of the slots (the same
        document twice gives the same bytes), and calls_of's lights are the spec's, in seq order."""
        rng = random.Random(SEED)
        ids = list(self.mfst.ids)
        for _ in range(200):
            calls = [('env.set_grey_world', {})]
            for _j in range(rng.randrange(1, 12)):
                r = rng.random()
                if r < 0.2:
                    calls.append(('env.set_hdri', {'hdri_id': rng.choice(ids),
                                                   'rotation_deg': round(rng.uniform(0, 360), 2)}))
                elif r < 0.3:
                    calls.append(('env.set_grey_world', {'level': round(rng.random(), 3)}))
                elif r < 0.8:
                    d = doc_of(calls)
                    if len(d.lights()) < E.MAX_LIGHTS:
                        calls.append(('env.add_light', {'kind': rng.choice(E.KINDS),
                                                        'power_w': round(rng.uniform(0.1, 100), 3)}))
                elif r < 0.9:
                    d = doc_of(calls)
                    if d.lights():
                        calls.append(('env.remove_light', {'name': rng.choice(sorted(d.lights()))}))
                else:
                    calls.append(('env.clear_lights', {}))
            s1, s2 = self.spec(calls), self.spec(calls)
            self.assertEqual(E.canonical(s1), E.canonical(s2))
            c = E.calls_of(s1)
            self.assertEqual([x['args']['name'] for x in c[2:]], [x['name'] for x in s1['lights']])
            self.assertEqual(c[0], {'tool': 'env.lights_clear', 'args': {}})


class WorldSlot(unittest.TestCase):
    """E-9: set_hdri and set_grey_world fill one slot; the later call wins; the reply notes the replace."""

    def test_one_world_slot_in_the_document(self):
        d = doc_of([('env.set_hdri', {'hdri_id': 'fake_000', 'rotation_deg': 90.0}), ('env.set_grey_world', {})])
        self.assertEqual(sorted(k[0] for k in d.slots), ['env.set_grey_world'])
        d = doc_of([('env.set_grey_world', {'level': 0.2}), ('env.set_hdri', {'hdri_id': 'fake_000'})])
        self.assertEqual(sorted(k[0] for k in d.slots), ['env.set_hdri'])
        d = doc_of([('env.set_hdri', {'hdri_id': 'fake_000', 'rotation_deg': 90.0}),
                    ('env.set_hdri', {'hdri_id': 'fake_001'})])
        self.assertEqual(d.slots[('env.set_hdri', ())], {'hdri_id': 'fake_001', 'rotation_deg': 90.0})   # merges
        for sums in (False, True):                        # the same rule on Sim2's path and the real server's
            d = SD.Document(sums=sums)
            d.apply('env.set_hdri', {'hdri_id': 'fake_000'}, 1)
            d.apply('env.set_grey_world', {}, 2)
            self.assertEqual([k[0] for k in d.slots], ['env.set_grey_world'])

    def test_the_reply_notes_the_replace_and_undo_brings_it_back(self):
        raw, sha, folder = fake_set()
        try:
            mfst = HM.parse(raw, sha)

            class Sim(TestSim):
                def catalogue(self, kind):
                    return list(mfst.ids) if kind == 'hdri' else None

            srv = S.Server(Sim(), budget=0, publish=False)
            tok = srv.attach('client')
            srv.begin('a', client=tok)
            srv.handle('env.set_hdri', {'hdri_id': mfst.ids[0]}, client=tok)
            srv.end(True)
            srv.begin('b', client=tok)
            srv.handle('env.set_grey_world', {}, client=tok)
            r = srv.end(True)
            notes = json.dumps(r)
            self.assertIn('env.set_grey_world: replaced the world env.set_hdri set', notes)
            self.assertEqual([k[0] for k in srv.doc.slots if k[0].startswith('env.')], ['env.set_grey_world'])
            srv.begin('u', client=tok)
            srv.handle('doc.undo', {'cells': 1}, client=tok)
            srv.end(True)
            self.assertEqual([k[0] for k in srv.doc.slots if k[0].startswith('env.')], ['env.set_hdri'])
        finally:
            shutil.rmtree(folder, ignore_errors=True)


class Calls(unittest.TestCase):
    """E-6: calls_of's form is env_draw's record form; the start env is env_draw.rig_calls('studio', 20.0)."""

    def test_start_env_is_the_studio_rig(self):
        D = env_draw()
        rig = D.rig_calls('studio', E.START_AZ_OFFSET_DEG)
        got = E.calls_of(E.spec_of(doc_of(E.start_calls()).slots, None))
        self.assertEqual(got[0], {'tool': 'env.lights_clear', 'args': {}})
        self.assertEqual(len(got) - 1, len(rig))
        for g, r in zip(got[1:], rig):
            r = json.loads(json.dumps(r))
            if r['tool'] == 'env.light':
                self.assertIsNone(r['args']['reference_k'])          # the one declared normalisation: None = 6500 K
                r['args']['reference_k'] = E.NEUTRAL_K
            self.assertEqual(json.dumps(g, sort_keys=True), json.dumps(r, sort_keys=True))

    def test_record_call_keys(self):
        """The arguments calls_of names are the ones env_draw's records name (the light keys, colour_from only
        when set)."""
        D = env_draw()
        rig = D.rig_calls('studio', 0.0)
        self.assertEqual(sorted(rig[1]['args']), sorted(k for k in E.LIGHT_KEYS if k != 'colour_from'))
        s = E.spec_of(doc_of([('env.set_grey_world', {}),
                              ('env.add_light', {'kind': 'fill', 'power_w': 1.0, 'colour_from': 'hdri_mean'})]).slots,
                      None)
        self.assertEqual(sorted(E.calls_of(s)[2]['args']), sorted(E.LIGHT_KEYS))


class Manifest(unittest.TestCase):
    """E-7: the manifest and subset refuse every form fault (fail closed)."""

    def setUp(self):
        self.raw, self.sha, self.dir = fake_set()

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def reparse(self, mutate):
        d = json.loads(self.raw)
        mutate(d)
        raw = HM.canonical(d)
        return HM.parse(raw, HM.sha256_bytes(raw))

    def test_good_set_loads_and_checks(self):
        m = HM.load(os.path.join(self.dir, 'hdri_manifest.json'), self.sha)
        self.assertEqual(len(m.ids), 4)
        self.assertEqual(HM.check_subset(m, self.dir), os.path.join(self.dir, HM.SUBSET_NAME))
        self.assertIsNone(m.row('not_a_row'))
        self.assertIsNone(m.row(None))
        self.assertNotIn(['x'], m)

    def test_pin_faults(self):
        for pin in (None, '', 'a' * 64, self.sha.upper()):
            with self.assertRaises(HM.ManifestError):
                HM.parse(self.raw, pin)
        with self.assertRaises(HM.ManifestError):
            HM.load(os.path.join(self.dir, 'missing.json'), self.sha)
        pretty = json.dumps(json.loads(self.raw), indent=1).encode()
        with self.assertRaises(HM.ManifestError):
            HM.parse(pretty, HM.sha256_bytes(pretty))                 # not canonical

    def test_form_faults(self):
        faults = {
            'schema': lambda d: d.update(schema='p3_hdri_manifest v0'),
            'n': lambda d: d.update(n=d['n'] + 1),
            'empty': lambda d: d.update(n=0, rows=[]),
            'unsorted': lambda d: d['rows'].reverse(),
            'dup_id': lambda d: d['rows'].__setitem__(1, dict(d['rows'][0], md5='0' * 32)),
            'dup_md5': lambda d: d['rows'][1].update(md5=d['rows'][0]['md5']),
            'row_key': lambda d: d['rows'][0].update(extra=1),
            'id_form': lambda d: d['rows'][0].update(id='Fake 000'),
            'md5_form': lambda d: d['rows'][0].update(md5='X' * 32),
            'map_form': lambda d: d['rows'][0].update(map_sha256='0' * 63),
            'wb_nan': lambda d: d['rows'][0].update(whitebalance_k='5000'),
            'subset_pin': lambda d: d['subset'].update(sha256='0' * 63),
            'subset_file': lambda d: d['subset'].update(file='other.json'),
            'sources': lambda d: d['sources'].pop('frozen_sha256'),
        }
        for case, f in faults.items():
            with self.assertRaises(HM.ManifestError, msg=case):
                self.reparse(f)

    def test_subset_faults(self):
        m = HM.parse(self.raw, self.sha)
        sp = os.path.join(self.dir, HM.SUBSET_NAME)
        good = read_bytes(sp)
        mp = os.path.join(self.dir, HM.MAPS_DIR, HM.map_name(m.rows[m.ids[0]]['md5']))
        blob = read_bytes(mp)
        with open(mp, 'wb') as f:
            f.write(blob + b'x')
        with self.assertRaises(HM.ManifestError):
            HM.check_subset(m, self.dir)                               # a map's bytes changed
        HM.check_subset(m, self.dir, maps=False)
        os.remove(mp)
        with self.assertRaises(HM.ManifestError):
            HM.check_subset(m, self.dir)                               # a map is missing
        with open(mp, 'wb') as f:
            f.write(blob)
        with open(sp, 'wb') as f:
            f.write(good + b' ')
        with self.assertRaises(HM.ManifestError):
            HM.check_subset(m, self.dir)                               # the subset is not the pinned one
        # a subset whose bytes are pinned but whose entries differ from the rows: a manifest pinning it is refused
        d = json.loads(good)
        k0 = sorted(d['stats'])[0]
        d['stats'][k0]['mean_lum'] = 99.0
        sub2 = HM.canonical(d)
        with open(sp, 'wb') as f:
            f.write(sub2)
        mfst = json.loads(self.raw)
        mfst['subset']['sha256'] = HM.sha256_bytes(sub2)
        raw2 = HM.canonical(mfst)
        with self.assertRaises(HM.ManifestError):
            HM.check_subset(HM.parse(raw2, HM.sha256_bytes(raw2)), self.dir)
        d = json.loads(good)
        d['stats'].pop(k0)
        sub3 = HM.canonical(d)
        with open(sp, 'wb') as f:
            f.write(sub3)
        mfst['subset']['sha256'] = HM.sha256_bytes(sub3)
        raw3 = HM.canonical(mfst)
        with self.assertRaises(HM.ManifestError):
            HM.check_subset(HM.parse(raw3, HM.sha256_bytes(raw3)), self.dir)


class Reply(unittest.TestCase):
    """E-8 .. E-10: find('hdri'), set_hdri's reply, and the one unknown-id text."""

    @classmethod
    def setUpClass(cls):
        cls.raw, cls.sha, cls.dir = fake_set(6)
        cls.mfst = HM.parse(cls.raw, cls.sha)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def test_find_lists_manifest_rows_only(self):
        allr = E.find_hdri(self.mfst, '')
        self.assertEqual([r[0] for r in allr], list(self.mfst.ids))
        st = E.find_hdri(self.mfst, 'STUDIO')
        self.assertEqual({r[1] for r in st}, {'studio HDRI (env.set_hdri)'})
        self.assertEqual(len(st), 3)
        self.assertEqual(E.find_hdri(self.mfst, 'not_a_row'), [])
        self.assertEqual(len(E.find_hdri(self.mfst, None)), 6)

    def test_find_ignores_case_and_reads_underscore_as_space(self):
        """16 Nov ruling: case is ignored and '_' and ' ' are the same, in the query, the id and the class."""
        park = [r[0] for r in E.find_hdri(self.mfst, 'park_nature')]
        self.assertEqual(len(park), 3)
        for q in ('park nature', 'PARK_Nature', 'Park NATURE', 'k n', 'K_N'):
            self.assertEqual([r[0] for r in E.find_hdri(self.mfst, q)], park, q)
        one = [r[0] for r in E.find_hdri(self.mfst, 'fake_003')]
        self.assertEqual(one, ['fake_003'])
        for q in ('FAKE 003', 'Fake_003', 'fake 003'):
            self.assertEqual([r[0] for r in E.find_hdri(self.mfst, q)], one, q)
        # two '_' are two spaces, so no id or class holds the whole query; find_hdri then falls back to the rows that
        # hold every word of it ('fake' and '003'), which is that one row, and a word no row holds finds nothing
        self.assertEqual(E.find_norm('fake__003'), 'fake  003')
        self.assertEqual([r[0] for r in E.find_hdri(self.mfst, 'fake__003')], ['fake_003'])
        self.assertEqual(E.find_hdri(self.mfst, 'fake__009'), [])
        self.assertEqual(E.find_norm('A_b C'), 'a b c')

    def test_set_hdri_reply(self):
        r0 = E.set_hdri_result(self.mfst.rows[self.mfst.ids[0]], wb_rule.valid_kelvin)
        self.assertEqual(sorted(r0), ['class', 'files_hash', 'ok', 'valid_kelvin', 'whitebalance_k'])
        self.assertEqual(r0['valid_kelvin'], list(wb_rule.valid_kelvin(5000.0)))
        r1 = E.set_hdri_result(self.mfst.rows[self.mfst.ids[1]], wb_rule.valid_kelvin)
        self.assertIsNone(r1['whitebalance_k'])
        self.assertEqual(r1['valid_kelvin'], list(wb_rule.valid_kelvin(6500.0)))

    def test_unknown_id_text_is_the_proto_request_layers(self):
        """E-10: the proto request layer, given the manifest's ids as the backend's 'hdri' catalogue, refuses an id
        that is not a row with exactly unknown_hdri_text(id, nearest over the manifest's ids)."""
        mfst = self.mfst

        class Sim(TestSim):
            def catalogue(self, kind):
                return list(mfst.ids) if kind == 'hdri' else None

        srv = S.Server(Sim(), budget=0, publish=False)
        tok = srv.attach('client')
        for bad in ('not_a_row', 'fake_00x', 'z' * 64):
            srv.begin('t', client=tok)
            r = srv.handle('env.set_hdri', {'hdri_id': bad}, client=tok)
            srv.end(False)
            self.assertIn('error', r)
            want = E.unknown_hdri_text(bad, S.nearest(bad, mfst.ids))
            self.assertIn(want, r['error'])
            for w in ('H3', 'reserve', 'held', 'people', 'interim', 'fail closed', 'registration'):
                self.assertNotIn(w, want)


if __name__ == '__main__':
    unittest.main(verbosity=2)
