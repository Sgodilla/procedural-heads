"""P6: find('skin') and catalogue('skin') (prim/skin_find.py). chargen scene_server.
Plain Python, no Blender. A synthetic library in a temp folder; the real files on D: are checked by counts only.

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_skin_find_test.py

Seeds: 20261457 (the synthetic levels and measures; P6 block).
"""
import copy
import json
import os
import random
import shutil
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
TESTS = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(TESTS)
if SS not in sys.path:
    sys.path.insert(0, SS)
if os.path.dirname(SS) not in sys.path:
    sys.path.append(os.path.dirname(SS))

from prim import skin_find as SF  # noqa: E402
from testneeds import needs_dir  # noqa: E402

SEED = 20261457
MH_LIB_DEFAULT = '/data/chargen_data/metahuman/lib_2026-11-10/mh_lib'        # backend.MH_LIB's default
REAL = os.path.join(os.environ.get('CHARGEN_MH_LIB') or MH_LIB_DEFAULT, 'skins2k')
LABEL_WORDS = ('age', 'young', 'old', 'suits')


def synthetic():
    rng = random.Random(SEED)
    names = {'Face Wrinkles': ['Low', 'Medium', 'High'], 'Face Stubble': ['None', 'Low', 'Medium', 'High'],
             'Face Marks': ['Low', 'Medium', 'High']}
    att = {k: {'names': v, 'values': [rng.randrange(len(v)) for _ in range(SF.N_INDEX)]} for k, v in names.items()}
    epic = {'attributes': att, 'order': list(names)}
    ix = {}
    for i in range(SF.N_INDEX):
        ix[str(i)] = {'index': i, 'finished': True, 'u': 0.5, 'v': 0.5, 'tone_set': 's0', 'sources': ['x', 'y', 'z'],
                      'measures': {'wrinkle_abs': 40 + 10 * att['Face Wrinkles']['values'][i] + rng.random(),
                                   'beard_tex': 0.15 * att['Face Stubble']['values'][i] + rng.random() / 100,
                                   'beard_dark': rng.random(), 'cavity_abs': rng.random()},
                      'epic': {k: {'value': att[k]['values'][i], 'name': names[k][att[k]['values'][i]]}
                               for k in names},
                      'suits_age': {'label': ['old']}, 'age_group': {'label': 'old'}}
    return epic, {'version': 'skin_labels_v1', 'indices': ix, 'verified': 'text'}


class Base(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix='p6find-', dir=os.environ.get('CHARGEN_SESSION_BASE') or None)
        self.epic, self.lab = synthetic()
        self.write()

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def write(self, epic=None, lab=None):
        os.makedirs(os.path.join(self.d, 'labels'), exist_ok=True)
        with open(os.path.join(self.d, SF.EPIC_FILE), 'w') as f:
            json.dump(epic if epic is not None else self.epic, f)
        with open(os.path.join(self.d, SF.LABELS_FILE), 'w') as f:
            json.dump(lab if lab is not None else self.lab, f)
        self.pins = (SF._sha(os.path.join(self.d, SF.EPIC_FILE)), SF._sha(os.path.join(self.d, SF.LABELS_FILE)))

    def table(self):
        return SF.load_table(self.d, pins=self.pins)


class Table(Base):
    def test_fields_and_sources(self):
        t = self.table()
        self.assertEqual(len(t), SF.N_INDEX)
        self.assertEqual([r['index'] for r in t], list(range(SF.N_INDEX)))
        want = {'index', 'wrinkles', 'stubble', 'marks', 'wrinkles_level', 'stubble_level', 'marks_level',
                'wrinkle_abs', 'beard_tex'}
        for r in t:
            self.assertEqual(set(r), want)                       # no age field, no other measure
        att = self.epic['attributes']
        for r in t:
            for f, k, _ in SF.ATTRS:
                self.assertEqual(r[f], att[k]['names'][att[k]['values'][r['index']]])

    def test_pins(self):
        self.assertEqual(len(SF.EPIC_SHA256), 64)
        self.assertEqual(len(SF.LABELS_SHA256), 64)
        with self.assertRaises(SF.SkinFindError):
            SF.load_table(self.d)                                # the synthetic files are not the pinned ones
        with self.assertRaises(SF.SkinFindError):
            SF.load_table(self.d, pins=(self.pins[0], '0' * 64))

    def test_fails_closed(self):
        def bad(epic=None, lab=None):
            self.write(epic, lab)
            with self.assertRaises(SF.SkinFindError):
                self.table()
        e = copy.deepcopy(self.epic)
        e['attributes']['Face Stubble']['values'][5] = 9
        bad(epic=e)
        e = copy.deepcopy(self.epic)
        e['attributes']['Face Marks']['values'].pop()
        bad(epic=e)
        e = copy.deepcopy(self.epic)
        del e['attributes']['Face Wrinkles']
        bad(epic=e)
        e = copy.deepcopy(self.epic)
        e['attributes']['Face Stubble']['values'][3] = True
        bad(epic=e)
        for mut in (lambda x: x['indices']['7']['epic']['Face Wrinkles'].update(value=(
                        x['indices']['7']['epic']['Face Wrinkles']['value'] + 1) % 3),
                    lambda x: x['indices']['8'].update(finished=False),
                    lambda x: x['indices']['9']['measures'].update(beard_tex=float('nan')),
                    lambda x: x['indices']['9']['measures'].pop('wrinkle_abs'),
                    lambda x: x['indices'].pop('152'),
                    lambda x: x['indices']['4'].update(index=5)):
            lab = copy.deepcopy(self.lab)
            mut(lab)
            bad(lab=lab)
        self.write()
        os.remove(os.path.join(self.d, SF.LABELS_FILE))
        with self.assertRaises(SF.SkinFindError):
            self.table()


class Find(Base):
    def test_shape(self):
        t = self.table()
        for q in ('', 'stubble', 'no stubble', 'high wrinkles', 'freckles', '17', 'smooth', 'clean shaven', 'x y z'):
            out = SF.find(t, q)
            self.assertLessEqual(len(out), 8)
            self.assertGreater(len(out), 0)
            for name, text in out:
                self.assertRegex(name, r'^skin_\d{3}$')
                self.assertLessEqual(len(text), 200)
                low = set(w.strip('(),;:.') for w in text.lower().split())
                self.assertFalse(low & set(LABEL_WORDS), text)
        self.assertEqual([n for n, _ in SF.find(t, '')], [SF.NAME.format(i) for i in range(8)])
        self.assertEqual(SF.catalogue(t), [SF.NAME.format(i) for i in range(SF.N_INDEX)])

    def test_ranking(self):
        t = self.table()
        by = {r['index']: r for r in t}

        def idx(q):
            out = SF.find(t, q, n=SF.N_INDEX)
            # a listing of more than 8 starts with one head line (the group's levels), then a short row per index
            self.assertEqual(out[0][0], SF.HEAD_NAME, q)
            self.assertEqual(len(out), 1 + SF.N_INDEX, q)
            return [int(n[5:]) for n, _ in out[1:]]
        o = idx('stubble')
        self.assertEqual([by[i]['beard_tex'] for i in o], sorted((r['beard_tex'] for r in t), reverse=True))
        o = idx('no stubble')
        k = sum(1 for r in t if r['stubble'] == 'None')
        self.assertGreater(k, 0)
        self.assertTrue(all(by[i]['stubble'] == 'None' for i in o[:k]))
        self.assertEqual([by[i]['beard_tex'] for i in o[:k]], sorted(by[i]['beard_tex'] for i in o[:k]))
        self.assertEqual(idx('clean shaven')[:k], o[:k])
        o = idx('high wrinkles')
        k = sum(1 for r in t if r['wrinkles'] == 'High')
        self.assertTrue(all(by[i]['wrinkles'] == 'High' for i in o[:k]))
        self.assertEqual([by[i]['wrinkle_abs'] for i in o[:k]], sorted((by[i]['wrinkle_abs'] for i in o[:k]),
                                                                       reverse=True))
        o = idx('smooth')
        k = sum(1 for r in t if r['wrinkles'] == 'Low')
        self.assertTrue(all(by[i]['wrinkles'] == 'Low' for i in o[:k]))
        self.assertEqual([by[i]['wrinkle_abs'] for i in o[:k]], sorted(by[i]['wrinkle_abs'] for i in o[:k]))
        o = idx('some marks')
        k = sum(1 for r in t if r['marks'] == 'Medium')
        self.assertTrue(all(by[i]['marks'] == 'Medium' for i in o[:k]))
        self.assertEqual(idx('index 17 with stubble')[0], 17)
        self.assertEqual(idx('152')[0], 152)
        self.assertEqual(idx('153')[:8], list(range(8)))           # not an index: ignored

    def test_describe(self):
        r = self.table()[3]
        s = SF.describe(r)
        self.assertTrue(s.startswith('index 3: wrinkles '))
        for f in ('wrinkles', 'stubble', 'marks', 'wrinkle_abs', 'beard_tex'):
            self.assertIn(f, s)


@needs_dir('CHARGEN_MH_LIB', MH_LIB_DEFAULT, 'the MetaHuman library', (os.path.join('skins2k', SF.LABELS_FILE),))
class RealFiles(unittest.TestCase):
    def test_real_table_by_counts(self):
        t = SF.load_table(REAL)                       # the pinned files; counts and shapes only, no value printed
        self.assertEqual(len(t), SF.N_INDEX)
        for q in ('', 'stubble', 'no stubble', 'high wrinkles', 'smooth', 'freckles'):
            out = SF.find(t, q)
            self.assertEqual(len(out), 8)
            for _, text in out:
                self.assertLessEqual(len(text), 200)
                self.assertFalse(set(w.strip('(),;:.') for w in text.lower().split()) & set(LABEL_WORDS))


if __name__ == '__main__':
    unittest.main()
