"""fit.4: measure.hair, the hair's texture read (measure/hair_read_body.py), and the look-up by its word
(fit.5, the same day: the length of tight hair, and the read words tight-crop / tight-longer)
(prim/hair.py matches, the proto server's FIND_ROWS_HAIR). Numpy only; the end-to-end read on real photos is
tools/fitter/hair_read_check.py (the measure service's own start, MediaPipe).

    cd procedural-heads && ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m3_hair_read_test.py
  Lookup    a lone texture word lists every style of that class, in the catalogue's order; any other query is read as
            before ("loose curls" still finds the loose curls); the server's hair cap holds the largest class
  Read      the word is the class of the largest summed group probability; the constants file is pinned (missing or
            another file: 'a missing input'); a photo without a face or turned past the file's limit is refused
"""
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(HERE)
ROOT = os.path.dirname(SS)
sys.path.insert(0, SS)
sys.path.insert(0, ROOT)

from measure import hair_read_body as HB, registry, rules  # noqa: E402
from prim import hair as HR  # noqa: E402
from testneeds import needs_file  # noqa: E402


@needs_file(os.path.relpath(HR.STYLES_JSON, ROOT), 'the stored hair-style table',
            'write your own in that format, see mh_hair2/mh_run.py')
class Lookup(unittest.TestCase):
    def setUp(self):
        self.names = HR.styles('all')
        with open(HR.STYLES_JSON) as f:
            self.rows = json.load(f)['styles']

    def group(self, n):
        return self.rows[n]['group']

    def test_a_texture_word_lists_its_class(self):
        for word, groups in (('tight', ('curly', 'coily')), ('loose', ('straight', 'wavy'))):
            got = [n for n, _t in HR.matches(self.names, word)]
            want = [n for n in self.names if self.group(n) in groups]
            self.assertEqual(got, want, word)
            self.assertTrue(got)
            self.assertEqual([n for n, _t in HR.matches(self.names, ' ' + word.upper() + ' ')], want)
            self.assertEqual(HR.matches(self.names, word), [[n, HR.describe(n)] for n in want])

    def test_other_queries_are_read_as_before(self):
        loose_curls = [n for n, _t in HR.matches(self.names, 'loose curls')]
        self.assertTrue(loose_curls)
        self.assertTrue(all(self.group(n) == 'curly' for n in loose_curls))
        self.assertEqual(HR.matches(self.names, 'coily short'), [r for r in HR.find(self.names, 'coily short')])
        self.assertEqual(HR.matches(self.names, 'tight short'), [])               # no style holds both words

    def test_a_read_word_lists_the_tight_styles_of_its_length(self):
        """fit.5: "tight-crop" lists the close crops (CROP), "tight-longer" the other tight styles; '-' or a space."""
        tight = [n for n, _t in HR.matches(self.names, 'tight')]
        crop = [n for n, _t in HR.matches(self.names, 'tight-crop')]
        longer = [n for n, _t in HR.matches(self.names, 'tight-longer')]
        self.assertEqual(crop, [n for n in tight if n in HR.CROP])
        self.assertEqual(set(crop), set(HR.CROP))
        self.assertEqual(longer, [n for n in tight if n not in HR.CROP])
        self.assertEqual(HR.matches(self.names, 'tight crop'), HR.matches(self.names, 'tight-crop'))
        self.assertEqual(HR.matches(self.names, 'TIGHT-LONGER '), HR.matches(self.names, 'tight-longer'))
        for n in self.names:
            self.assertIn(HR.read_class(n), HR.READ_WORDS)
            got = [m for m, _t in HR.matches(self.names, HR.read_class(n))]
            self.assertIn(n, got)
        self.assertEqual(set(HR.READ_WORDS) - {'loose'}, {w for _k, (w, _l) in HB.LEN_WORDS.items()})

    def test_the_short_tight_styles_state_their_size(self):
        """fit.5: the short tight styles say how far the hair stands (measured on renders; PLAIN's note), the close
        crops the least: the listing a tight-crop read gives shows the model the length it is choosing."""
        import re
        cm = {n: float(re.search(r'about (\d+(?:\.\d)?) cm', HR.PLAIN[n]).group(1))
              for n in ('fade_4c', 'twa_4c', 'short_curly', 'short_4a', 'curly_3c_short')}
        self.assertEqual(sorted(cm, key=cm.get), ['fade_4c', 'twa_4c', 'short_curly', 'short_4a', 'curly_3c_short'])
        self.assertTrue(max(cm[n] for n in HR.CROP) < min(v for n, v in cm.items() if n not in HR.CROP))

    def test_the_server_lists_a_whole_class(self):
        sys.path.insert(0, os.path.join(ROOT, 'design', 'primitives', 'proto'))
        import server as S
        biggest = max(len(HR.matches(self.names, w)) for w in HR.TEXTURE_WORDS)
        self.assertGreaterEqual(S.FIND_ROWS_HAIR, biggest)
        self.assertEqual(set(HR.TEXTURE.values()), set(HR.TEXTURE_WORDS))
        self.assertEqual(set(HB.GROUP_READ.values()) - {'none'}, set(HR.TEXTURE_WORDS))


class FakeImage:
    id = 'ref1'


class FakeCtx:
    def __init__(self, det):
        self._det, self.logged = det, {}

    def det(self, img):
        return self._det

    def refuse(self, text):
        raise rules.AgentRefusal(text)

    def log(self, k, v):
        self.logged[k] = v


def rot_y(deg):
    a = math.radians(deg)
    m = np.eye(4)
    m[0, 0], m[0, 2], m[2, 0], m[2, 2] = math.cos(a), math.sin(a), -math.sin(a), math.cos(a)
    return m


class Read(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='m3hair-')
        self.env = os.environ.get('CHARGEN_FITTER_DIR')
        os.environ['CHARGEN_FITTER_DIR'] = self.tmp
        HB._CACHE.clear()

    def tearDown(self):
        HB._CACHE.clear()
        if self.env is None:
            os.environ.pop('CHARGEN_FITTER_DIR', None)
        else:
            os.environ['CHARGEN_FITTER_DIR'] = self.env
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_the_word_is_the_largest_summed_class(self):
        p = {'none': 0.1, 'straight': 0.2, 'wavy': 0.2, 'curly': 0.3, 'coily': 0.2}
        self.assertEqual(HB.read(p)[0], 'tight')                 # 0.5 against 0.4, though no group passes 0.3
        p = {'none': 0.35, 'straight': 0.3, 'wavy': 0.05, 'curly': 0.2, 'coily': 0.1}
        self.assertEqual(HB.read(p)[0], 'none')
        p = {'none': 0.0, 'straight': 0.26, 'wavy': 0.26, 'curly': 0.27, 'coily': 0.21}
        self.assertEqual(HB.read(p)[0], 'loose')

    def test_probabilities_take_a_missing_signal_as_the_mean(self):
        c = {'keys': ['a', 'b'], 'classes': list(HB.GROUP_READ), 'mu': np.zeros(2), 'sd': np.ones(2),
             'W': np.zeros((3, 5))}
        c['W'][0, 3] = 2.0                                       # a large 'a' favours curly
        p = HB.probabilities(c, {'a': 3.0, 'b': None})
        self.assertAlmostEqual(sum(p.values()), 1.0)
        self.assertEqual(max(p, key=p.get), 'curly')
        p0 = HB.probabilities(c, {'a': None, 'b': None})
        self.assertTrue(all(abs(v - 0.2) < 1e-12 for v in p0.values()))

    def test_the_constants_file_is_pinned(self):
        with self.assertRaises(rules.Defect):                    # missing
            HB.assets()
        with open(os.path.join(self.tmp, HB.PIN[0]), 'w') as f:
            json.dump({'keys': []}, f)
        with self.assertRaises(rules.Defect):                    # another file
            HB.assets()
        self.assertGreaterEqual(len(HB.PIN[1]), 16)

    def test_the_length_read(self):
        """fit.5: close when p(close) >= 0.5; the length constants file is pinned like the texture one."""
        c = {'keys': ['crown_h'], 'classes': list(HB.LEN_WORDS), 'mu': np.zeros(1), 'sd': np.ones(1),
             'W': np.zeros((2, 2))}
        c['W'][0, 1] = 1.0                                       # a tall crown favours longer
        self.assertEqual(HB.length(c, {'crown_h': -2.0})[0], 'close')
        self.assertEqual(HB.length(c, {'crown_h': 2.0})[0], 'longer')
        self.assertAlmostEqual(HB.length(c, {'crown_h': None})[1], 0.5)
        with self.assertRaises(rules.Defect):                    # missing
            HB.assets_len()
        self.assertGreaterEqual(len(HB.PIN_LEN[1]), 16)
        self.assertEqual(HB.LEN_WORDS['close'], ('tight-crop', 'close crop'))

    def test_no_face_and_a_turned_photo_are_refused(self):
        const = {'yaw_max_deg': 45.0, 'keys': [], 'classes': list(HB.GROUP_READ)}
        HB._CACHE['c'] = const                                   # the loaded constants (the pin is checked above)
        HB._CACHE['len'] = {'keys': [], 'classes': list(HB.LEN_WORDS)}
        with self.assertRaises(rules.AgentRefusal) as cm:
            HB.hair(FakeCtx(None), FakeImage())
        self.assertIn('no face was found in ref1', str(cm.exception))
        with self.assertRaises(rules.AgentRefusal) as cm:
            HB.hair(FakeCtx({'mat': rot_y(60.0), 'pts': np.zeros((478, 2))}), FakeImage())
        self.assertIn('turned too far (yaw about 60 deg; at most 45)', str(cm.exception))

    def test_the_registry_serves_it(self):
        sp = registry.spec('measure.hair')
        self.assertEqual((sp['status'], sp['layout'], sp['keys'], sp['types']),
                         ('built', 'flat', ('texture', 'length'), {'texture': 'str', 'length': 'str'}))
        self.assertIn('measure.hair_read_body', registry.MEASURE_MODULES)
        self.assertIs(registry.BODIES['measure.hair'], HB.hair)

    @needs_file(tuple(os.path.join(HB.DIR_DEFAULT, n) for n in (HB.PIN[0], HB.PIN_LEN[0])),
                'the fitted hair read constants (built from MetaHuman renders)', 'see docs/FITTER.md')
    def test_the_laptop_file_matches_the_pin(self):
        p = os.path.join(HB.DIR_DEFAULT, HB.PIN[0])
        with open(p, 'rb') as f:
            b = f.read()
        self.assertTrue(hashlib.sha256(b).hexdigest().startswith(HB.PIN[1]))
        os.environ['CHARGEN_FITTER_DIR'] = HB.DIR_DEFAULT
        c = HB.assets()
        self.assertEqual(c['W'].shape, (len(c['keys']) + 1, 5))
        self.assertEqual(float(c['yaw_max_deg']), 45.0)
        p = os.path.join(HB.DIR_DEFAULT, HB.PIN_LEN[0])
        with open(p, 'rb') as f:
            self.assertTrue(hashlib.sha256(f.read()).hexdigest().startswith(HB.PIN_LEN[1]))
        cl = HB.assets_len()
        self.assertEqual(cl['W'].shape, (len(cl['keys']) + 1, 2))
        self.assertIn('pitch', cl['keys'])


if __name__ == '__main__':
    unittest.main(verbosity=1)
