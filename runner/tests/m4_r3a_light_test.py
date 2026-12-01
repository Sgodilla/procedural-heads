"""P26b: runner/r3a_light.py, the light words of a released R3a target (ruled 17 Nov, option (a);
placed in r3a_light.release_bundle by the coordinator's ruling 1: r3a_target.py is frozen).

  - every drawable class (hdri_rule.drawable_ids over the pinned P3 manifest) maps to words oracle_r2.light_query reads
    back from "(<words> light)" unchanged;
  - for every target of the dev draw (when D: holds it): the words are the record's class; uncapped find_hdri with the
    words returns a non-empty drawable set, holding the target's own HDRI for an HDRI target; no HDRI id appears in
    the words or the task text;
  - light_of's refusals on a stand-in manifest; release_bundle = release_target + 'light'.

No message, assertion text or output of this file names an HDRI id (assertTrue with fixed messages only).

    TMPDIR=/var/tmp/p26b_tmp ~/venvs/chargen-model/bin/python -I -B runner/tests/m4_r3a_light_test.py
"""
import copy
import json
import os
import re
import sys
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import runner.r3a_light as L  # noqa: E402

DEV_DRAW = os.environ.get('P26B_DEV_DRAW', '/data/chargen_data/agent_tmp/p26b/draw_r3a_dev')


def oracle():
    import importlib
    importlib.import_module('runner.episode').load_r2()
    return importlib.import_module('r2.oracle_r2')


def text_of(words):
    return f'Build the person in the reference photos ({words} light). Match the refs.'


class FakeManifest:
    def __init__(self, rows):
        self.rows = rows
        self.ids = tuple(sorted(rows))

    def row(self, i):
        r = self.rows.get(i) if isinstance(i, str) else None
        return dict(r) if r is not None else None


def rec_of(source, cls, hid=None):
    return {'person_id': 'dev00001', 'env': {'source': source, 'class': cls,
                                             'record': {'hdri_id': hid} if hid else {'source': source}}}


class TestLightOf(unittest.TestCase):
    MFST = FakeManifest({'aaa_room_01': {'class': 'home'}, 'bbb_field': {'class': 'park_nature'},
                        'studio': {'class': 'office'}})

    def test_words(self):
        self.assertEqual(L.light_of(rec_of('hdri', 'park_nature', 'bbb_field'), self.MFST), 'park nature')
        self.assertEqual(L.light_of(rec_of('hdri', 'Home', 'aaa_room_01'), self.MFST), 'home')
        self.assertEqual(L.light_of(rec_of('rig', 'night'), self.MFST), 'night')

    def test_refusals(self):
        for rec in (rec_of('hdri', 'home', 'zzz_missing'),            # no manifest row
                    rec_of('hdri', 'home', 'bbb_field'),              # the row's class is not the record's
                    rec_of('rig', 'studio'),                          # the words are an id
                    rec_of('grey', 'home'), rec_of('rig', 'two  spaces'), rec_of('rig', 'UPPER-case'),
                    {'env': None}, {'env': {'source': 'rig'}}):
            with self.subTest(rec=json.dumps(rec)[:80]), self.assertRaises(L.LightError):
                L.light_of(rec, self.MFST)
        mfst = FakeManifest({'park': {'class': 'beach_mountain'}, 'bbb': {'class': 'park_nature'}})
        with self.assertRaises(L.LightError):                         # an id inside the words
            L.light_of(rec_of('hdri', 'park_nature', 'bbb'), mfst)

    def test_release_bundle_is_release_target_plus_light(self):
        import runner.r3a_target as T
        base = {'person_id': 'dev00001', 'licence_tag': 't', 'meta': {'block': 'b'}, 'refs': [{'image_id': 'ref1'}]}
        calls = []

        def rt(*a):
            calls.append(a)
            return copy.deepcopy(base)
        rec = rec_of('hdri', 'park_nature', 'bbb_field')
        with mock.patch.object(T, 'release_target', rt):
            out = L.release_bundle(rec, ['refs'], 'gate', 'ledger', '/blk', mfst=self.MFST)
        self.assertEqual(calls, [(rec, ['refs'], 'gate', 'ledger', '/blk')])
        self.assertEqual(out, dict(base, light='park nature'))

        def refuses(*a):
            raise T.TargetError('refused')
        with mock.patch.object(T, 'release_target', refuses), self.assertRaises(T.TargetError):
            L.release_bundle(rec, [], 'g', 'l', '/b', mfst=self.MFST)

    def test_words_form_is_families_r3a_light_re(self):
        """R2g-a's families_r3a.LIGHT_RE once it is in this tree (read from its source line, never imported here);
        until then its pattern as relayed."""
        self.assertEqual(L.WORDS_RE.pattern, r'[a-z0-9]+(?: [a-z0-9]+){0,5}')
        fam = os.path.join(ROOT, 'design', 'primitives', 'r2', 'families_r3a.py')
        if os.path.isfile(fam):
            with open(fam) as f:
                pats = re.findall(r"^LIGHT_RE = re\.compile\(r'([^']*)'\)$", f.read(), re.M)
            self.assertEqual(pats, [L.WORDS_RE.pattern])


class TestRealManifest(unittest.TestCase):
    """The pinned P3 manifest and hdri_rule's drawable set (skipped when D: does not hold the manifest)."""

    @classmethod
    def setUpClass(cls):
        try:
            cls.mfst = L.manifest()
        except Exception as e:                             # noqa: BLE001 - the manifest folder is not here
            try:
                pe = L.env_mod()
                where = os.path.join(pe.HDRI_MANIFEST_DIR, pe.HDRI_MANIFEST_NAME)
            except Exception:                              # noqa: BLE001 - only the reason's path
                where = 'scene_server/prim/env.py HDRI_MANIFEST_DIR'
            raise unittest.SkipTest(f'needs the pinned HDRI manifest: {where} cannot be read ({type(e).__name__}; '
                                    'build it with scene_server/tools/build_hdri_manifest.py)')
        import runner.r3a_target as T
        cls.T = T
        cls.HR = T.dep('hdri_rule')
        cls.drawable = cls.HR.drawable_ids()
        if not cls.drawable:
            raise unittest.SkipTest('hdri_rule lists no drawable HDRI: the registration of the held-out view band '
                                    '(design/primitives/serverlib/data/h3_reserve_registration.json) cannot be checked')
        cls.O = oracle()
        cls.PE = L.env_mod()

    def test_every_drawable_class_reads_back(self):
        classes = sorted(set(self.drawable.values()))
        self.assertTrue(classes)
        for c in classes:
            words = self.PE.find_norm(c)
            self.assertTrue(L.WORDS_RE.fullmatch(words), 'a drawable class is not lower-case words')
            self.assertEqual(self.O.light_query(text_of(words)), words)
            got = {i for i, _d in self.PE.find_hdri(self.mfst, words)} & set(self.drawable)
            self.assertTrue(got, 'a drawable class finds no drawable HDRI')
            self.assertFalse(any(self.PE.find_norm(i) == words or self.PE.find_norm(i) in words for i in self.mfst.ids),
                             'a class word set names an HDRI id')

    def test_every_dev_target(self):
        if not os.path.isfile(os.path.join(DEV_DRAW, 'manifest.json')):
            self.skipTest(f'needs a dev draw: {DEV_DRAW}/manifest.json is missing (set $P26B_DEV_DRAW to the folder)')
        with open(os.path.join(DEV_DRAW, 'manifest.json')) as f:
            dman = json.load(f)
        n = {'hdri': 0, 'rig': 0}
        for row in dman['people']:
            with open(os.path.join(DEV_DRAW, row['dir'], 'target.json')) as f:
                rec = json.load(f)
            words = L.light_of(rec, self.mfst)
            src = rec['env']['source']
            n[src] += 1
            self.assertEqual(words, self.PE.find_norm(rec['env']['class']))
            self.assertEqual(self.O.light_query(text_of(words)), words)
            found = {i for i, _d in self.PE.find_hdri(self.mfst, words)} & set(self.drawable)
            self.assertTrue(found, 'the words find no drawable HDRI')
            text = self.O.norm(text_of(words))
            self.assertFalse(any(self.O.norm(i) in text for i in self.mfst.ids), 'the task text names an HDRI id')
            if src == 'hdri':
                self.assertTrue(rec['env']['record']['hdri_id'] in found,
                                'the target\'s own HDRI is not in the uncapped drawable set of its words')
        self.assertEqual(sum(n.values()), len(dman['people']))
        self.assertTrue(n['hdri'] and n['rig'], 'the dev draw holds HDRI and rig targets')


if __name__ == '__main__':
    unittest.main()
