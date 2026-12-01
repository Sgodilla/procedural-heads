"""BUILD_PLAN M1 exit 8 (the R2 HDRI rule on the real server's env paths; P3 PREREG §9.5, R-1 .. R-4).
LAPTOP ONLY (the trusted side: P2's serverlib.hdri_rule, the catalogue JSON, the pinned drawable manifest). chargen
scene_server, 15 Nov 2026.

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_hdri_rule_test.py

Hygiene: ids are held in memory; messages give counts. The people detector's file is never read here (its faults are
made by pointing the rule at a missing path or another pin). No image, thumbnail or HTML page is opened.
"""
import os
import shutil
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
TESTS = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(TESTS)
ROOT = os.path.dirname(SS)
PRIMS = os.path.join(ROOT, 'design', 'primitives')
for _p in (os.path.join(PRIMS, 'proto', 'tests'), os.path.join(PRIMS, 'proto'), PRIMS, os.path.join(ROOT, 'mh_env'),
           os.path.join(SS, 'box'), os.path.join(SS, 'tools'), SS, TESTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common import S, TestSim  # noqa: E402
from prim import env as E  # noqa: E402
from serverlib import hdri_rule as HR  # noqa: E402
import hdri_fetch as F  # noqa: E402
import build_hdri_manifest as B  # noqa: E402
from m1_h3_env_test import manifest, needs_hdri_data  # noqa: E402

OFFERED_N = 352            # api.json env.set_hdri: "352 offered under the R2 people rule"


def refusal_text(fn, kind, text_of=str):
    """The refusal text when fn() raises `kind`; None when it returns or raises anything else (a wrong outcome is
    counted by the caller, never raised: its message could carry an HDRI id)."""
    try:
        fn()
    except kind as e:
        return text_of(e)
    except Exception:  # noqa: BLE001
        return None
    return None


@needs_hdri_data
class Rule(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        HR.clear_caches()
        cls.mfst = manifest()

    def test_r1_find_is_the_manifest_is_drawable_ids(self):
        d = HR.drawable_ids()
        self.assertEqual(len(d), len(self.mfst.ids))
        self.assertTrue(set(d) == set(self.mfst.ids), 'the manifest ids are not drawable_ids()')
        self.assertTrue([r[0] for r in E.find_hdri(self.mfst, '')] == list(self.mfst.ids), 'find is not the manifest')

    def test_r2_every_other_catalogue_id_is_refused_with_the_one_text(self):
        cat = HR.catalogue()
        others = sorted(h for h in cat if h not in self.mfst)
        kinds = {'reserved': 0, 'people': 0, 'interim': 0, 'other': 0}
        for h in others:
            if HR.reserved(h)[0]:
                kinds['reserved'] += 1
                continue
            ok, why = HR.offered(h)
            w = why.lower()
            kinds['people' if 'people' in w else 'interim' if 'interim' in w or 'class' in w else 'other'] += 1
        print('non-drawable catalogue ids by reason (counts):', kinds, 'of', len(others))
        self.assertTrue(kinds['reserved'] > 0 and kinds['people'] > 0, kinds)
        mfst = self.mfst

        class Sim(TestSim):
            def catalogue(self, kind):
                return list(mfst.ids) if kind == 'hdri' else None

        srv = S.Server(Sim(), budget=0, publish=False)
        tok = srv.attach('client')
        n_spec = n_fetch = n_req = 0
        for h in others:
            n_spec += refusal_text(lambda: E.spec_of({('env.set_hdri', ()): {'hdri_id': h}}, mfst), E.EnvRefused,
                                   lambda e: e.agent_text) == E.unknown_hdri_text(h)
            n_fetch += refusal_text(lambda: F.plan(mfst, [h]), F.FetchRefused) == E.unknown_hdri_text(h)
            srv.begin('t', client=tok)
            r = srv.handle('env.set_hdri', {'hdri_id': h}, client=tok)
            srv.end(False)
            n_req += 'error' in r and E.unknown_hdri_text(h, S.nearest(h, mfst.ids)) in r['error']
        self.assertEqual((n_spec, n_fetch, n_req), (len(others),) * 3, 'refusals with the one text (counts)')

    def test_r3_the_builder_fails_closed_without_the_people_file_at_its_pin(self):
        out = tempfile.mkdtemp(prefix='m1rule-')
        os.rmdir(out)
        old = (HR.PEOPLE_DETECT, HR.PEOPLE_DETECT_SHA256)
        try:
            for path, pin in ((os.path.join(out + '.missing', 'people_detect.json'), old[1]), (old[0], '0' * 64)):
                HR.PEOPLE_DETECT, HR.PEOPLE_DETECT_SHA256 = path, pin
                HR.clear_caches()
                self.assertEqual(HR.drawable_ids(), {})
                with self.assertRaises(SystemExit):
                    B.build(out)
                self.assertFalse(os.path.lexists(out))
        finally:
            HR.PEOPLE_DETECT, HR.PEOPLE_DETECT_SHA256 = old
            HR.clear_caches()
            shutil.rmtree(out, ignore_errors=True)
            shutil.rmtree(out + '.partial', ignore_errors=True)
        h = self.mfst.ids[0]
        self.assertFalse(HR.drawable(h, md5='0' * 32)[0], 'drawable() accepts a row id with another md5')
        self.assertTrue(HR.drawable(h, md5=self.mfst.rows[h]['md5'])[0], 'drawable() refuses a row at its md5')

    def test_r4_offered_is_still_352(self):
        self.assertEqual(len(HR.offered_ids()), OFFERED_N)


if __name__ == '__main__':
    unittest.main(verbosity=2)
