"""BUILD_PLAN M1 exit 9, the HDRI half (R2 ruling 16:05 Q21; P3 Q1 (15 Nov 2026, 19:43); P3 PREREG §9.6, H-1 .. H-8):
the H3 reserve on every env path of the real server. LAPTOP ONLY (the trusted side): it reads P2's
serverlib.hdri_rule (reserved(), drawable_ids(): the registration at its pin), the full frozen set and the pinned
drawable manifest. chargen scene_server, 15 Nov 2026.

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_h3_env_test.py

RESERVE HYGIENE: reserved ids are held in memory only. No assertion message, print or file names an HDRI id, an md5
of a reserved file or a group name: failures report counts. The test opens no image, thumbnail or HTML page.
Seeds (P3 block): H-6's near-name probes 20261650.
"""
import hashlib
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
ROOT = os.path.dirname(SS)
PRIMS = os.path.join(ROOT, 'design', 'primitives')
for _p in (os.path.join(PRIMS, 'proto', 'tests'), os.path.join(PRIMS, 'proto'), PRIMS, os.path.join(ROOT, 'mh_env'),
           os.path.join(SS, 'box'), os.path.join(SS, 'tools'), SS):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if ROOT not in sys.path:
    sys.path.append(ROOT)

from common import S, SD, TestSim  # noqa: E402
from prim import env as E  # noqa: E402
from prim import hdri_manifest as HM  # noqa: E402
from serverlib import hdri_rule as HR  # noqa: E402
import env_stats as ES  # noqa: E402
import hdri_fetch as F  # noqa: E402
import build_hdri_manifest as B  # noqa: E402
from testneeds import needs_dir, needs_file  # noqa: E402

SEED = 20261650
# The HDRI data the trusted side reads (data files, not in this repository: they name the places): the pinned drawable
# manifest, mh_env's catalogue, the people-detector file, the frozen stats, and the held-out reserve's registration and
# list (serverlib/data). m1_hdri_rule_test uses the same list.
HDRI_DATA = (os.path.join(E.HDRI_MANIFEST_DIR, E.HDRI_MANIFEST_NAME), HR.CATALOGUE, HR.PEOPLE_DETECT, ES.frozen_path(),
             os.path.relpath(HR.H3_REGISTRATION, ROOT), os.path.relpath(HR.H3_LIST, ROOT))
needs_hdri_data = needs_file(HDRI_DATA, 'the HDRI place data (the drawable manifest, the catalogue, the people-detector '
                                        'file, the frozen stats and the held-out reserve files; they name the places)')
WORDS = ('H3', 'reserve', 'held', 'people', 'interim', 'fail closed', 'registration', 'group')


def read_bytes(p):
    with open(p, 'rb') as f:
        return f.read()


def manifest():
    return HM.load(os.path.join(E.HDRI_MANIFEST_DIR, E.HDRI_MANIFEST_NAME), E.HDRI_MANIFEST_SHA256)


def reserved_ids():
    """Every id of the catalogue that reserved() holds (in memory only)."""
    cat = HR.catalogue() or {}
    out = {h for h in cat if HR.reserved(h)[0]}
    if not out:
        raise AssertionError('reserved() holds no catalogue id: the registration cannot be checked')
    return out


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
class Reserve(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        HR.clear_caches()
        cls.mfst = manifest()
        cls.res = reserved_ids()
        fz = ES.load_frozen()
        cls.fz = fz
        cls.res_md5 = {e['md5'] for e in fz['stats'].values() if e.get('hdri_id') in cls.res}
        cls.res_map = {e['map_sha256'] for e in fz['stats'].values() if e.get('hdri_id') in cls.res}

    def test_h1_every_reserved_id_is_refused_on_every_path(self):
        mfst, res = self.mfst, self.res
        n_in = sum(1 for h in res if h in mfst)
        self.assertEqual(n_in, 0, f'{n_in} reserved ids are manifest rows')
        n_find = sum(1 for h in res for r in E.find_hdri(mfst, h) if r[0] in res)
        self.assertEqual(n_find, 0, f'find lists {n_find} reserved ids')
        n_spec = n_fetch = 0
        for h in res:
            n_spec += refusal_text(lambda: E.spec_of({('env.set_hdri', ()): {'hdri_id': h}}, mfst), E.EnvRefused,
                                   lambda e: e.agent_text) == E.unknown_hdri_text(h)
            n_fetch += refusal_text(lambda: F.plan(mfst, [h]), F.FetchRefused) == E.unknown_hdri_text(h)
        self.assertEqual((n_spec, n_fetch), (len(res), len(res)), 'spec_of / fetch refusals (counts)')

        class Sim(TestSim):
            def catalogue(self, kind):
                return list(mfst.ids) if kind == 'hdri' else None

        srv = S.Server(Sim(), budget=0, publish=False)
        tok = srv.attach('client')
        n_req = 0
        for h in sorted(res):
            srv.begin('t', client=tok)
            r = srv.handle('env.set_hdri', {'hdri_id': h}, client=tok)
            srv.end(False)
            n_req += 'error' in r and E.unknown_hdri_text(h, S.nearest(h, mfst.ids)) in r['error']
        self.assertEqual(n_req, len(res), 'request-layer refusals with the one text (counts)')

    def test_h2_no_reserved_id_md5_or_map_in_the_shipped_files(self):
        mfst, d = self.mfst, E.HDRI_MANIFEST_DIR
        self.assertEqual(sum(1 for r in mfst.rows.values() if r['md5'] in self.res_md5), 0, 'reserved md5 rows')
        self.assertEqual(sum(1 for r in mfst.rows.values() if r['map_sha256'] in self.res_map), 0, 'reserved maps')
        with open(os.path.join(d, HM.SUBSET_NAME), 'rb') as f:
            sub = json.loads(f.read())
        self.assertEqual(sum(1 for e in sub['stats'].values() if e.get('hdri_id') in self.res), 0, 'subset ids')
        maps = os.listdir(os.path.join(d, HM.MAPS_DIR))
        self.assertEqual(sum(1 for m in maps if m.split('_', 1)[0] in self.res_md5), 0, 'reserved map files')
        self.assertEqual(len(maps), len(mfst.ids))
        self.assertEqual(sorted(os.listdir(d)), sorted([E.HDRI_MANIFEST_NAME, HM.SUBSET_NAME, HM.MAPS_DIR,
                                                        HM.SUMS_NAME]))
        blob = b''.join(read_bytes(os.path.join(d, n)) for n in (E.HDRI_MANIFEST_NAME, HM.SUBSET_NAME,
                                                                          HM.SUMS_NAME))
        n_hex = sum(1 for x in self.res_md5 | self.res_map if x.encode() in blob)
        self.assertEqual(n_hex, 0, f'{n_hex} reserved md5s or map shas appear in the shipped files')
        # ids by token: the shipped files' JSON strings (not substrings: one id can be part of another)
        toks = set()

        def walk(o):
            if isinstance(o, dict):
                for k, v in o.items():
                    toks.add(k)
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)
            elif isinstance(o, str):
                toks.add(o)
                toks.add(o.rsplit('_4k', 1)[0])
        walk(json.loads(read_bytes(os.path.join(d, E.HDRI_MANIFEST_NAME))))
        walk(sub)
        self.assertEqual(len(toks & self.res), 0, 'reserved ids as strings of the manifest or the subset')

    def test_h3_the_agent_text_has_no_reason(self):
        # the words around the ids carry no reason (an id itself may hold any word: one drawable id holds 'reserve'
        # as a place name, so the words are looked for in the text with its ids taken out)
        tmpl = E.unknown_hdri_text('<id>')
        self.assertEqual(sum(1 for w in WORDS if w in tmpl), 0, 'a reserve word in the agent text')
        for h in self.res:
            near = S.nearest(h, self.mfst.ids)
            t = E.unknown_hdri_text(h, near)
            names = near[len(' (nearest: '):-1].split(', ') if near else []
            self.assertTrue(all(x in self.mfst for x in names), 'nearest names an id that is not a manifest row')
            self.assertTrue(t == tmpl.replace("'<id>'", repr(h[:E.MAX_STR]), 1) + near, 'the text is not the template')
            placeholder = t.replace(repr(h[:E.MAX_STR]), "'<id>'", 1)
            fab = 'q' * len(h)
            self.assertTrue(placeholder.split(' (nearest:')[0] == E.unknown_hdri_text(fab).replace(repr(fab), "'<id>'",
                                                                                                   1),
                            'the text of a reserved id differs from the text of a made-up id of its length')

    def test_h4_the_builder_refuses_without_the_registration_at_its_pin(self):
        out = tempfile.mkdtemp(prefix='m1h3-')
        os.rmdir(out)
        old = HR.H3_REGISTRATION_SHA256
        try:
            HR.H3_REGISTRATION_SHA256 = '0' * 64
            HR.clear_caches()
            self.assertEqual(HR.drawable_ids(), {})
            with self.assertRaises(SystemExit):
                B.build(out)
            self.assertFalse(os.path.lexists(out))
        finally:
            HR.H3_REGISTRATION_SHA256 = old
            HR.clear_caches()
            shutil.rmtree(out, ignore_errors=True)
            shutil.rmtree(out + '.partial', ignore_errors=True)

    def test_h5_the_manifest_is_drawable_ids_and_the_subset_is_byte_equal(self):
        got = B.check(E.HDRI_MANIFEST_DIR, E.HDRI_MANIFEST_SHA256, self.fz, HR.drawable_ids())
        self.assertEqual(got['rows'], len(HR.drawable_ids()))
        self.assertEqual(got['strict_reads'], got['rows'])

    @needs_dir('MH_ENV_HDRI_MAPS', ES.CACHE_DIR, 'the HDRI map cache (built from the HDRI files)')
    def test_h8_a_fresh_build_is_the_pinned_manifest(self):
        """The builder, run now into a new folder, gives the pinned manifest's rows and subset byte for byte (only
        its builder block may differ: the builder's own sha), and its rows are drawable_ids() exactly."""
        out = os.path.join(tempfile.mkdtemp(prefix='m1h3b-'), 'm')
        try:
            try:
                sha, got = B.build(out)
            except (SystemExit, Exception) as e:  # noqa: BLE001  (the builder refused its own build: a failure)
                self.fail(f'the builder refused a fresh build ({type(e).__name__})')
            fresh = HM.load(os.path.join(out, B.MANIFEST_NAME), sha)
            self.assertTrue(list(fresh.ids) == sorted(HR.drawable_ids()), 'a fresh build is not drawable_ids()')
            self.assertTrue([fresh.rows[i] for i in fresh.ids] == [self.mfst.rows[i] for i in self.mfst.ids],
                            'a fresh build has other rows than the pinned manifest')
            self.assertEqual(fresh.subset['sha256'], self.mfst.subset['sha256'])
            self.assertEqual(read_bytes(os.path.join(out, HM.SUBSET_NAME)),
                             read_bytes(os.path.join(E.HDRI_MANIFEST_DIR, HM.SUBSET_NAME)))
            self.assertEqual(got['rows'], len(self.mfst.ids))
        finally:
            shutil.rmtree(os.path.dirname(out), ignore_errors=True)

    def test_h6_nearest_never_offers_a_reserved_id(self):
        rng = random.Random(SEED)
        res = sorted(self.res)
        n_bad = 0
        for _ in range(300):
            h = rng.choice(res)
            i = rng.randrange(len(h))
            probe = h[:i] + rng.choice('abcdefghijklmnopqrstuvwxyz_0123456789') + h[i + 1:]
            got = S.nearest(probe, self.mfst.ids)
            names = got[len(' (nearest: '):-1].split(', ') if got else []
            n_bad += sum(1 for x in names if x in self.res)
        self.assertEqual(n_bad, 0, f'{n_bad} probes were offered a reserved id')

    def test_h7_the_reserve_wins_over_user_cleared(self):
        cat = HR.catalogue()
        h = sorted(x for x in self.res if x in cat)[0]
        entry = {'answered': 'test', 'hdri_id': h, 'list': 'A', 'md5': (cat[h].get('md5') or '0' * 32),
                 'source': 'm1_h3_env_test H-7'}
        old = (list(HR.USER_CLEARED), HR.USER_CLEARED_SHA256)
        try:
            HR.USER_CLEARED[:] = [entry]
            HR.USER_CLEARED_SHA256 = hashlib.sha256(json.dumps([entry], sort_keys=True,
                                                               separators=(',', ':')).encode()).hexdigest()
            HR.clear_caches()
            self.assertFalse(HR.drawable(h)[0], 'drawable() accepts a reserved id that USER_CLEARED names')
            self.assertFalse(h in HR.drawable_ids(), 'drawable_ids() holds a reserved id that USER_CLEARED names')
        finally:
            HR.USER_CLEARED[:] = old[0]
            HR.USER_CLEARED_SHA256 = old[1]
            HR.clear_caches()


if __name__ == '__main__':
    unittest.main(verbosity=2)
