"""v3.3 (REVIEW1 must-fix 5): a backend's own catalogue replaces catalogue.BASE's stand-ins for that kind; it does not
join them. Kinds the backend does not catalogue keep the prototype's union, unchanged. An empty answer is an empty
catalogue, never the stand-ins (v3.3 fix round, VERIFY1 C1). backend_problems() is the self-test a real backend runs:
empty catalogues, find() ids, skill names and api.json defaults outside its catalogue, and catalogue ids that resolve
to no file."""
import os
import shutil
import tempfile
import unittest

from common import LANG, Local, TestSim, new_server

import catalogue

REAL_HDRIS = ['hdri_real_a', 'hdri_real_b', 'hdri_real_c']


class CatalogueSim(TestSim):
    """TestSim plus the real backend's catalogue shape for 'hdri' only: catalogue(), find(), resolve(), file_kinds."""

    file_kinds = ('hdri',)

    def __init__(self, root=None, ids=tuple(REAL_HDRIS), extra_find=(), answer=None):
        super().__init__()
        self.root, self.ids, self.extra_find = root, list(ids), list(extra_find)
        self.answer = answer            # override what catalogue('hdri') returns (None, [], a generator, ...)

    def catalogue(self, kind):
        if kind != 'hdri':
            return None
        return self.answer() if callable(self.answer) else list(self.ids)

    def find(self, kind, query):
        if kind == 'hdri':
            return [[i, f'hdri {i}'] for i in self.ids + self.extra_find]
        return TestSim.find(kind, query)

    def resolve(self, kind, name):
        if kind == 'hdri' and self.root:
            return os.path.join(self.root, name + '.exr')
        return None


class TopSim(TestSim):
    """A backend that catalogues top colours without the api.json default (heather_grey)."""

    def catalogue(self, kind):
        return ['navy', 'black'] if kind == 'top_colour' else None


def old_build(lang, sim=None, cap=64):
    """catalogue.build as it was before v3.3, for the no-change check. cap=None drops the 64-id find() cap,
    which v3.4 removed (VERIFY2; the coordinator's ruling)."""
    skills = catalogue._skill_names()
    cat = {}
    for (call, arg), kind in catalogue.ARG_KIND.items():
        names = set(cat.get(kind, ())) | set(catalogue.BASE.get(kind, ())) | skills.get(kind, set())
        d = lang.prims.get(call, {}).get(arg, {}).get('default')
        if isinstance(d, str) and d != 'auto':
            names.add(d)
        cat[kind] = names
    for kind in list(cat):
        own = getattr(sim, 'catalogue', None)
        extra = own(kind) if callable(own) else None
        if extra:
            cat[kind] |= {x for x in extra if isinstance(x, str)}
        find = getattr(sim, 'find', None)
        if callable(find):
            try:
                cat[kind] |= {x[0] for x in (find(kind, '') or [])[:cap] if x and isinstance(x[0], str)}
            except Exception:
                pass
    return {k: frozenset(v) for k, v in cat.items()}


class FindOnlyHdriSim(TestSim):
    """A backend with no catalogue() whose find() offers 530 HDRIs (the offered set of hdri_rule.py), like a real
    backend that serves hdri through find() only."""

    IDS = [f'hdri_offered_{i:03d}' for i in range(530)]

    def find(self, kind, query):
        if kind == 'hdri':
            return [[i, f'hdri {i}'] for i in self.IDS]
        return TestSim.find(kind, query)


class CatalogueReplace(unittest.TestCase):
    def test_catalogued_kind_drops_base(self):
        cat = catalogue.build(LANG, CatalogueSim())
        self.assertEqual(cat['hdri'], frozenset(REAL_HDRIS))
        for stand_in in ('hdri_001', 'hdri_744'):
            self.assertNotIn(stand_in, cat['hdri'])

    def test_uncatalogued_kinds_unchanged(self):
        plain = catalogue.build(LANG, TestSim())
        real = catalogue.build(LANG, CatalogueSim())
        self.assertEqual(set(real), set(plain))
        for kind in plain:
            if kind != 'hdri':
                self.assertEqual(real[kind], plain[kind], kind)
        self.assertTrue(set(catalogue.BASE['hdri']) <= plain['hdri'])

    def test_no_backend_catalogue_is_the_old_union(self):
        """With no backend catalogue, build() is the old union, minus the 64-id find() cap (v3.4)."""
        class FindOnly:
            @staticmethod
            def find(kind, query):
                return [[f'{kind}_x{i}', 'x'] for i in range(70)]
        for sim in (None, TestSim(), FindOnly()):
            self.assertEqual(catalogue.build(LANG, sim), old_build(LANG, sim, cap=None), type(sim).__name__)
        for sim in (None, TestSim()):          # no world offers more than 64 ids: the cap never bound them
            self.assertEqual(catalogue.build(LANG, sim), old_build(LANG, sim), type(sim).__name__)
        cat = catalogue.build(LANG, FindOnly())
        self.assertIn('hdri_x69', cat['hdri'], 'the 70th find() id is kept')
        self.assertNotIn('hdri_x69', old_build(LANG, FindOnly())['hdri'], 'the old cap dropped it')

    def test_find_only_kind_keeps_all_530_hdri_ids(self):
        """v3.4 (VERIFY2; the coordinator's ruling): a find-only kind keeps every find() id. With 530 offered HDRIs
        and no catalogue(), all 530 are in the catalogue and each one passes the call-time check; the stand-ins stay
        (the old union), and an id find() never offered is still refused."""
        sim = FindOnlyHdriSim()
        self.assertIsNone(catalogue.backend_catalogue(sim, 'hdri'), 'find-only: no catalogue() answer')
        cat = catalogue.build(LANG, sim)
        self.assertEqual(len(FindOnlyHdriSim.IDS), 530)
        self.assertTrue(set(FindOnlyHdriSim.IDS) <= cat['hdri'], 'all 530 offered ids')
        self.assertTrue(set(catalogue.HDRIS) <= cat['hdri'], 'the stand-ins stay for a find-only kind')
        self.assertEqual(catalogue.backend_problems(LANG, sim), [], 'nothing catalogued, nothing to report')
        srv = new_server(sim=FindOnlyHdriSim())
        try:
            L = Local(srv)
            L.one('face.start_from')
            for hdri in ('hdri_offered_000', 'hdri_offered_064', 'hdri_offered_529'):
                self.assertIn('ok', L.one('env.set_hdri', hdri_id=hdri), hdri)
            r = L.one('env.set_hdri', hdri_id='hdri_offered_530')
            self.assertIn('error', r)
            self.assertIn('not in the catalogue', r['error'])
        finally:
            srv.close()

    def test_none_answer_keeps_the_union(self):
        sim = CatalogueSim(answer=lambda: None)
        self.assertIsNone(catalogue.backend_catalogue(sim, 'hdri'), 'None: the kind is not catalogued')
        cat = catalogue.build(LANG, sim)
        self.assertEqual(cat['hdri'], frozenset(catalogue.HDRIS) | frozenset(REAL_HDRIS), 'BASE + find() ids')
        self.assertEqual(catalogue.backend_problems(LANG, sim), [], 'nothing catalogued, nothing to report')
        gen = catalogue.build(LANG, CatalogueSim(answer=lambda: (x for x in REAL_HDRIS)))
        self.assertEqual(gen['hdri'], frozenset(REAL_HDRIS), 'a non-empty generator is a catalogue')

    def test_empty_answer_is_an_empty_catalogue(self):
        """v3.3 fix round (VERIFY1 C1): [] or an empty generator is an empty catalogue, never the stand-ins, and
        backend_problems() reports it. An answer with no strings in it is empty too."""
        for label, answer in (('[]', lambda: []), ('iter(())', lambda: iter(())),
                              ('empty generator', lambda: (x for x in ())), ('no strings', lambda: [7, None])):
            sim = CatalogueSim(answer=answer)
            self.assertEqual(catalogue.backend_catalogue(sim, 'hdri'), frozenset(), label)
            cat = catalogue.build(LANG, sim)
            self.assertEqual(cat['hdri'], frozenset(), label)
            for stand_in in ('hdri_001', 'hdri_744'):
                self.assertNotIn(stand_in, cat['hdri'], label)
            probs = catalogue.backend_problems(LANG, sim)
            self.assertIn('hdri: the backend catalogue is empty', probs, label)
            self.assertIn("hdri: find() id 'hdri_real_a' is not in the backend catalogue", probs, label)
            plain = catalogue.build(LANG, TestSim())
            for kind in plain:
                if kind != 'hdri':
                    self.assertEqual(cat[kind], plain[kind], f'{label}: {kind} unchanged')
        self.assertFalse(any('is empty' in p for p in catalogue.backend_problems(LANG, CatalogueSim())),
                         'a non-empty catalogue is not reported as empty')

    def test_empty_answer_refuses_every_id_at_call_time(self):
        srv = new_server(sim=CatalogueSim(answer=lambda: []))
        try:
            L = Local(srv)
            L.one('face.start_from')
            for hdri in ('hdri_001', 'hdri_744', 'hdri_real_a'):
                r = L.one('env.set_hdri', hdri_id=hdri)
                self.assertIn('error', r, hdri)
                self.assertIn('not in the catalogue', r['error'], hdri)
        finally:
            srv.close()

    def test_base_id_refused_at_call_time(self):
        srv = new_server(sim=CatalogueSim())
        try:
            L = Local(srv)
            L.one('face.start_from')
            r = L.one('env.set_hdri', hdri_id='hdri_001')
            self.assertIn('error', r)
            self.assertIn('not in the catalogue', r['error'])
            self.assertIn('(nearest: ', r['error'])
            self.assertIn('hdri_real_', r['error'])
            self.assertIn('ok', L.one('env.set_hdri', hdri_id='hdri_real_b'), 'a backend id passes')
        finally:
            srv.close()
        srv = new_server()
        try:
            L = Local(srv)
            L.one('face.start_from')
            self.assertIn('ok', L.one('env.set_hdri', hdri_id='hdri_001'), 'no backend catalogue: stand-ins as before')
        finally:
            srv.close()

    def test_find_ids_resolve_to_files(self):
        root = tempfile.mkdtemp(prefix='cgcat-')
        self.addCleanup(shutil.rmtree, root, True)
        for i in REAL_HDRIS:
            open(os.path.join(root, i + '.exr'), 'wb').close()
        self.assertEqual(catalogue.backend_problems(LANG, CatalogueSim(root)), [])
        os.remove(os.path.join(root, 'hdri_real_b.exr'))
        probs = catalogue.backend_problems(LANG, CatalogueSim(root))
        self.assertEqual(len(probs), 1, probs)
        self.assertIn("'hdri_real_b' resolves to no file", probs[0])
        probs = catalogue.backend_problems(LANG, CatalogueSim(root, extra_find=['hdri_ghost']))
        self.assertIn("hdri: find() id 'hdri_ghost' is not in the backend catalogue", probs)
        self.assertTrue(any('hdri_real_b' in p for p in probs))

    def test_defaults_and_skills_outside_the_catalogue_are_reported(self):
        probs = catalogue.backend_problems(LANG, TopSim())
        self.assertIn("top_colour: top.set_colour name default 'heather_grey' is not in the backend catalogue", probs)
        self.assertEqual(catalogue.backend_problems(LANG, TestSim()), [], 'nothing catalogued, nothing to report')

        class MakeupSim(TestSim):
            def catalogue(self, kind):
                return ['lip_rose'] if kind == 'makeup_colour' else None
        probs = catalogue.backend_problems(LANG, MakeupSim())
        self.assertTrue(any(p.startswith("makeup_colour: skill name 'lip_red'") for p in probs), probs)


if __name__ == '__main__':
    unittest.main()
