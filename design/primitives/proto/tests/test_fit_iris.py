"""face.fit_measured's iris arguments: all 6 or none, on the proto Server with Sim2.

R3a prints no iris row, so compare_shape's fit_args holds the 20 named-feature arguments; fit_measured(**fit_args) must
be a whole call. With none of the 6 iris arguments the fit keeps the iris features at the start face's values (Sim2's
per-feature fit never moves an untargeted feature; the real server anchors them: scene_server/tests/m1_fit_iris_test.py)
and the reply says so (fit_reply v2: iris='held_at_start'); some but not all of the 6 refuse with one fixed text and
change nothing; all 26 is the call as before, its reply fit_reply v1's byte for byte. Sim2's api pin still holds.
"""
import inspect
import json
import unittest

from common import Local, S, snapshot

import fit_reply as FR
import make_example as ME
import proto_build as PB

IRIS_ARGS = ('iris_spacing_mm', 'iris_spacing_se_mm', 'iris_drop_nasion_mm', 'iris_drop_nasion_se_mm',
             'iris_rise_menton_mm', 'iris_rise_menton_se_mm')


def world(seed=7):
    return S.Server(ME.Sim2(seed=seed), budget=400)


def ok(r):
    if 'error' in r:
        raise AssertionError(r['error'])
    return r['ok']


def args26(srv):
    """Sim2's own fit arguments (all 26), as its fuzz draws them."""
    return dict(srv.sim.fit_args())


class FitIris(unittest.TestCase):
    def setUp(self):
        self.srv = world()
        self.L = Local(self.srv)
        ok(self.L.one('face.start_from'))

    def tearDown(self):
        self.srv.close()

    def test_the_constants_agree(self):
        self.assertEqual(S.FIT_IRIS_ARGS, IRIS_ARGS)
        want = {('face.fit_measured', k) for k in IRIS_ARGS}
        self.assertEqual({p for p in S.OPTIONAL_DESPITE_NO_DEFAULT if p[0] == 'face.fit_measured'}, want)
        self.assertEqual({p for p in PB.OPTIONAL_DESPITE_NO_DEFAULT if p[0] == 'face.fit_measured'}, want)
        self.assertEqual(FR.IRIS, ('iris_spacing', 'iris_drop_nasion', 'iris_rise_menton'))

    def test_the_agent_library_takes_the_20(self):
        import chargen
        sig = inspect.signature(chargen.face.fit_measured).parameters
        self.assertEqual(len(sig), 26)
        for k, p in sig.items():
            if k in IRIS_ARGS:
                self.assertIs(p.default, chargen.KEEP, k)
            else:
                self.assertIs(p.default, inspect.Parameter.empty, k)

    def test_twenty_named_arguments_are_served_and_the_iris_held(self):
        kw = {k: v for k, v in args26(self.srv).items() if k not in IRIS_ARGS}
        self.assertEqual(len(kw), 20)
        f0 = ME.sim2_face(self.srv.doc)
        r = ok(self.L.one('face.fit_measured', **kw))
        self.assertEqual(list(r), list(FR.KEYS) + [FR.IRIS_KEY])
        self.assertEqual(r[FR.IRIS_KEY], FR.IRIS_HELD)
        self.assertEqual(list(r['quality']), [f for f in FR.OBSERVED if f not in FR.IRIS])
        f1 = ME.sim2_face(self.srv.doc)
        for f in FR.IRIS:
            self.assertEqual(f1[f], f0[f], f)                  # the start's values, exactly
        self.assertNotEqual([f1[f] for f in FR.OBSERVED[:10]], [f0[f] for f in FR.OBSERVED[:10]])

    def test_explicit_none_is_the_same_as_left_out(self):
        kw = dict(args26(self.srv), **{k: None for k in IRIS_ARGS})
        r = ok(self.L.one('face.fit_measured', **kw))
        self.assertEqual(r[FR.IRIS_KEY], FR.IRIS_HELD)

    def test_explicit_none_exports_the_same_file(self):
        """Review NIT (server.py:541): the 6 iris arguments given as None are dropped from the call, so the same face
        exports the same canonical file as the 20-argument call, byte for byte."""
        named = {k: v for k, v in args26(self.srv).items() if k not in IRIS_ARGS}
        out = []
        for extra in ({}, {k: None for k in IRIS_ARGS}):
            srv = world()
            try:
                L = Local(srv)
                ok(L.one('face.start_from'))
                ok(L.one('face.fit_measured', **dict(named, **extra)))
                out.append(ok(L.one('doc.export')))
            finally:
                srv.close()
        self.assertEqual(json.dumps(out[0], sort_keys=True), json.dumps(out[1], sort_keys=True))
        self.assertNotIn('iris_spacing_mm', json.dumps(out[1]))

    def test_a_partial_iris_set_refuses_and_changes_nothing(self):
        full = args26(self.srv)
        for drop in (IRIS_ARGS[:1], IRIS_ARGS[1:2], IRIS_ARGS[:2], IRIS_ARGS[2:]):
            kw = {k: v for k, v in full.items() if k not in drop}
            before = snapshot(self.srv)
            r = self.L.one('face.fit_measured', **kw)
            self.assertEqual(r.get('error'), S.FIT_IRIS_PARTIAL, drop)
            self.assertEqual(snapshot(self.srv)[:-1], before[:-1], drop)       # the log grows by the refusal only
        kw = dict(full, iris_spacing_mm=None)
        self.assertEqual(self.L.one('face.fit_measured', **kw).get('error'), S.FIT_IRIS_PARTIAL)

    def test_all_26_is_the_call_as_before(self):
        kw = args26(self.srv)
        r = ok(self.L.one('face.fit_measured', **kw))
        self.assertEqual(list(r), list(FR.KEYS))
        self.assertEqual(list(r['quality']), list(FR.OBSERVED))

    def test_sim2_api_pin_holds(self):
        ME.sim2_check_api('test_fit_iris')                     # raises on a pin mismatch
        self.assertEqual(ME.sim2_api_sha(ME.sim2_api_form()), ME.SIM2_API_PIN)


if __name__ == '__main__':
    unittest.main()
