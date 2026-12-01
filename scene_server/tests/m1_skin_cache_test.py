"""P6: cache.py's skin edges. Plain Python, no data; under a second.

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_skin_cache_test.py

Q8: 'face' is upstream of skin. Q9: a part the document does not have carries the fixed ABSENT key, distinct from
None (not built, refused); removed equals never-had, byte for byte.
"""
import os
import sys
import unittest

sys.dont_write_bytecode = True
SS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SS not in sys.path:
    sys.path.insert(0, SS)

sys.path.append(os.path.join(os.path.dirname(SS), 'design', 'primitives', 'serverlib'))   # P4: wb_rule

import cache as C  # noqa: E402
from prim import camera as PC  # noqa: E402       (P4: the camera part's spec)

SKIN = {'index': 3, 'tone': 'T1_light'}


def specs(face='f1', **extra):
    out = {'face': {'template': 'topo:L2_1048', 'rest_sha256': face}, 'skin': dict(SKIN),
           'env': {'rig': 'studio', 'az_offset_deg': 20.0}, 'camera': PC.default_spec()}   # P4's camera spec
    out.update(extra)
    return out


class SkinEdges(unittest.TestCase):
    def test_face_is_upstream(self):
        self.assertEqual(C.DEPENDS['skin'], ('face', 'hair', 'brows', 'beard', 'top'))
        for p, ups in C.DEPENDS.items():
            for u in ups:
                self.assertLess(C.PARTS.index(u), C.PARTS.index(p))
        a = dict(C.with_keys(specs(), absent=('hair', 'brows', 'beard', 'top')))
        b = dict(C.with_keys(specs(face='f2'), absent=('hair', 'brows', 'beard', 'top')))
        self.assertNotEqual(a['skin']['key'], b['skin']['key'])           # a face edit re-keys skin
        self.assertEqual(a['skin']['up']['face'], a['face']['key'])
        self.assertIn('skin', C.PartCache().invalidate_from('face'))

    def test_absent_and_none(self):
        out = dict(C.with_keys(specs(), absent=('hair', 'brows', 'beard', 'top')))
        self.assertEqual(out['skin']['up'], {'face': out['face']['key'], 'hair': C.ABSENT, 'brows': C.ABSENT,
                                             'beard': C.ABSENT, 'top': C.ABSENT})
        self.assertNotIn('hair', out)
        out = dict(C.with_keys(specs()))                                   # neither sent nor absent: None (refused)
        self.assertIsNone(out['skin']['up']['hair'])
        self.assertNotEqual(C.ABSENT, None)
        self.assertNotEqual(len(C.ABSENT), 64)                             # never a sha256 key
        with self.assertRaises(ValueError):
            C.with_keys(specs(hair={'x': 1}), absent=('hair',))
        with self.assertRaises(ValueError):
            C.with_keys(specs(), absent=('tattoo',))
        self.assertEqual(C.with_keys(specs()), C.with_keys(specs(), absent=()))   # M0 callers unchanged

    def test_removed_equals_never_had(self):
        """The authority side: the skin spec's bytes depend only on absence, not on its history. The worker side:
        a dropped part is EMPTY again with upkey ABSENT, exactly as a part that was never built."""
        never = dict(C.with_keys(specs(), absent=('hair', 'brows', 'beard', 'top')))['skin']
        with_hair = dict(C.with_keys(specs(hair={'style': 'b10_01'}), absent=('brows', 'beard', 'top')))
        removed = dict(C.with_keys(specs(), absent=('top', 'beard', 'hair', 'brows')))['skin']
        self.assertEqual(C.canon_json(removed).encode(), C.canon_json(never).encode())
        self.assertNotEqual(with_hair['skin']['key'], never['key'])
        fresh, used = C.PartCache(), C.PartCache()
        used.begin('hair')
        used.commit('hair', with_hair['hair']['key'])
        self.assertEqual(used.upkey('hair'), with_hair['hair']['key'])
        used.drop('hair')
        self.assertEqual(used.state['hair'], fresh.state['hair'])
        self.assertEqual(used.upkey('hair'), C.ABSENT)
        self.assertEqual(fresh.upkey('hair'), C.ABSENT)
        used.begin('brows')                                                # UNKNOWN: no key a downstream may carry
        self.assertIsNone(used.upkey('brows'))
        self.assertIsNone(used.key('hair'))


ABS = ('hair', 'brows', 'beard', 'top')


class DownstreamOfARebuild(unittest.TestCase):
    """Review S4: when an upstream part is rebuilt, a held part downstream of it that the call does not send is
    marked UNKNOWN (it was built on the old upstream), before the build."""

    def run_specs(self, c, sp, parts):
        order = [(p, s) for p, s in C.with_keys(sp, absent=ABS) if p in parts]
        seen = []
        built = c.materialize(order, lambda p, s: seen.append((p, dict(c.state))))
        return built, seen

    def test_face_rebuilt_without_skin_unknowns_skin(self):
        c = C.PartCache()
        built, _ = self.run_specs(c, specs(), ('face', 'skin', 'env', 'camera'))
        self.assertEqual(built, ['face', 'skin', 'env', 'camera'])
        built, seen = self.run_specs(c, specs(face='f2'), ('face', 'env', 'camera'))
        self.assertEqual(built, ['face', 'env', 'camera'])              # sent downstream parts are re-keyed: rebuilt
        self.assertEqual(seen[0][1]['skin'], (C.UNKNOWN, None))       # write-ahead: before face's build ran
        self.assertEqual(c.status('skin'), C.UNKNOWN)
        self.assertEqual((c.status('env'), c.status('camera')), (C.OK, C.OK))
        for p in ('eyes', 'hair', 'top'):                               # never held: they stay EMPTY
            self.assertEqual(c.status(p), C.EMPTY)
        built, _ = self.run_specs(c, specs(face='f2'), ('face', 'skin', 'env', 'camera'))
        self.assertEqual(built, ['skin'])                               # the next call that sends skin rebuilds it

    def test_kept_upstream_or_sent_downstream_is_untouched(self):
        c = C.PartCache()
        self.run_specs(c, specs(), ('face', 'skin', 'env', 'camera'))
        k = c.key('skin')
        built, _ = self.run_specs(c, specs(), ('face', 'env', 'camera'))   # face not rebuilt: nothing to invalidate
        self.assertEqual((built, c.status('skin'), c.key('skin')), ([], C.OK, k))
        built, _ = self.run_specs(c, specs(face='f3'), ('face', 'skin', 'env', 'camera'))
        self.assertEqual(built, ['face', 'skin', 'env', 'camera'])      # sent: rebuilt as before
        self.assertEqual(c.status('skin'), C.OK)

    def test_a_failed_upstream_build_still_unknowns_downstream(self):
        c = C.PartCache()
        self.run_specs(c, specs(), ('face', 'skin', 'env', 'camera'))
        order = [(p, s) for p, s in C.with_keys(specs(face='f4'), absent=ABS) if p == 'face']

        def boom(p, s):
            raise RuntimeError('build failed')
        with self.assertRaises(RuntimeError):
            c.materialize(order, boom)
        self.assertEqual((c.status('face'), c.status('skin')), (C.UNKNOWN, C.UNKNOWN))

    def test_downstream(self):
        self.assertEqual(C.PartCache().downstream('face'), [p for p in C.PARTS if p != 'face'])
        self.assertEqual(C.PartCache().downstream('hair'), ['beard', 'skin'])         # through beard too
        self.assertEqual(C.PartCache().downstream('skin'), [])
        self.assertEqual(C.PartCache().downstream('env'), [])


if __name__ == '__main__':
    unittest.main()
