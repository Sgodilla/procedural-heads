"""P3 stage C, plain: the env part's keys and rebuilds (P3 PREREG draft 1 section 9.2, C-1 .. C-4). chargen
scene_server, 16 Nov 2026. Plain Python; no Blender; no HDRI data (the manifests are m1_env_pure_test's synthetic
ones, with made-up ids).
    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_env_cache_test.py
C-1  the env key changes on any env argument, on the manifest pin and on the face key.
C-2  it does not change on a skin, hair or top change.
C-3  an env change rebuilds env only (a stub build that counts: face, hair, skin and the rest are not built again);
     no part lists env upstream (cache.DEPENDS).
C-4  the ABSENT rule: the start document's env always builds (a grey world and the studio rig's three lights);
     every light can go, the world cannot (no row removes it); a document with no world is refused.
"""
import os
import shutil
import sys
import unittest

sys.dont_write_bytecode = True
TESTS = os.path.dirname(os.path.abspath(__file__))
if TESTS not in sys.path:
    sys.path.insert(0, TESTS)
import m1_env_pure_test as T  # noqa: E402  (its path set-up, synthetic manifests and doc_of)
import cache as C  # noqa: E402
from prim import env as E  # noqa: E402
from prim import hdri_manifest as HM  # noqa: E402

FACE = {'template': 'topo', 'rest_sha256': None, 'source': None}


def env_key(specs):
    return dict(C.with_keys(specs))['env']['key']


class Keys(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw, cls.sha, cls.dir = T.fake_set(4)
        cls.mfst = HM.parse(cls.raw, cls.sha)
        raw2, sha2, cls.dir2 = T.fake_set(4, classes=('studio', 'urban'))     # another manifest (another pin)
        cls.mfst2 = HM.parse(raw2, sha2)
        cls.hid = cls.mfst.ids[0]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)
        shutil.rmtree(cls.dir2, ignore_errors=True)

    def spec(self, calls, mfst=None):
        return E.spec_of(T.doc_of(calls).slots, mfst or self.mfst)

    def base_calls(self):
        return [('env.set_hdri', {'hdri_id': self.hid, 'rotation_deg': 30.0, 'strength': 1.0}),
                ('env.add_light', {'kind': 'softbox', 'power_w': 40.0, 'name': 'key'})]

    def test_c1_env_key_changes_on_any_env_argument_the_manifest_pin_and_the_face_key(self):
        base = self.spec(self.base_calls())
        k0 = env_key({'face': FACE, 'env': base})
        changed = {
            'rotation_deg': [('env.set_hdri', {'hdri_id': self.hid, 'rotation_deg': 31.0, 'strength': 1.0}),
                             self.base_calls()[1]],
            'strength': [('env.set_hdri', {'hdri_id': self.hid, 'rotation_deg': 30.0, 'strength': 1.5}),
                         self.base_calls()[1]],
            'hdri_id': [('env.set_hdri', {'hdri_id': self.mfst.ids[2], 'rotation_deg': 30.0, 'strength': 1.0}),
                        self.base_calls()[1]],
            'power_w': [self.base_calls()[0], ('env.add_light', {'kind': 'softbox', 'power_w': 41.0, 'name': 'key'})],
            'a second light': self.base_calls() + [('env.add_light', {'kind': 'fill', 'power_w': 5.0})],
            'the grey world': [('env.set_grey_world', {}), self.base_calls()[1]],
        }
        keys = {what: env_key({'face': FACE, 'env': self.spec(calls)}) for what, calls in changed.items()}
        self.assertNotIn(k0, keys.values())
        self.assertEqual(len(set(keys.values())), len(keys))
        same_id_other_pin = self.spec(self.base_calls(), self.mfst2)          # the same id and md5, another manifest
        self.assertNotEqual(env_key({'face': FACE, 'env': same_id_other_pin}), k0)
        other_face = dict(FACE, rest_sha256='a' * 64)
        self.assertNotEqual(env_key({'face': other_face, 'env': base}), k0)
        # the env spec's own sha256 (the P4 seam) does not hold the face: the same env on another face hashes the same
        self.assertEqual(E.env_spec_sha256(dict(C.with_keys({'face': other_face, 'env': base}))['env']),
                         E.env_spec_sha256(base))

    def test_c2_env_key_holds_on_skin_hair_and_top_changes(self):
        env = self.spec(self.base_calls())
        k0 = env_key({'face': FACE, 'hair': {'style': 'a'}, 'top': {'g': 1}, 'skin': {'tone': 1}, 'env': env})
        for parts in ({'hair': {'style': 'b'}, 'top': {'g': 1}, 'skin': {'tone': 1}},
                      {'hair': {'style': 'a'}, 'top': {'g': 2}, 'skin': {'tone': 1}},
                      {'hair': {'style': 'a'}, 'top': {'g': 1}, 'skin': {'tone': 2}}, {}):
            self.assertEqual(env_key(dict(parts, face=FACE, env=env)), k0, parts)

    def test_c3_an_env_change_rebuilds_env_only(self):
        self.assertEqual([p for p in C.PARTS if 'env' in C.DEPENDS[p]], [])      # M-16: no part lists env upstream
        built = []
        cache = C.PartCache()
        parts = {'face': FACE, 'hair': {'style': 'a'}, 'brows': {'b': 1}, 'top': {'g': 1}, 'skin': {'tone': 1},
                 'env': self.spec(self.base_calls()), 'camera': {'framing': 'default'}}
        cache.materialize(C.with_keys(parts), lambda p, s: built.append(p))
        self.assertEqual(built, ['face', 'hair', 'brows', 'top', 'skin', 'env', 'camera'])
        before = dict(cache.builds)
        parts['env'] = self.spec(self.base_calls() + [('env.add_light', {'kind': 'fill', 'power_w': 5.0})])
        again = cache.materialize(C.with_keys(parts), lambda p, s: None)
        self.assertEqual(again, ['env'])
        self.assertEqual({p: cache.builds[p] - before[p] for p in C.PARTS},
                         {p: int(p == 'env') for p in C.PARTS})
        parts['face'] = dict(FACE, rest_sha256='b' * 64)     # a face change re-keys everything downstream, env too
        self.assertEqual(cache.materialize(C.with_keys(parts), lambda p, s: None),
                         ['face', 'hair', 'brows', 'top', 'skin', 'env', 'camera'])

    def test_c4_the_start_env_always_builds_and_no_call_removes_the_world(self):
        start = E.start_calls()
        sp = self.spec(start)
        self.assertEqual(sp['world']['kind'], 'grey')
        self.assertEqual([x['name'] for x in sp['lights']], ['rig_studio_key', 'rig_studio_fill', 'rig_studio_rim'])
        none_left = self.spec(start + [('env.clear_lights', {})])
        self.assertEqual((none_left['world'], none_left['lights']), (sp['world'], []))
        one_gone = self.spec(start + [('env.remove_light', {'name': 'rig_studio_fill'})])
        self.assertEqual([x['name'] for x in one_gone['lights']], ['rig_studio_key', 'rig_studio_rim'])
        self.assertEqual([r for r in E.ROWS if 'world' in r and not r.startswith('env.set_')], [])
        with self.assertRaises(E.EnvRefused):
            self.spec([('env.add_light', {'kind': 'softbox', 'power_w': 40.0})])


if __name__ == '__main__':
    unittest.main(verbosity=2)
