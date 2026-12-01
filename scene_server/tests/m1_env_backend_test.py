"""P3 plain tests of the backend's env authority path (scene_server/backend.py under the token: P3 PREREG §3.4, §6.2,
§6.3; the separate backend patch). chargen scene_server, 15 Nov 2026; stage C fix round 16 Nov (B3 asserted; Q24's map
check on the backend load path; SHOULD 3: a worker server fault at materialize is an infra_faults entry, kind 'env' or
'worker', with the fixed agent text; rebase turn 17 Nov: R3A_BUILT on the mh template, ruling 3). No Blender: the backend has no worker, or a stand-in connection with scripted
replies; the manifests are synthetic (made-up ids). Needs the face model on D: (FaceAuthority), like m1_item8_test.

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_env_backend_test.py
"""
import json
import os
import shutil
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
TESTS = os.path.dirname(os.path.abspath(__file__))
if TESTS not in sys.path:
    sys.path.insert(0, TESTS)

from m0_common import B, face_authority, data_ok  # noqa: E402
import server as S  # noqa: E402
from prim import env as E  # noqa: E402
from prim import hdri_manifest as HM  # noqa: E402
from m1_env_pure_test import fake_set  # noqa: E402
import wb_rule  # noqa: E402


# what data_ok() checks (m0_common): the MetaHuman library and the face-control data
DATA_WHY = (f'needs the MetaHuman library and the face-control data: {B.MH_LIB}/face_model_presets.npz or '
            f'{B.E2_OUT}/controls_anchored.npz is missing (set $CHARGEN_MH_LIB and $CHARGEN_E2_OUT to the folders)')


@unittest.skipUnless(data_ok(), DATA_WHY)
class EnvBackend(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.raw, cls.sha, cls.dir = fake_set(5)
        cls.mfst = HM.parse(cls.raw, cls.sha)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def backend(self, built=('face', 'env')):
        b = B.BlenderBackend(worker=None, face=face_authority(), built=built, hdri_manifest=self.mfst)
        srv = S.Server(b, budget=0, publish=False)
        b.bind(srv)
        return b, srv, srv.attach('client')

    def test_m0_backend_is_unchanged(self):
        b = B.BlenderBackend(worker=None, face=face_authority())
        self.assertIsNone(b.catalogue('hdri'))
        self.assertEqual(b.find('hdri', ''), [])
        self.assertEqual(b.commit_checks, frozenset())
        self.assertIsNone(b.hdri_manifest)

    def test_catalogue_find_and_commit_checks_with_env(self):
        b, _, _ = self.backend()
        self.assertEqual(b.catalogue('hdri'), frozenset(self.mfst.ids))
        self.assertEqual(b.find('hdri', 'studio'), E.find_hdri(self.mfst, 'studio'))
        self.assertEqual(b.commit_checks, frozenset({'env'}))

    def test_env_built_without_a_manifest_at_its_pin_does_not_start(self):
        with self.assertRaises(HM.ManifestError):
            B.load_hdri_manifest(self.dir, '0' * 64)
        m = B.load_hdri_manifest(self.dir, self.sha)
        self.assertEqual(m.ids, self.mfst.ids)
        with self.assertRaises(HM.ManifestError):
            B.load_hdri_manifest(self.dir + '_missing', self.sha)

    def test_set_hdri_reply_and_the_one_text(self):
        b, srv, tok = self.backend()
        h = self.mfst.ids[0]
        srv.begin('a', client=tok)
        r = srv.handle('env.set_hdri', {'hdri_id': h}, client=tok)
        srv.end(True)
        self.assertEqual(r.get('ok'), E.set_hdri_result(self.mfst.rows[h], wb_rule.valid_kelvin))
        # layer 2 alone (the request layer's catalogue bypassed): the same text
        with self.assertRaises(S.Refused) as cm:
            B.mirror_set_hdri({'hdri_id': 'not_a_row'}, b)
        self.assertEqual(str(cm.exception), E.unknown_hdri_text('not_a_row', S.nearest('not_a_row', self.mfst.ids)))
        srv.begin('b', client=tok)
        r = srv.handle('env.set_hdri', {'hdri_id': 'not_a_row'}, client=tok)
        srv.end(False)
        self.assertIn(E.unknown_hdri_text('not_a_row', S.nearest('not_a_row', self.mfst.ids)), r['error'])

    def test_specs_env_is_prim_envs_spec(self):
        b, srv, tok = self.backend()
        srv.begin('s', client=tok)
        for n, kw in E.start_calls():
            r = srv.handle(n, kw, client=tok)
            self.assertNotIn('error', r, json.dumps(r)[:300])
        srv.end(True)
        got = b.specs()['env']
        self.assertEqual(E.canonical(got), E.canonical(E.spec_of(srv.doc.slots, self.mfst)))
        self.assertEqual([x['name'] for x in got['lights']], ['rig_studio_key', 'rig_studio_fill', 'rig_studio_rim'])

    def test_layer2_nearest_never_offers_a_reserved_id(self):
        """H-6 at layer 2: the mirror's nearest names, over the pinned manifest, for 300 near-names of the reserved
        ids (seed 20261651), never name a reserved id; counts only (ids stay in memory)."""
        import random
        from m1_h3_env_test import manifest, reserved_ids
        mfst, res = manifest(), sorted(reserved_ids())
        rs = set(res)

        class Holder:
            hdri_manifest = mfst
            _reply = None

        rng = random.Random(20261651)
        n_bad = n_text = 0
        for _ in range(300):
            h = rng.choice(res)
            i = rng.randrange(len(h))
            probe = h[:i] + rng.choice('abcdefghijklmnopqrstuvwxyz_0123456789') + h[i + 1:]
            if probe in mfst:
                continue
            try:
                B.mirror_set_hdri({'hdri_id': probe}, Holder())
                txt = ''
            except S.Refused as e:
                txt = str(e)
            except Exception:  # noqa: BLE001  (a wrong outcome: counted, never printed)
                txt = ''
            head = E.unknown_hdri_text(probe)
            if not txt.startswith(head):
                continue
            n_text += 1
            tail = txt[len(head):]
            names = tail[len(' (nearest: '):-1].split(', ') if tail.startswith(' (nearest: ') else []
            n_bad += sum(1 for x in names if x in rs)
        self.assertEqual(n_bad, 0, f'{n_bad} layer-2 texts name a reserved id')
        self.assertGreater(n_text, 250, f'only {n_text} probes got the one text')

    def test_specs_refuses_a_document_without_a_world(self):
        """NIT B3: the refusal is asserted (S.Refused with prim/env's text), never an EnvRefused that escapes."""
        b, srv, tok = self.backend()
        srv.begin('s', client=tok)
        srv.handle('env.add_light', {'kind': 'lamp', 'power_w': 2.0}, client=tok)
        srv.end(True)
        try:
            b.specs()
            got = None
        except Exception as e:  # noqa: BLE001  (judged below: only S.Refused is right)
            got = e
        self.assertIsInstance(got, S.Refused)
        self.assertIn('no world is set', str(got))

    def test_q24_one_changed_map_refuses_on_the_backend(self):
        """SHOULD 4 (B5): load_hdri_manifest checks the subset's maps: one map's bytes changed refuses (ManifestError),
        so no session starts; the clean folder loads."""
        bad = tempfile.mkdtemp(prefix='p3q24b-')
        shutil.rmtree(bad)
        try:
            shutil.copytree(self.dir, bad)
            m = sorted(os.listdir(os.path.join(bad, HM.MAPS_DIR)))[0]
            with open(os.path.join(bad, HM.MAPS_DIR, m), 'ab') as fh:
                fh.write(b'!')
            with self.assertRaises(HM.ManifestError):
                B.load_hdri_manifest(bad, self.sha)
            self.assertEqual(B.load_hdri_manifest(self.dir, self.sha).ids, self.mfst.ids)
        finally:
            shutil.rmtree(bad, ignore_errors=True)

    def test_a_server_fault_mid_episode_is_an_infra_fault_with_the_fixed_text(self):
        """SHOULD 3: the worker replies to materialize with its env server fault (a missing HDRI file: worker.EnvFault,
        the reply's fault 'env') after a first materialize that built: the backend records {'ref', 'kind': 'env',
        'attempt': 0} in infra_faults (the runner voids such an episode: runner/tests/m4_runner_test.py) and the agent
        gets the fixed text with that ref. Any other unexpected error is kind 'worker', a WorkerInfraError keeps its own
        kind (fix review NIT; a GPU out-of-memory, say); a refusal records nothing."""
        replies = [{'ok': {'built': ['face', 'env', 'camera']}},
                   {'error': 'EnvFault: env: env.hdri: FileNotFoundError (a server fault: the subset, the file or its '
                             'md5)', 'trace': 'Traceback ...', 'fault': 'env'},
                   {'error': 'KeyError: x', 'trace': 'Traceback ...', 'fault': 'worker'},
                   {'error': 'TypeError: y', 'trace': 'Traceback ...'},
                   {'error': 'RuntimeError: out of memory', 'infra': 'gpu_oom', 'retryable': True, 'fault': 'env'},
                   {'error': 'materialize: refused', 'refused': True}]

        class Conn:
            def __init__(self):
                self.msg = None

            def send(self, msg, blobs=(), timeout=None):
                self.msg = msg

            def recv(self, timeout=None):
                return dict(replies.pop(0), id=self.msg['id']), []

            def close(self):
                pass
        b, srv, tok = self.backend()
        b.worker = B.WorkerClient(Conn())
        srv.begin('s', client=tok)
        for n, kw in E.start_calls():
            srv.handle(n, kw, client=tok)
        srv.end(True)
        b.materialize()
        self.assertEqual(b.infra_faults, [])
        srv.begin('h', client=tok)
        srv.handle('env.set_hdri', {'hdri_id': self.mfst.ids[0]}, client=tok)
        srv.end(True)
        kinds = []
        for i, want_kind in enumerate(('env', 'worker', 'worker', 'gpu_oom', None)):
            with self.assertRaises(S.Refused) as cm:
                b.materialize()
            txt = str(cm.exception)
            self.assertEqual(len(b.infra_faults), min(i + 1, 4))      # one entry per server fault, none on a refusal
            if want_kind is None:
                self.assertRegex(txt, r'^scene: the scene worker refused it \(ref [^)]+\); the call changed nothing$')
                continue
            ref = b.infra_faults[-1]['ref']
            kinds.append(b.infra_faults[-1]['kind'])
            self.assertEqual(txt, f'scene: the scene worker failed (ref {ref}); the call changed nothing')
            self.assertEqual(b.infra_faults[-1], {'ref': ref, 'kind': want_kind, 'attempt': 0})
            self.assertNotIn('FileNotFound', txt)
        self.assertEqual(kinds, ['env', 'worker', 'worker', 'gpu_oom'])


class Conn:
    """A stand-in worker connection: every operation succeeds (materialize builds what it was sent)."""

    def __init__(self):
        self.msg, self.ops = None, []

    def send(self, msg, blobs=(), timeout=None):
        self.msg = msg
        self.ops.append(msg['op'])

    def recv(self, timeout=None):
        return {'ok': {'built': [s['part'] for s in self.msg.get('specs', ())]}, 'id': self.msg['id']}, []

    def close(self):
        pass


@unittest.skipUnless(data_ok(), DATA_WHY)
class R3aBuilt(unittest.TestCase):
    """Ruling 3: backend.R3A_BUILT on the mh template serves set_hdri and find('hdri') from the drawable
    manifest, gives the studio rig's 4 start rows when the task has no env call, and writes the env record (the start
    record's 'env', specs()['env'] from the document and the shot record's env block at the manifest's sha256). The
    episode is episode.Episode's own start code on a real backend with a stand-in worker connection."""

    @classmethod
    def setUpClass(cls):
        cls.raw, cls.sha, cls.dir = fake_set(12)
        cls.mfst = HM.parse(cls.raw, cls.sha)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def episode(self):
        import episode as EP
        b = B.BlenderBackend(worker=B.WorkerClient(Conn()), face=face_authority(), built=B.R3A_BUILT,
                             template={'kind': 'mh', 'char': 'r3a_test', 'id': 'mh:r3a_test'}, hdri_manifest=self.mfst)
        ep = EP.Episode.__new__(EP.Episode)
        ep.server = S.Server(b, budget=10, publish=False)
        b.bind(ep.server)
        ep.backend = b
        ep._end = ep.server.end
        ep.server.end = ep.end
        ep.tok = ep.server.attach('control')
        ep.start_info = None
        return EP, ep, b

    def cell(self, ep, calls):
        ep.begin('cell')
        out = [ep.call(n, **kw) for n, kw in calls]
        return out, ep.end(True)

    def test_the_set_and_the_default(self):
        self.assertEqual(B.R3A_BUILT, ('face', 'eyes', 'skin', 'env'))
        self.assertEqual(B.default_built({'kind': 'mh'}), ('face', 'eyes', 'skin'))      # the default does not move
        self.assertNotIn('env', B.default_built({'kind': 'topo'}))

    def test_an_r3a_backend_serves_the_manifest_starts_the_rig_and_writes_the_env_record(self):
        EP, ep, b = self.episode()
        self.assertEqual(b.commit_checks, frozenset({'env'}))
        info = ep.start(20261612, 'p3-r3a-built')
        self.assertEqual(info['env'], {'rig': 'studio', 'explicit': []})
        todo, _ = EP.start_calls(20261612, 'p3-r3a-built', built=b.built)
        self.assertEqual(todo[-4:], E.start_calls())                                      # the rig rows go last
        sp = b.specs()['env']
        self.assertEqual([x['name'] for x in sp['lights']], ['rig_studio_key', 'rig_studio_fill', 'rig_studio_rim'])
        eb = b._env_block(sp)
        self.assertEqual((eb['world_kind'], eb['level'], eb['manifest_sha256']), ('grey', 0.35, self.mfst.sha256))
        self.assertLessEqual(set(eb), set(E.SHOT_KEYS_COMMON + E.SHOT_KEYS_GREY))
        out, r = self.cell(ep, [('find', {'kind': 'hdri', 'query': ''})])
        self.assertEqual(out[0].get('ok'), [list(x) for x in E.find_hdri(self.mfst, '')[:8]])
        h = self.mfst.ids[2]
        out, r = self.cell(ep, [('env.set_hdri', {'hdri_id': h, 'rotation_deg': 30.0})])
        self.assertTrue(r['ok'], r)
        self.assertEqual(out[0].get('ok'), E.set_hdri_result(self.mfst.rows[h], wb_rule.valid_kelvin))
        self.assertIn('materialize', b.worker.conn.ops)                                    # the env commit check ran
        sp = b.specs()['env']
        eb = b._env_block(sp)
        self.assertEqual((eb['world_kind'], eb['hdri_id'], eb['hdri_md5'], eb['manifest_sha256'], eb['rotation_deg']),
                         ('hdri', h, self.mfst.rows[h]['md5'], self.mfst.sha256, 30.0))
        self.assertLessEqual(set(eb), set(E.SHOT_KEYS_COMMON + E.SHOT_KEYS_HDRI))
        out, r = self.cell(ep, [('env.set_hdri', {'hdri_id': 'not_a_row'})])
        self.assertIn(E.unknown_hdri_text('not_a_row'), out[0].get('error', ''))


if __name__ == '__main__':
    unittest.main(verbosity=2)
