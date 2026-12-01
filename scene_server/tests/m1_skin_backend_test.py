"""P6: the skin hooks in backend.py (R-P1-1 to R-P1-5).
chargen scene_server. Plain Python, no Blender: a FakeWorker records what materialize sends.

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_skin_backend_test.py

Needs D: (the skin library, its find files and the face data); without them every class skips. Prints no library
value: names, counts, booleans and key names only. No random draws (no seed).
"""
import os
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m0_common import B, C, S, Driver, FakeWorker, data_ok, new_server, snapshot  # noqa: E402

import numpy as np  # noqa: E402

import worker as W  # noqa: E402
from prim import looks as LK  # noqa: E402
from prim import skin as SKIN  # noqa: E402
from prim import skin_find as SF  # noqa: E402
from prim import skinspec as SKS  # noqa: E402

STUB = {'kind': 'stub', 'id': 'stub:test'}
SKIN_OK = os.path.isfile(os.path.join(B.SKIN_ROOT, SF.LABELS_FILE)) and \
    os.path.isfile(os.path.join(B.SKIN_ROOT, SF.EPIC_FILE))
DATA_WHY = (f'needs the MetaHuman library and the face-control data: {B.MH_LIB}/face_model_presets.npz or '
            f'{B.E2_OUT}/controls_anchored.npz is missing (set $CHARGEN_MH_LIB and $CHARGEN_E2_OUT to the folders)')
SKIN_WHY = (DATA_WHY + f', or the skin library\'s {os.path.join(B.SKIN_ROOT, SF.LABELS_FILE)} or '
            f'{os.path.join(B.SKIN_ROOT, SF.EPIC_FILE)} is missing (the skin library lives in skins2k/ of the library)')
HEX = 'ab' * 32


def err(r):
    return r.get('error') if isinstance(r, dict) else None


def with_face(s):
    """A face part in the document (face.start_from), so materialize sends the face's rest as blob 0."""
    from m0_common import valid_kwargs
    r = Driver(s).one('face.start_from', **valid_kwargs('face.start_from', s))
    assert err(r) is None, err(r)


def stub_server(worker=None, **kw):
    """A server on the worker's test-only template, building face and skin (named in built: backend.py never names
    that template, Q27)."""
    return new_server(worker=worker if worker is not None else FakeWorker(), built=('face', 'skin'),
                      template=dict(STUB), **kw)


def last_materialize(w):
    return [c for c in w.calls if c[0] == 'materialize'][-1]


def scalp_record(n=64):
    w = np.linspace(0.0, 1.0, n, dtype=np.float32)
    return LK.TintRecord('scalp', HEX, w, (0.2, 0.15, 0.1), {}, part_share=w[::-1].copy(), part_rgb=(0.3, 0.2, 0.1),
                         spec_w=np.full(n, 0.5, np.float32),
                         mottle={'between': 0.9, 'blotch': 0.2, 'blotch_mm': 8.0, 'cell_mm': 0.9})


class NIT1(unittest.TestCase):
    """FaceEval.library is explicit by kind: never a silent fallback."""

    def ev(self, source=None, start=None):
        return B.FaceEval(np.zeros((15, 3)), {}, np.zeros((3, 3), np.float32), None, source=source, start=start)

    def test_library_by_kind(self):
        self.assertEqual(self.ev(source={'library': 'identity_v2', 'id': 'L2_0001', 'sha256': HEX}).library,
                         'identity_v2')
        self.assertEqual(self.ev(start={'library': 'identity_v21'}).library, 'identity_v21')
        self.assertEqual(self.ev().library, B.V1_START_LIBRARY)
        both = self.ev(source={'library': 'identity_v1', 'id': 'L2_0001', 'sha256': HEX},
                       start={'library': 'identity_v21'})
        self.assertEqual(both.library, 'identity_v1')              # a source wins, by kind
        with self.assertRaises(KeyError):                          # a source without its library: no fallback
            self.ev(source={'id': 'L2_0001', 'sha256': HEX}).library
        with self.assertRaises(KeyError):                          # a start without its library: the same
            self.ev(start={'table_sha256': HEX}).library


class Built(unittest.TestCase):
    def test_default_built(self):
        self.assertEqual(B.default_built({'kind': 'topo', 'face': 'L2_1048'}), ('face',))
        self.assertEqual(B.default_built({'kind': 'mh', 'char': 'x'}), ('face', 'eyes', 'skin'))   # P5: the eyes too
        for t in (None, {}, 'mh', {'kind': None}, dict(STUB)):
            self.assertEqual(B.default_built(t), ('face',))
        self.assertEqual(B.SKIN_TEMPLATES, ('mh',))
        b = B.BlenderBackend(worker=None, template={'kind': 'mh', 'char': 'x'}, built=('face',))
        self.assertEqual(b.built, {'face'})                        # an explicit built wins
        self.assertEqual(B.BlenderBackend(worker=None, template={'kind': 'mh', 'char': 'x'}).built,
                         {'face', 'eyes', 'skin'})
        self.assertEqual(B.BlenderBackend(worker=None, template=dict(STUB), built=('face', 'skin')).built,
                         {'face', 'skin'})
        self.assertEqual(B.BlenderBackend(worker=None).built, {'face'})


@unittest.skipUnless(data_ok(), DATA_WHY)
class Topo(unittest.TestCase):
    def test_topo_sends_no_skin_and_refuses_skin_calls(self):
        w = FakeWorker()
        s, b = new_server(worker=w, built=None)                    # the topo template: face only
        self.assertEqual(b.built, {'face'})
        d = Driver(s)
        before = snapshot(s)
        r = d.one('skin.set_texture', index=17)
        self.assertIn('the skin part is not built yet on this template', err(r) or '')
        self.assertEqual(snapshot(s), before)
        self.assertNotIn('skin', b.specs())
        self.assertEqual(b.find('skin', 'stubble'), [])
        self.assertIsNone(b.catalogue('skin'))
        b.materialize()
        op, kw, sizes = last_materialize(w)
        self.assertEqual([x['part'] for x in kw['specs']], ['face', 'env', 'camera'])
        self.assertNotIn('tints', kw)                               # the face-only call is as before
        self.assertEqual((kw['blob_of'], sizes), ({}, []))         # no face part in the document: no blob
        with_face(s)
        b.materialize()
        op, kw, sizes = last_materialize(w)
        self.assertNotIn('tints', kw)
        self.assertEqual((kw['blob_of'], len(sizes)), ({'face': 0}, 1))
        r = d.one('eyes.set_iris_pattern', pattern='own')
        self.assertIn('eyes.set_iris_pattern: not built on this template (not built yet', err(r) or '')   # P5 Q10
        self.assertNotIn('skin', err(r))                            # R-P1-4: the text no longer names skin


@unittest.skipUnless(data_ok() and SKIN_OK, SKIN_WHY)
class Materialize(unittest.TestCase):
    def test_spec_keys_and_wire(self):
        w = FakeWorker()
        s, b = stub_server(w)
        self.assertEqual(b.built, {'face', 'skin'})
        d = Driver(s)
        out, end = d.cell([('skin.set_texture', {'index': 17}), ('skin.set_tone', {'tone': 'T2_medium'})])
        self.assertTrue(all(err(r) is None for r in out), out)
        b.materialize()
        op, kw, sizes = last_materialize(w)
        order = [(x['part'], x) for x in kw['specs']]
        self.assertEqual([p for p, _ in order], [p for p in C.PARTS if p in ('face', 'skin', 'env', 'camera')])
        sk = dict(order)['skin']
        want = SKS.build_spec(s.doc.slots, None, b.skin_lib(), [], b.skin_regions)
        self.assertEqual({k: v for k, v in sk.items() if k not in W.SPEC_META}, want)
        self.assertEqual((sk['index'], sk['tone'], sk['tints'], sk['regions']), (17, 'T2_medium', [], None))
        self.assertEqual(sk['up']['face'], dict(order)['face']['key'])
        self.assertEqual({u: sk['up'][u] for u in ('hair', 'brows', 'beard', 'top')},
                         {u: C.ABSENT for u in ('hair', 'brows', 'beard', 'top')})    # Q9: not sent = ABSENT
        self.assertEqual(kw['tints'], [])
        self.assertEqual((kw['blob_of'], sizes), ({}, []))         # no face part yet: no blob
        self.assertIsNone(W.spec_problems(order, C.PartCache()))   # the worker's own checks pass
        dg = b.digests()
        self.assertEqual(dg['spec_keys']['skin'], sk['key'])
        self.assertIn('tint_attrs', dg)
        self.assertIn('mask_source', dg)
        b.materialize()                                             # the same document: the same keys
        self.assertEqual(last_materialize(w)[1]['specs'], kw['specs'])

    def test_tint_records_travel_beside_the_spec(self):
        w = FakeWorker()
        s, b = stub_server(w)
        d = Driver(s)
        d.cell([('skin.set_texture', {'index': 3}), ('skin.set_tone', {'tone': 'T1_light'})])
        with_face(s)                                                # the tint blobs come after the face's rest
        rec = scalp_record()
        b.part_states['hair'] = {'tint': rec}
        b.materialize()
        op, kw, sizes = last_materialize(w)
        sk = [x for x in kw['specs'] if x['part'] == 'skin'][0]
        self.assertEqual(sk['tints'], [{'slot': 'scalp', 'part_key': HEX, 'digest': rec.digest()}])
        self.assertEqual(len(kw['tints']), 1)
        self.assertEqual(sorted(kw['blob_of']), ['face', 'tint:scalp:part_share', 'tint:scalp:spec_w', 'tint:scalp:w'])
        self.assertEqual(sorted(kw['blob_of'].values()), [0, 1, 2, 3])
        self.assertEqual(sizes[1:], [64 * 4] * 3)
        blobs = [b'\0' * sizes[0]] + [x.astype('<f4').tobytes() for x in (rec.w, rec.part_share, rec.spec_w)]
        got = SKS.tint_unwire(sk['tints'], kw['tints'], blobs, kw['blob_of'], nv=64)
        self.assertEqual([r.digest() for r in got], [rec.digest()])
        b.part_states.clear()                                       # removed = never had: tints [] again
        b.materialize()
        self.assertEqual([x for x in last_materialize(w)[1]['specs'] if x['part'] == 'skin'][0]['tints'], [])

    def test_no_skin_source_is_refused(self):
        w = FakeWorker()
        s, b = stub_server(w)
        with self.assertRaises(S.Refused) as cm:
            b.materialize()
        self.assertIn('no skin is set', str(cm.exception))
        self.assertFalse([c for c in w.calls if c[0] == 'materialize'])

    def test_head_record_is_the_default(self):
        w = FakeWorker()
        s, b = stub_server(w)
        b.head_skin = lambda: {'index': 5, 'tone': 'T3_tan'}        # Q16: a loaded head's record
        b.materialize()
        sk = [x for x in last_materialize(w)[1]['specs'] if x['part'] == 'skin'][0]
        self.assertEqual((sk['index'], sk['tone']), (5, 'T3_tan'))
        Driver(s).one('skin.set_tone', tone='T1_light')            # set_tone alone keeps the head's index
        b.materialize()
        sk = [x for x in last_materialize(w)[1]['specs'] if x['part'] == 'skin'][0]
        self.assertEqual((sk['index'], sk['tone']), (5, 'T1_light'))
        b.head_skin = lambda: ['not', 'a', 'mapping']
        r = Driver(s).one('skin.set_tone', tone='T2_medium')
        self.assertIn("skin.set_tone: the head record's skin must be a mapping", err(r) or '')

        def unreadable():
            raise B.FL.FaceLibraryError('the stored state changed')
        b.head_skin = unreadable
        r = Driver(s).one('skin.set_tone', tone='T2_medium')
        self.assertIn("the loaded face's record could not be read for its skin (ref d", err(r) or '')
        self.assertNotIn('stored state changed', err(r))           # the detail goes to the log only

    def test_head_skin_reads_the_loaded_faces_record(self):
        """Review NIT 5: head_skin()'s own path: the live face's source -> the authority's face_of(source).state's
        skin, used as the default by materialize (no library state carries skin today: a stand-in state does)."""
        class WithSkin:
            def __init__(self, f, skin):
                self._f, self.state = f, dict(f.state, skin=skin)

            def __getattr__(self, k):
                return getattr(self._f, k)

        class Authority:
            def __init__(self, real, skin):
                self._real, self._skin, self.asked = real, skin, []

            def face_of(self, source):
                self.asked.append(dict(source))
                return WithSkin(self._real.face_of(source), self._skin)

            def __getattr__(self, k):
                return getattr(self._real, k)
        w = FakeWorker()
        s, b = stub_server(w, mode='generator')
        self.assertIsNone(b.head_skin())                            # no live source yet
        b.load_face('L2_1048', library='identity_v1')
        b.update_face()
        b.face = Authority(b.face, {'index': 9, 'tone': 'T2_medium'})
        self.assertEqual(b.head_skin(), {'index': 9, 'tone': 'T2_medium'})
        self.assertEqual(b.face.asked[-1], dict(b.live.source))
        b.materialize()
        sk = [x for x in last_materialize(w)[1]['specs'] if x['part'] == 'skin'][0]
        self.assertEqual((sk['index'], sk['tone']), (9, 'T2_medium'))

    def test_a_loaded_face_without_skin_has_no_default(self):
        w = FakeWorker()
        s, b = stub_server(w, mode='generator')
        b.load_face('L2_1048', library='identity_v1')               # doc.load_face (generator only)
        b.update_face()
        self.assertEqual(b.live.source['id'], 'L2_1048')
        self.assertIsNone(b.head_skin())                            # identity_v1 states carry no skin (Q16 stop)
        with self.assertRaises(S.Refused) as cm:
            b.materialize()
        self.assertIn('no skin is set', str(cm.exception))


@unittest.skipUnless(data_ok() and SKIN_OK, SKIN_WHY)
class CallTime(unittest.TestCase):
    def test_missing_index_or_tone_waits_for_materialize(self):
        w = FakeWorker()
        s, b = stub_server(w)
        d = Driver(s)
        self.assertIsNone(err(d.one('skin.set_tone', tone='T4_deep')))
        with self.assertRaises(S.Refused) as cm:
            b.materialize()
        self.assertIn('no skin index', str(cm.exception))
        self.assertIsNone(err(d.one('skin.set_texture', index=152)))
        b.materialize()
        sk = [x for x in last_materialize(w)[1]['specs'] if x['part'] == 'skin'][0]
        self.assertEqual((sk['index'], sk['tone']), (152, 'T4_deep'))

    def test_redness_regions_at_call_time(self):
        table, sha = B.BlenderBackend(worker=None, built=('face', 'skin')).skin_regions()
        self.assertTrue(set(table) <= set(SKIN.REDNESS_REGIONS))
        for complete in (False, True):
            for region in SKIN.REDNESS_REGIONS:
                w = FakeWorker()
                s, b = stub_server(w)
                d = Driver(s)
                if complete:
                    d.cell([('skin.set_texture', {'index': 40}), ('skin.set_tone', {'tone': 'T2_medium'})])
                before = snapshot(s)
                r = d.one('skin.set_redness', region=region, share=0.3)
                with self.subTest(region=region, complete=complete):
                    if region in table:
                        self.assertIsNone(err(r))
                    else:                                       # refused when made, not at materialize
                        self.assertIn('has no UV boxes yet', err(r) or '')
                        self.assertEqual(snapshot(s), before)
                if complete and region in table:
                    b.materialize()
                    sk = [x for x in last_materialize(w)[1]['specs'] if x['part'] == 'skin'][0]
                    self.assertEqual((sk['regions'], sk['redness']), (sha, {region: 0.3}))

    def test_missing_library_is_the_void_cause(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get('CHARGEN_SESSION_BASE') or None) as tmp:
            w = FakeWorker()
            s, b = stub_server(w)
            b.skin_root = os.path.join(tmp, 'gone')                  # the library root is not reachable
            r = Driver(s).one('skin.set_texture', index=1)
            self.assertIn('not reachable on this server', err(r) or '')
            self.assertEqual([f['kind'] for f in b.infra_faults], ['skin_library_missing'])
            self.assertTrue(any(p.startswith('skin: LibraryMissing') for p in b.self_test()))
            self.assertIn('skin table is not available', err(Driver(s).one('find', kind='skin', query='')) or '')
            with self.assertRaises(S.Refused):
                b.catalogue('skin')

    def test_the_head_index_is_checked_when_made(self):
        """Review S3: with a head record {5, T3_tan}, set_tone('T1_light') is checked as the set (5, T1_light), not
        (0, T1_light): a library that refuses index 5 refuses the call when it is made."""
        class RefusesFive:
            def __init__(self, lib):
                self.lib = lib

            def get(self, index, tone):
                if index == 5:
                    raise B.skinlib.SkinLibError('stand-in: set 5 fails its checks')
                return self.lib.get(index, tone)

            def __getattr__(self, k):
                return getattr(self.lib, k)
        for head, refused in (({'index': 5, 'tone': 'T3_tan'}, True), ({'index': 6, 'tone': 'T3_tan'}, False)):
            s, b = stub_server()
            b._skinlib = RefusesFive(b.skin_lib())
            b.head_skin = lambda head=head: dict(head)
            before = snapshot(s)
            r = Driver(s).one('skin.set_tone', tone='T1_light')
            with self.subTest(head=head['index']):
                if refused:
                    self.assertIn('skin.set_tone: the skin library or a tint record could not be used for this skin',
                                  err(r) or '')
                    self.assertNotIn('stand-in', err(r))
                    self.assertEqual(snapshot(s), before)
                else:
                    self.assertIsNone(err(r))
                    self.assertEqual((b.skin_spec()['index'], b.skin_spec()['tone']), (6, 'T1_light'))

    def test_an_unreadable_side_table_is_an_infra_fault(self):
        """Review S2: CHARGEN_REDNESS_TABLE naming a missing file gave the agent "these arguments could not be used
        (FileNotFoundError)" and no infra fault. Now: fixed words with a ref, counted in infra_faults, in self_test."""
        import functools
        orig = B.skinlib.redness_table
        with tempfile.TemporaryDirectory(dir=os.environ.get('CHARGEN_SESSION_BASE') or None) as tmp:
            for path, kind, words in ((os.path.join(tmp, 'missing.json'), 'skin_library_unreadable',
                                       'a skin library file could not be read on this server'),
                                      (os.path.join(tmp, 'gone', 'side.json'), 'skin_library_missing',
                                       'the skin library is not reachable on this server')):
                B.skinlib.redness_table = functools.partial(orig, side_table=path)
                try:
                    s, b = stub_server()
                    before = snapshot(s)
                    r = Driver(s).one('skin.set_redness', region='nose', share=0.3)
                    with self.subTest(kind=kind):
                        self.assertIn(words, err(r) or '')
                        self.assertIn('not the agent', err(r))
                        self.assertNotIn('could not be used', err(r))
                        self.assertNotIn(tmp, err(r))                  # the path goes to the log only
                        self.assertEqual([f['kind'] for f in b.infra_faults], [kind])
                        self.assertEqual(snapshot(s), before)
                        self.assertEqual(s.internal_errors, [])
                        self.assertTrue([p for p in b.self_test() if p.startswith('skin: Library')])
                finally:
                    B.skinlib.redness_table = orig


@unittest.skipUnless(data_ok() and SKIN_OK, SKIN_WHY)
class Find(unittest.TestCase):
    def test_find_and_catalogue(self):
        s, b = stub_server()
        names = b.catalogue('skin')
        self.assertEqual(names, [SF.NAME.format(i) for i in range(SF.N_INDEX)])
        for q in ('', 'stubble', 'no stubble', 'high wrinkles', 'smooth', 'freckles', '17'):
            got = b.find('skin', q)
            self.assertEqual(len(got), 8)
            self.assertTrue(all(n in names for n, _ in got))
            self.assertEqual(got, SF.find(SF.load_table(B.SKIN_ROOT), q))
        r = Driver(s).one('find', kind='skin', query='stubble')     # through the proto's find
        self.assertIsNone(err(r))
        self.assertEqual(self.ids(r), [n for n, _ in b.find('skin', 'stubble')])
        self.assertEqual([p for p in b.self_test() if p.startswith('skin')], [])    # (the test authority's
        #                                                          unplaced_mix line is m0_common's, not skin's)

    @staticmethod
    def ids(r):
        return [x[0] for x in r['ok']]               # the proto's reply: {'ok': rows, 'v': version}


if __name__ == '__main__':
    unittest.main()
