"""Part B item 3: face.start_from on identity_v21 (the adoption's condition 6). WP1, 13 Nov
2026. Plain Python on the laptop with the real libraries and the pinned start table (D:).

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_start_v21_test.py

  Table        the pinned table opens (its sha256, rule fields and input pins); one pool, 'all', of the 1,199 faces,
               not refused
  Refusals     fail closed, each naming the pool: a missing table, a changed table under the old pin, a refused row, a
               missing pool, a malformed row, another input pin, another offset rule; the record's table sha256 not the
               pinned one; ruling Q4's mutant: the table's rest32_sha256 differs from the backend's bare start, so the
               pool is refused; the verified-pool key names the table (a pool verified under one table is checked again
               under another: review NOTE-2) (tamper copies on D:, CHARGEN_TEST_TMP)
  Backend      the bare start of the pool has the table's rest32_sha256; version
               e2_face_start_v21 with its placement and start blocks and no offset; e2lib's weights-only readers refuse
               the state; rest64 = Model.rest(W) + Dtr @ T_place is within float32 rounding of rest32; a delta keeps
               T_place; the pool W is the v2.1 mean, not the v1 cache's; the face record names the start (pool.ref())
  Server       new work's face.start_from writes {library identity_v21, table_sha256}; mix_region on a v2.1 start is
               refused (PlacedFaceRefusal) and fit_measured is served (placed edits change 1: T_place
               fixed, T-aware, the v2.1 prior; m1_placed_fit_test has its checks); a v1_starts authority writes the
               registered {} start, whose results carry "v1 (flag-only)" at v1's bytes; START_REFUSED
               and a missing table refuse start_from; the self test names a bad table; the digests' face record names
               the start and
               its table (loaded faces and v1 starts have no 'start' key), so a rebuild under a re-pinned table differs
               in its digests; the self test of an authority that refuses document starts
               (document_starts False, P26a's R3aFaceAuthority) opens no pool and reports its start_problems() lines,
               and a document-start authority's (no such attribute, or True) is byte-identical (fakes over the real one)
  Rebuild      a fresh process rebuilds 24 sequences (v2.1 starts, fits, deltas, resets, undo) to the live digests
  Builder      guard_numbers counts G1-G3 absolutely (one flipped triangle or one eye edge refuses, where
               MeshGuard.verdict(num, num) passes); pool_row refuses a pool on a G3 count; load_faces refuses
               another face count, a held-out face on disk or
               not held back; pool_row refuses a nearest preset under 0.25 and routes A/B apart by more than 1e-5 cm
               (review NOTE-1); the real builder reproduces the pinned table (all but 'code'); the pinned code
               sidecar names the table and its rows equal this tree's files (revised ruling (a): an edit to a CODE
               file fails here until the sidecar is re-made); a missing, changed or other-table sidecar is refused; and
               the table was built by this builder file with the reviewed mesh_guard_v21.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from m0_common import B, DG, Driver, data_ok  # noqa: E402  (BLAS env first)
import copy  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import io  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import unittest  # noqa: E402
from unittest import mock  # noqa: E402

import numpy as np  # noqa: E402

import scene_doc as SD  # noqa: E402
import server as S  # noqa: E402

FL = B.FL
LIB = 'identity_v21'
SPEC = FL.LIBRARIES[LIB]['start']
TABLE_DIR = os.environ.get(SPEC['env']) or SPEC['dir']
TABLE = os.path.join(TABLE_DIR, SPEC['table'][0])
POOL = FL.START_POOL
N_POOL = 1199
TEST_TMP_DEFAULT = '/data/chargen_data/agent_tmp/wp1/test_tmp'
_FA = {}


def table_ok():
    return data_ok() and os.path.isfile(TABLE) and os.path.isfile(os.path.join(FL.library_root(LIB), 'held_back.json'))


TABLE_WHY = (f'needs the MetaHuman library, the face-control data, the v2.1 library and its start table: '
             f'{B.MH_LIB}/face_model_presets.npz, {B.E2_OUT}/controls_anchored.npz, '
             f'{os.path.join(FL.library_root(LIB), "held_back.json")} or {TABLE} is missing (set $CHARGEN_MH_LIB, '
             f'$CHARGEN_E2_OUT, ${FL.LIBRARIES[LIB]["env"]} and ${SPEC["env"]}; build the table with '
             'scene_server/start_table_v21.py build)')


def d_dir(prefix):
    """A new 0700 folder under CHARGEN_TEST_TMP, which must be on D: (the table copies are MetaHuman-derived)."""
    base = os.path.realpath(os.environ.get('CHARGEN_TEST_TMP') or TEST_TMP_DEFAULT)
    if not base.startswith('/data/'):
        raise RuntimeError(f'CHARGEN_TEST_TMP must be a folder on D:, not {base}')
    os.makedirs(base, mode=0o700, exist_ok=True)
    return tempfile.mkdtemp(prefix=prefix, dir=base)


def fa21():
    """One default FaceAuthority (v2.1 starts) per test process."""
    if 'fa' not in _FA:
        _FA['fa'] = B.FaceAuthority()
    return _FA['fa']


def fresh(fa):
    """Forget the opened start tables, the verified pools and the evaluations."""
    fa.libs._starts.clear()
    fa._start_ok.clear()
    fa._cache.clear()


def server(fa, mode='agent'):
    b = B.BlenderBackend(worker=None, face=fa, mode=mode, template={'kind': 'topo', 'face': 'L2_1048',
                                                                      'id': 'topo:L2_1048'})
    s = S.Server(b, budget=24)
    b.bind(s)
    return s, b


class Starts:
    """A fake authority over the real one: document_starts as given (None: no such attribute), start_problems() as
    given (or raising), start_ref / start_pool / start_problems calls counted; everything else is the real one's."""

    def __init__(self, fa, flag, problems=(), raises=None):
        self.__dict__.update(_fa=fa, calls=[], _problems=list(problems), _raises=raises)
        if flag is not None:
            self.__dict__['document_starts'] = flag

    def __getattr__(self, name):
        return getattr(self.__dict__['_fa'], name)

    def start_ref(self):
        self.calls.append('start_ref')
        return self._fa.start_ref()

    def start_pool(self, st):
        self.calls.append('start_pool')
        return self._fa.start_pool(st)

    def start_problems(self):
        self.calls.append('start_problems')
        if self._raises is not None:
            raise self._raises
        return list(self._problems)


def start_fs(**kw):
    ref = fa21().start_ref()
    return dict({'load': None, 'start': dict(ref), 'fit': None, 'mix': {}, 'sum': {}}, **kw)


def table_doc():
    with open(TABLE) as f:
        return json.load(f)


class TableCopy:
    """A tampered copy of the pinned table in a D: folder, served through CHARGEN_START_V21 with its own sha256 as the
    pin (repin=True) or under the real pin (repin=False)."""

    def __init__(self, case, doc=None, raw=None, repin=True):
        self.d = d_dir('m1start-')
        case.addCleanup(shutil.rmtree, self.d, True)
        p = os.path.join(self.d, SPEC['table'][0])
        if raw is not None:
            data = raw
        elif doc is not None:
            data = (json.dumps(doc, sort_keys=True, indent=1) + '\n').encode()
        else:
            data = b''                                          # no table file at all
        if data:
            with open(p, 'wb') as f:
                f.write(data)
        pin = hashlib.sha256(data).hexdigest() if repin and data else SPEC['table'][1]
        self.patches = [mock.patch.dict(os.environ, {SPEC['env']: self.d}),
                        mock.patch.dict(SPEC, {'table': (SPEC['table'][0], pin)})]

    def __enter__(self):
        for p in self.patches:
            p.start()
        return self

    def __exit__(self, *a):
        for p in reversed(self.patches):
            p.stop()


@unittest.skipUnless(table_ok(), TABLE_WHY)
class Table(unittest.TestCase):
    def test_the_pinned_table_opens_with_one_pool(self):
        tab = FL.Libraries().start_table(LIB)
        self.assertEqual(tab.sha256, SPEC['table'][1])
        doc = tab.doc
        self.assertEqual((doc['version'], doc['offset'], doc['rule']), ('e2_face_start_v21', 'zero', 'start_v21_pool_mean'))
        self.assertEqual(doc['faces']['n'], N_POOL)
        self.assertEqual(doc['faces']['held_back_absent'], ['L2_0865'])
        self.assertEqual(sorted(doc['pools']), [POOL])
        row = doc['pools'][POOL]
        self.assertNotIn('refused', row)
        self.assertEqual(row['n'], N_POOL)
        self.assertEqual(row['ids_sha256'], doc['faces']['ids_sha256'])
        self.assertNotIn('L2_0865', row['ids'])
        self.assertEqual(len(row['groups_placed']), 14)
        c = row['checks']
        self.assertEqual((c['G1_edges_under_0.25x'], c['G3_eye_edges_under_0.5x'], c['G3_tris_flipped']), (0, 0, 0))
        self.assertLessEqual(c['G2_blink_pred'], 14.85)
        self.assertGreaterEqual(c['near_preset_distance'], 0.25)
        self.assertLessEqual(c['route_A_vs_B_max_abs_cm'], 1e-5)
        self.assertEqual((c['v1_guards'], c['head_geometry_problems']), ('pass', []))


@unittest.skipUnless(table_ok(), TABLE_WHY)
class Refusals(unittest.TestCase):
    def table_refused(self, tc, *want):
        with tc, self.assertRaises(FL.FaceLibraryError) as cm:
            FL.Libraries().start_table(LIB).pool()
        for w in want:
            self.assertIn(w, str(cm.exception))
        return str(cm.exception)

    def test_missing_and_changed_tables(self):
        self.table_refused(TableCopy(self), 'start table start_table_v21.json is missing')
        with open(TABLE, 'rb') as f:
            raw = f.read().replace(b'"n": 1199', b'"n": 1198', 1)
        self.table_refused(TableCopy(self, raw=raw, repin=False), 'has sha256',
                           f'not the pinned {SPEC["table"][1][:16]}')

    def test_refused_missing_and_malformed_rows(self):
        doc = table_doc()                       # a refused row that still carries every number: never served
        doc['pools'][POOL]['refused'] = 'G3: 1 flipped triangles'
        self.table_refused(TableCopy(self, doc), f'pool {POOL} of identity_v21 is refused in the start table: G3')
        doc = table_doc()
        del doc['pools'][POOL]
        self.table_refused(TableCopy(self, doc), f'pool {POOL} of identity_v21 is not in the start table')
        for k, v in (('W_mean', None), ('delta_cm', None), ('ids', None), ('n', 1), ('rest32_sha256', 'x')):
            doc = table_doc()
            row = doc['pools'][POOL]
            if k == 'W_mean':
                row['W_mean'][3][4] += 1e-12                    # its digest no longer matches
            elif k == 'delta_cm':
                g = row['groups_placed'][0]
                row['delta_cm'][g][1] += 1e-9                   # the T_place digest no longer matches
            elif k == 'ids':
                row['ids'] = row['ids'][:-1] + ['L2_0865']
            else:
                row[k] = v
            self.table_refused(TableCopy(self, doc), f'pool {POOL}', 'row is malformed')

    def test_rule_and_input_pins(self):
        for k, v, want in (('offset', 'pool_mean', "offset is 'pool_mean'"),
                           ('version', 'e2_face_edit_v1', "version is 'e2_face_edit_v1'")):
            doc = table_doc()
            doc[k] = v
            self.table_refused(TableCopy(self, doc), want)
        for k in ('held_back', 'placement_table', 'offset_basis', 'presets'):
            doc = table_doc()
            doc['inputs'][k] = '0' * 64
            self.table_refused(TableCopy(self, doc), f'built with another {k}')
        doc = table_doc()
        doc['faces']['n'] = 1200
        self.table_refused(TableCopy(self, doc), 'built from 1200 faces')

    def test_a_record_with_another_table_is_refused(self):
        fa = fa21()
        fresh(fa)
        fs = start_fs()
        fs['start']['table_sha256'] = '1' * 64
        with self.assertRaises(FL.FaceLibraryError) as cm:
            fa.evaluate(fs)
        self.assertIn(f'the start names table 1111111111111111, not the pinned {SPEC["table"][1][:16]}',
                      str(cm.exception))
        with self.assertRaises(FL.FaceLibraryError):
            fa.evaluate(dict(start_fs(), start={'library': LIB}))

    def test_q4_the_tables_rest_sha_mismatch_refuses_the_pool(self):
        """Ruling Q4's mutant: the table's rest32_sha256 is not the backend's bare start, so the pool is refused (the
        run-time tie to the face whose G1-G3 the builder checked)."""
        fa = fa21()
        doc = table_doc()
        doc['pools'][POOL]['rest32_sha256'] = hashlib.sha256(b'another face').hexdigest()
        tc = TableCopy(self, doc)
        with tc:
            fresh(fa)
            ref = fa.start_ref()
            with self.assertRaises(FL.FaceLibraryError) as cm:
                fa.evaluate({'load': None, 'start': dict(ref), 'fit': None, 'mix': {}, 'sum': {}})
            self.assertIn(f'pool {POOL} of identity_v21: the bare start\'s rest', str(cm.exception))
            self.assertIn('is not the start table\'s', str(cm.exception))
            with self.assertRaises(FL.FaceLibraryError):           # an edited start too
                fa.evaluate({'load': None, 'start': dict(ref), 'fit': None, 'mix': {},
                             'sum': {'face.adjust_nose_width': 1.0}})
            s, b = server(fa)
            self.assertTrue([p for p in b.self_test() if 'face start' in p and f'pool {POOL}' in p])
        fresh(fa)

    def test_q4_a_pool_verified_under_one_table_is_checked_again_under_another(self):
        """Review NOTE-2: the verified-pool key is (table sha256, pool), so a table re-pinned in the same process has
        each pool's bare rest checked again: one whose rest32_sha256 is wrong is refused although the pool name
        passed under the old table."""
        fa = fa21()
        fresh(fa)
        fa.evaluate(start_fs())                            # the pool verified under the pinned table
        self.assertIn((SPEC['table'][1], POOL), fa._start_ok)
        doc = table_doc()
        doc['pools'][POOL]['rest32_sha256'] = hashlib.sha256(b'another face').hexdigest()
        with TableCopy(self, doc):
            fa.libs._starts.clear()                                  # the re-pinned table; _start_ok is kept
            fa._cache.clear()
            with self.assertRaises(FL.FaceLibraryError) as cm:
                fa.evaluate({'load': None, 'start': dict(fa.start_ref()), 'fit': None, 'mix': {},
                             'sum': {}})
            self.assertIn(f'pool {POOL} of identity_v21: the bare start\'s rest', str(cm.exception))
        fresh(fa)


@unittest.skipUnless(table_ok(), TABLE_WHY)
class Backend(unittest.TestCase):
    def test_bare_starts_are_the_tables_faces(self):
        import e2lib as E
        fa = fa21()
        fresh(fa)
        doc = table_doc()
        M = fa.model
        name = POOL
        row = doc['pools'][name]
        ev = fa.evaluate(start_fs())
        self.assertEqual(ev.key, row['rest32_sha256'])
        self.assertEqual(ev.version, 'e2_face_start_v21')
        self.assertEqual(ev.flags, (FL.V21_INTERIM_FLAG,))        # C12's interim rule
        self.assertEqual(ev.record()['library'], LIB)
        self.assertIsNone(ev.source)
        st = ev.state
        self.assertNotIn('offset', st)
        self.assertEqual(st['placement']['rule'], 'start_v21_pool_mean')
        self.assertEqual(st['placement']['groups_placed'], row['groups_placed'])
        self.assertEqual(st['placement']['delta_cm'], row['delta_cm'])
        self.assertEqual(st['start'], {'library': LIB, 'pool': POOL, 'n': row['n'], 'ids_sha256': row['ids_sha256'],
                                       'table_sha256': SPEC['table'][1]})
        self.assertEqual(ev.start, st['start'])
        self.assertEqual(ev.record()['start'], st['start'])           # review SHOULD-1
        T = FL.t_place_of(st)
        self.assertTrue(np.array_equal(ev.t_place, T))
        self.assertEqual(DG.array_digest(ev.t_place), row['t_place_digest'])
        self.assertEqual(st['t_place_sha256'], row['t_place_digest'])
        self.assertGreater(float(np.abs(T).max()), 0.02)             # T_place is there (>= 0.25 mm)
        for reader in (lambda: E.load_face_weights(M, st), lambda: E.check_weights_only(st)):
            with self.assertRaises(E.PlacedStateError):
                reader()
        r64 = fa.rest64(ev)
        self.assertLessEqual(float(np.abs(r64 - ev.rest.astype(np.float64)).max()), 1e-5)
        self.assertGreater(float(np.abs(r64 - M.rest(ev.W)).max()), 0.02)   # rest64 adds Dtr @ T_place
        self.assertEqual(DG.array_digest(np.array(row['W_mean'])), row['W_mean_digest'])

    def test_a_delta_keeps_t_place(self):
        fa = fa21()
        bare = fa.evaluate(start_fs())
        ed = fa.evaluate(start_fs(sum={'face.adjust_eye_height': 1.25, 'face.adjust_nose_width': -0.8}))
        self.assertNotEqual(ed.key, bare.key)
        self.assertTrue(np.array_equal(ed.t_place, bare.t_place))
        self.assertEqual(ed.version, 'e2_face_start_v21')
        self.assertEqual(ed.state['placement'], bare.state['placement'])
        self.assertLessEqual(float(np.abs(fa.rest64(ed) - ed.rest.astype(np.float64)).max()), 1e-5)

    def test_the_mean_is_over_the_v21_faces(self):
        """Not the v1 cache's mean (1,200 faces, L2_0865 in): the pool differs from it."""
        fa = fa21()
        doc = table_doc()
        W1 = fa.start_mean()
        self.assertGreater(float(np.abs(np.array(doc['pools'][POOL]['W_mean']) - W1).max()), 1e-4)
        self.assertEqual(doc['pools'][POOL]['n'], N_POOL)


@unittest.skipUnless(table_ok(), TABLE_WHY)
class ServerPath(unittest.TestCase):
    def test_self_test_branches_on_document_starts(self):
        """P26a part 2 (R3aFaceAuthority refuses document starts): document_starts False skips the start table's
        pool and adds start_problems()'s lines (an exception in it is a problem line too); a document-start authority,
        with no such attribute or True, opens the start pool and prints the same bytes as the real authority."""
        def self_test(face):
            try:
                return server(face)[1].self_test()
            except Exception as e:                                     # noqa: BLE001  (fail, never error)
                self.fail(f'self_test raised {type(e).__name__}: {str(e)[:200]}')
        fa = fa21()
        fresh(fa)
        base = self_test(fa)
        self.assertEqual(base, [])
        for flag in (None, True):
            fake = Starts(fa, flag, problems=['never asked'])
            fresh(fa)
            out = self_test(fake)
            self.assertEqual(json.dumps(out), json.dumps(base), flag)
            self.assertEqual(fake.calls, ['start_ref', 'start_pool'], flag)
            self.assertEqual('document_starts' in fake.__dict__, flag is not None)
        line = 'face start: R3a: the start check failed for the test'
        for problems, raises, want in (([line], None, [line]), ([], None, []), ([line, line + ' 2'], None,
                                                                                  [line, line + ' 2']),
                                       ([], ValueError('no sampler for the test'),
                                        ['face start: ValueError: no sampler for the test'])):
            fake = Starts(fa, False, problems=problems, raises=raises)
            fresh(fa)
            out = self_test(fake)
            self.assertEqual(out, base + want, problems)
            self.assertEqual(fake.calls, ['start_problems'])              # no start_ref, no pool opened
        fresh(fa)

    def test_new_work_writes_the_v21_start_refuses_mix_and_serves_fit(self):
        import m0_face_test as F
        fa = fa21()
        s, b = server(fa)
        self.assertEqual(b.self_test(), [])
        d = Driver(s)
        out, _ = d.cell([('face.start_from', {})])
        self.assertNotIn('error', out[0])
        fs = fa.canonical(s.doc, b.gen)
        self.assertEqual(fs['start'], {'library': LIB, 'table_sha256': SPEC['table'][1]})
        self.assertEqual(b.live.key, table_doc()['pools'][POOL]['rest32_sha256'])
        key = s.doc.key()
        r = d.one('face.mix_region', region='nose', preset=fa.presets()[0], share=0.3)
        self.assertEqual(r.get('error'), B.mix_refusal_text())
        self.assertEqual(s.doc.key(), key)
        r = d.one('face.fit_measured', **F.fit_args(random.Random(7)))
        self.assertNotIn('error', r)                                       # placed edits change 1
        self.assertEqual(b.live.version, 'e2_face_start_v21')
        self.assertTrue(np.array_equal(b.live.t_place, fa.libs.start_table(LIB).pool().t_place))
        self.assertIn('fit_prior', b.live.state)
        r = d.one('face.adjust_nose_width', delta_mm=1.0)
        self.assertNotIn('error', r)
        self.assertEqual(b.live.version, 'e2_face_start_v21')
        self.assertIn('cg.face.start_from()', s.export_text())

    def test_v1_starts_are_the_registered_v1_face_and_flagged(self):
        fa1 = B.FaceAuthority(v1_starts=True)
        s, b = server(fa1)
        d = Driver(s)
        d.cell([('face.start_from', {})])
        fs = fa1.canonical(s.doc, b.gen)
        self.assertEqual(fs['start'], {})
        ev = b.live
        self.assertEqual(ev.flags, (FL.V1_FLAG,))
        self.assertIsNone(ev.t_place)
        self.assertEqual(ev.version, 'e2_face_edit_v1')
        _, Wx = fa1.model.face_dict(fa1.start_mean(), 'x')
        self.assertEqual(ev.W.tobytes(), Wx.tobytes())
        self.assertEqual(ev.record()['flags'], [FL.V1_FLAG])
        fa = fa21()                                             # the default authority evaluates the registered form
        ev2 = fa.evaluate({'load': None, 'start': {}, 'fit': None, 'mix': {}, 'sum': {}})
        self.assertEqual((ev2.key, ev2.flags), (ev.key, (FL.V1_FLAG,)))
        with self.assertRaises(FL.FaceLibraryError):
            fa.evaluate({'load': None, 'start': {'pool': 'x'}, 'fit': None, 'mix': {},
                         'sum': {}})

    def test_the_face_record_names_the_start_and_its_table(self):
        """Review SHOULD-1: digests and shot records name a v2.1 start's pool and table; the records of a loaded face
        and of a v1 start have no 'start' key (unchanged); the same export rebuilt under a re-pinned table reaches the
        same rest but other digests, so a digest compare fails closed."""
        fa = fa21()
        fresh(fa)
        s, b = server(fa)
        d = Driver(s)
        d.cell([('face.start_from', {})])
        d.one('face.adjust_nose_width', delta_mm=0.5)
        live = b.digests()
        row = table_doc()['pools'][POOL]
        self.assertEqual(live['face']['start'], {'library': LIB, 'pool': POOL, 'n': row['n'],
                                                 'ids_sha256': row['ids_sha256'], 'table_sha256': SPEC['table'][1]})
        self.assertEqual(b.rebuild(s.export_text())['digests'], live)
        ld = fa.evaluate({'load': dict(fa.load(LIB, 'L2_0078').ref), 'start': None, 'fit': None, 'mix': {}, 'sum': {}})
        v1 = fa.evaluate({'load': None, 'start': {}, 'fit': None, 'mix': {}, 'sum': {}})
        for ev, lib in ((ld, LIB), (v1, 'identity_v1')):
            self.assertNotIn('start', ev.record())
            self.assertEqual(sorted(ev.record()), ['flags', 'library', 'source', 't_place', 'version'])
            self.assertEqual(ev.record()['library'], lib)                      # R2 ruling (j): every face
        doc = table_doc()
        doc['what'] = doc['what'] + ' (a re-pin with the same pools)'
        pin0 = SPEC['table'][1]
        with TableCopy(self, doc):
            fresh(fa)
            b2 = B.BlenderBackend(worker=None, face=fa, template={'kind': 'topo', 'face': 'L2_1048',
                                                                  'id': 'topo:L2_1048'})
            rb = b2.rebuild(s.export_text())
            self.assertNotIn('error', rb)
            self.assertEqual(rb['digests']['face_rest32'], live['face_rest32'])     # the same face ...
            self.assertNotEqual(rb['digests'], live)                                # ... but not the same record
            self.assertEqual(rb['digests']['face']['start']['table_sha256'], SPEC['table'][1])    # the copy's pin
            self.assertNotEqual(SPEC['table'][1], pin0)
        fresh(fa)

    def test_start_refused_without_a_start_table(self):
        fa = fa21()
        with mock.patch.dict(FL.START_REFUSED, {LIB: 'face.start_from on identity_v21 is refused for the test'}):
            fresh(fa)
            s, b = server(fa)
            d = Driver(s)
            r = d.one('face.start_from')
            self.assertIn('face.start_from on identity_v21 is refused for the test', r.get('error', ''))
            self.assertIsNone(s.doc.face_start)
            self.assertTrue([p for p in b.self_test() if 'refused for the test' in p])
        with TableCopy(self):
            fresh(fa)
            s, b = server(fa)
            r = Driver(s).one('face.start_from')
            self.assertIn('the start table start_table_v21.json is missing', r.get('error', ''))
        fresh(fa)


REBUILD_CHILD = r'''
import json, os, sys
sys.path.insert(0, sys.argv[1])
import m0_common as M
B = M.B
fa = B.FaceAuthority()
res = []
for q in json.load(open(sys.argv[2])):
    fa._cache.clear()
    b = B.BlenderBackend(worker=None, face=fa, template={'kind': 'topo', 'face': 'L2_1048', 'id': 'topo:L2_1048'})
    n0 = fa.n_eval
    rb = b.rebuild(q)
    res.append({'rebuild': json.loads(json.dumps(rb, default=str)), 'evaluated': fa.n_eval - n0})
with open(sys.argv[3], 'w') as f:
    json.dump({'pid': os.getpid(), 'pins': B.pin_problems(), 'results': res}, f)
'''


@unittest.skipUnless(table_ok(), TABLE_WHY)
class Rebuild(unittest.TestCase):
    def test_a_fresh_process_rebuilds_v21_starts(self):
        from m0_face_test import random_cells
        fa = fa21()
        rng = random.Random(20261113)
        seqs = []
        for k in range(24):
            s, b = server(fa)
            d = Driver(s)
            for c in random_cells(rng, fa, n_cells=4):
                c = [(n, kw) for n, kw in c if n != 'face.mix_region']
                if c:
                    d.cell(c)
            b.update_face()
            if b.live is not None:
                self.assertEqual(b.live.version, 'e2_face_start_v21')
            seqs.append((s.export_text(), b.digests()))
        d = d_dir('m1startrb-')
        self.addCleanup(shutil.rmtree, d, True)
        inp, outp = os.path.join(d, 'in.json'), os.path.join(d, 'out.json')
        with open(inp, 'w') as f:
            json.dump([t for t, _ in seqs], f)
        r = subprocess.run([sys.executable, '-I', '-B', '-c', REBUILD_CHILD, os.path.dirname(os.path.abspath(__file__)),
                            inp, outp], capture_output=True, text=True, timeout=900, env=dict(os.environ))
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])
        with open(outp) as f:
            out = json.load(f)
        self.assertEqual(out['pins'], [])
        self.assertNotEqual(out['pid'], os.getpid())
        n = 0
        for k, ((_, live), c) in enumerate(zip(seqs, out['results'])):
            self.assertNotIn('error', c['rebuild'], k)
            self.assertEqual(c['rebuild']['digests'], live, k)
            if live['face'] is not None:
                n += 1
                self.assertEqual(live['face']['version'], 'e2_face_start_v21', k)
                self.assertGreaterEqual(c['evaluated'], 1, k)
        self.assertGreaterEqual(n, 12)
        self.assertGreaterEqual(len({live['face_rest32'] for _, live in seqs if live['face'] is not None}), 12)


@unittest.skipUnless(table_ok(), TABLE_WHY)
class Builder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import start_table_v21 as ST
        cls.ST = ST

    def test_guard_numbers_are_absolute_counts(self):
        import mesh_guard_v21 as MG
        ok = {'edges_under_0.25x_preset_min': 0, 'blink_pred': 3.0, 'eye_edges_under_0.5x': 0,
              'tris_flipped_vs_presets': 0}
        self.assertEqual(self.ST.guard_numbers(ok), '')
        for k, v, want in (('tris_flipped_vs_presets', 1, 'G3: 1 flipped'), ('eye_edges_under_0.5x', 1, 'G3: 1 eye'),
                           ('edges_under_0.25x_preset_min', 1, 'G1'), ('blink_pred', 14.86, 'G2')):
            num = dict(ok, **{k: v})
            self.assertIn(want, self.ST.guard_numbers(num))
            if k in ('tris_flipped_vs_presets', 'eye_edges_under_0.5x'):     # what condition 6.3 rules out
                self.assertEqual(MG.MeshGuard.verdict(None, num, num), '')

    def test_pool_row_refuses_on_a_g3_count(self):
        ST = self.ST
        fa = fa21()
        lib = fa.libs.library(LIB)
        presets, table, blocks = lib.verifier()
        import identity_spec as IS
        import mesh_guard_v21 as MG
        V2 = FL._v2()
        S2 = V2.Sampler2(presets, lib.basis()['presets'], table)
        G = MG.MeshGuard(fa.libs.root('identity_v1'), ST.EVAL_DIR)
        faces = []
        for fid in ('L2_0001', 'L2_0002', 'L2_0003'):
            lf = fa.load(LIB, fid)
            faces.append({'id': fid, 'W': np.asarray(fa.library_weights(lf), np.float64),
                          'placed': list(lf.placement['groups_placed']), 'delta': lf.placement['delta_cm']})
        gkeys = sorted({g for f in faces for g in f['placed']}, key=FL.group_patches)
        ctx = (fa.model, V2, IS, MG, G, S2, blocks, presets, gkeys)
        P = faces
        row = ST.pool_row(fa, ctx, P)
        self.assertNotIn('refused', row)
        real = G.measure
        for k in ('tris_flipped_vs_presets', 'eye_edges_under_0.5x'):
            with mock.patch.object(G, 'measure', lambda R, k=k: dict(real(R), **{k: 1})):
                row = ST.pool_row(fa, ctx, P)
            self.assertIn('G3: 1', row.get('refused', ''), k)
            self.assertNotIn('W_mean', row)

    def test_load_faces_refuses_another_count_and_the_held_out_face(self):
        """Review NOTE-1: the 1,199 / L2_0865 guard, by behaviour (it raises before any face is loaded)."""
        ST = self.ST
        fa = fa21()
        lib = fa.libs.library(LIB)
        with mock.patch.object(ST, 'N_FACES', 1200), self.assertRaises(ST.StartTableError) as cm:
            ST.load_faces(fa, lib)
        self.assertIn('1199 L2 faces, not 1200 with L2_0865 held back and absent', str(cm.exception))
        with mock.patch.object(ST, 'HELD_OUT', ('L2_0001',)), self.assertRaises(ST.StartTableError) as cm:
            ST.load_faces(fa, lib)                          # a held-out id that is on disk
        self.assertIn('not 1199 with L2_0001 held back and absent', str(cm.exception))
        with mock.patch.object(lib, 'held', {}), self.assertRaises(ST.StartTableError) as cm:
            ST.load_faces(fa, lib)                          # L2_0865 absent but not held back
        self.assertIn('with L2_0865 held back and absent', str(cm.exception))

    def test_pool_row_refuses_a_near_preset_and_split_routes(self):
        """Review NOTE-1: the nearest-preset floor and the route A/B tolerance, by behaviour (mocked failures)."""
        ST = self.ST
        fa = fa21()
        lib = fa.libs.library(LIB)
        presets, table, blocks = lib.verifier()
        import identity_spec as IS
        import mesh_guard_v21 as MG
        V2 = FL._v2()
        S2 = V2.Sampler2(presets, lib.basis()['presets'], table)
        G = MG.MeshGuard(fa.libs.root('identity_v1'), ST.EVAL_DIR)
        faces = []
        for fid in ('L2_0001', 'L2_0002', 'L2_0003'):
            lf = fa.load(LIB, fid)
            faces.append({'id': fid, 'W': np.asarray(fa.library_weights(lf), np.float64),
                          'placed': list(lf.placement['groups_placed']), 'delta': lf.placement['delta_cm']})
        gkeys = sorted({g for f in faces for g in f['placed']}, key=FL.group_patches)
        ctx = (fa.model, V2, IS, MG, G, S2, blocks, presets, gkeys)
        P = faces
        self.assertNotIn('refused', ST.pool_row(fa, ctx, P))
        real_near = IS.nearest_preset
        with mock.patch.object(IS, 'nearest_preset', lambda c, p, sc: (0.2, real_near(c, p, sc)[1])):
            row = ST.pool_row(fa, ctx, P)
        self.assertIn('at 0.2 < 0.25', row.get('refused', ''))
        self.assertNotIn('W_mean', row)
        real_t = ST.t_place
        with mock.patch.object(ST, 't_place', lambda g, dm: real_t(g, dm) + 2e-5 * (np.arange(22) != 19)[:, None]):
            row = ST.pool_row(fa, ctx, P)             # route B moved 2e-5 cm off route A
        self.assertIn('routes A and B differ by', row.get('refused', ''))
        self.assertNotIn('W_mean', row)

    def test_the_builder_reproduces_the_pinned_table(self):
        new = self.ST.build()
        old = table_doc()
        diff = sorted(k for k in set(old) | set(new) if k != 'code' and old.get(k) != new.get(k))
        self.assertEqual(diff, [])
        self.assertEqual(json.loads(self.ST.dumps(new))['pools'], old['pools'])

    def test_the_code_sidecar_names_this_trees_code(self):
        """The revised ruling (a): the pinned sidecar's rows equal this tree's CODE files, so a backend (or builder,
        digest, mesh_guard, ...) edit fails m1_run until `sidecar` re-checks the table and the new sidecar is pinned."""
        doc = FL.code_sidecar(LIB, 'start')
        self.assertEqual((doc['artefact'], doc['artefact_sha256']), SPEC['table'])
        self.assertEqual(doc['code'], self.ST.code_rows())
        for rel in ('scene_server/backend.py', 'scene_server/digest.py', 'scene_server/start_table_v21.py',
                    'mh_trial/scale/mesh_guard_v21.py'):
            self.assertIn(rel, doc['code'])
        self.assertEqual(doc['code']['mh_trial/scale/mesh_guard_v21.py'], self.ST.MESH_GUARD_SHA256)
        self.assertEqual(FL.file_sha256(os.path.join(self.ST.ROOT, 'mh_trial/scale/mesh_guard_v21.py')),
                         self.ST.MESH_GUARD_SHA256)

    def test_the_sidecar_refuses_a_changed_table(self):
        """`sidecar` writes code rows only for a table its rebuild equals (all but 'code')."""
        d = d_dir('m1side-')
        self.addCleanup(shutil.rmtree, d, True)
        doc = table_doc()
        doc['pools'][POOL]['n'] += 1
        p = os.path.join(d, SPEC['table'][0])
        with open(p, 'w') as f:
            f.write(self.ST.dumps(doc))
        out = os.path.join(d, 'out')
        self.assertEqual(self.ST.main(['sidecar', '--table', p, '--out', out]), 1)
        self.assertEqual(os.listdir(out) if os.path.isdir(out) else [], [])     # the out folder is empty

    def test_the_pinned_sidecar_is_sha_named_and_built_fresh(self):
        """Option (a') (rulings notes 4, 5): the pinned name carries the file's sha8; `sidecar` refuses an out folder
        that is not empty; `check` compares the code rows with the PINNED sidecar (the tree's rows are patched to the
        pinned sidecar's own, so only the file `check` opens decides)."""
        self.assertEqual(SPEC['code'][0], 'start_table_v21.code.' + SPEC['code'][1][:8] + '.json')
        self.assertEqual(self.ST.sha_name(self.ST.CODE_NAME, SPEC['code'][1]), SPEC['code'][0])
        d = d_dir('m1sidef-')
        self.addCleanup(shutil.rmtree, d, True)
        with open(os.path.join(d, 'x'), 'w') as f:
            f.write('x')
        rows = FL.code_sidecar(LIB, 'start')['code']
        with mock.patch.object(self.ST, 'build', table_doc), \
                mock.patch.object(self.ST, 'code_rows', lambda *a, **k: dict(rows)):
            with self.assertRaises(SystemExit) as cm:
                self.ST.main(['sidecar', '--table', TABLE, '--out', d])
            self.assertIn('the out folder must be empty', str(cm.exception))
            buf = io.StringIO()
            with mock.patch('sys.stdout', buf):
                self.assertEqual(self.ST.main(['check', '--table', TABLE]), 0)
        rep = json.loads(buf.getvalue())
        self.assertEqual((rep['sidecar_present'], rep['code_changed_vs_sidecar']), (True, []))
        self.assertEqual(self.ST.pinned_sidecar(TABLE_DIR, 'start', self.ST.CODE_NAME),
                         os.path.join(TABLE_DIR, SPEC['code'][0]))

    def test_a_missing_changed_or_other_sidecar_is_refused(self):
        with open(TABLE, 'rb') as f:
            raw = f.read()
        side = os.path.join(TABLE_DIR, SPEC['code'][0])
        with open(side, 'rb') as f:
            sraw = f.read()
        with TableCopy(self, raw=raw, repin=False) as tc:          # the same table, no sidecar beside it
            with self.assertRaises(FL.FaceLibraryError) as cm:
                FL.code_sidecar(LIB, 'start')
            self.assertIn(f'the code sidecar {SPEC["code"][0]} is missing', str(cm.exception))
            with open(os.path.join(tc.d, SPEC['code'][0]), 'wb') as f:
                f.write(sraw)
            self.assertEqual(FL.code_sidecar(LIB, 'start')['artefact_sha256'], SPEC['table'][1])
            with open(os.path.join(tc.d, SPEC['code'][0]), 'wb') as f:
                f.write(sraw.replace(b'"builder"', b'"builder" ', 1))
            with self.assertRaises(FL.FaceLibraryError) as cm:
                FL.code_sidecar(LIB, 'start')
            self.assertIn('not the pinned', str(cm.exception))
            doc = json.loads(sraw)
            doc['artefact_sha256'] = '2' * 64
            data = (json.dumps(doc, sort_keys=True, indent=1) + '\n').encode()
            with open(os.path.join(tc.d, SPEC['code'][0]), 'wb') as f:
                f.write(data)
            with mock.patch.dict(SPEC, {'code': (SPEC['code'][0], hashlib.sha256(data).hexdigest())}):
                with self.assertRaises(FL.FaceLibraryError) as cm:
                    FL.code_sidecar(LIB, 'start')
            self.assertIn('is not the one of the pinned start_table_v21.json', str(cm.exception))


if __name__ == '__main__':
    unittest.main(verbosity=2)
