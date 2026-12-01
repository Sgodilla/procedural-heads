"""P26a part 3: R2g-a's small_start and P25's target table (runner/r3a_target.py small_start, target_table;
runner/r3a_target_table.py TargetTable), 16 Nov 2026 (coordinator rulings 1-4).

  SmallStart      the start is the person's own released state: the face ref (for P24c's r3a_start_face op, never a
                  setup row), the turn -1 rows in order (skin, eyes, env, the ref's camera), the registry entry, no
                  image handed out (the gate is asked with an explicit []); every refusal of release_target, in its
                  order; a label key refuses; no label file is opened, and no data file outside the test's folder.
  TableWrite      target_table: the released people in manifest order, admitted as release_target admits them, each
                  image bound to its ref by the gate row (S4: a ref1/ref2 image swap refuses), checked before it is
                  written (S1: a label key, refs listed twice), written once (same bytes again: allowed; other bytes:
                  refused; O_EXCL and O_NOFOLLOW, M2: a symlinked table or .tmp, a directory, a second writer in
                  between, concurrent writers), read back; refusals write nothing. release_target keeps part 2's
                  order (the folder before the refs).
  TableRead       TargetTable: the pin before any parse; JSON, duplicate keys, NaN, version, exact keys, label keys,
                  the draw manifest (its sha256, the person, the face and recipe sha256, the state file's path and
                  bytes), refs_sha256, a person or refs listed twice, library and face_id, the camera rows; lookup by
                  the refs in ref order; check_meta against release_target's meta (ruling 3); messages carry no value.
  ScreenInput     r3a_render.screen_people, the screen's people rows from a render folder (S2): the rows are
                  people_row's; a smoke manifest or row (or none stamped) refuses, as do another draw, a stopped
                  folder, rows that are not the record's refs, a wrong image file, an image file pngstrip.strip would
                  change (part 3b), character rows or env status, a symlinked manifest; run() with stand-in renderers
                  stamps smoke on every row and the manifest and records the pngstrip file and zlib it ran with.
  CharacterPath   r3a_render.render_target and render_pool_mean (stand-in Session, S3): on the mh template (the
                  switch behind the refusal, S3_LIFTED patched on) the character cell is r3a_target.character_rows,
                  right after the face load, and the pooled mean renders its 28 screening shots, one skin cell each;
                  until the lift, or on the topo template, only a smoke renders (the pooled mean once). The stored
                  image is pngstrip.strip of the render and its row's image_sha256 is that file's (3b).
  ScreenPool      r3a_render.screen_pool, the pooled mean's G14 row from a render folder run() wrote on the mh
                  template (stand-in Session): pool_people_row of its 28 shots; refused: a pool record of another
                  face or other shots, a missing or doubled shot row, other skin rows or env status, a wrong or
                  unstripped image file, a smoke folder, a topo folder (its one render).
  People          r3a_target.people (R2g-a, part 3b; spares corrected 17 Nov): the first n admissible people in the
                  manifest's order (not id order) and up to the next ceil(0.2 x n) as spares, a stock that can run
                  short (exactly n admissible: no spare; n + 3 of 4: three, one short), with spares_short and the
                  skips by cause; 'small' asks the gate with no image, 'full' with the target table's refs (a person
                  without a row is not released); people split_guard or the gate refuses are skipped and counted, any
                  other refusal (a stop marker, a tampered state file, anyone's, a not_for_use record) refuses the
                  call; fewer than n refuses with the counts; kind, n, gate, ledger and table checks; deterministic;
                  no label file is opened.
  Alone           r3a_target_table imports nothing from the builder (no BLAS setting, no numpy); its constants agree
                  with the builder's.

Fake ledgers and gates as m4_person_blocks_test (its fixtures are reused); no face file, no library, no Blender.

    cd procedural-heads && RUNNER_TEST_TMP=... nice -n 19 ~/venvs/chargen-model/bin/python -I -B \
        runner/tests/m4_r3a_small_start_test.py
"""
import contextlib
import copy
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import types
import unittest
import zlib
from unittest import mock

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m4_person_blocks_test as PB  # noqa: E402  (sets the fake ledger path before split_guard loads)

sys.path.pop(0)
ROOT, DEV, sha = PB.ROOT, PB.DEV, PB.sha
import runner.r3a_faces as F  # noqa: E402
import runner.r3a_gate as G  # noqa: E402
import runner.r3a_markers as M  # noqa: E402
import runner.r3a_render as R  # noqa: E402
import runner.r3a_target as T  # noqa: E402
import runner.r3a_target_table as TT  # noqa: E402
from testneeds import needs_file  # noqa: E402

# Every view of the pooled mean's screening shots is checked against the held-out view band, which is read from
# its registration (hdri_rule._h3_camera). Without the file every view is refused (fail closed).
needs_band = needs_file('design/primitives/serverlib/data/h3_reserve_registration.json',
                        'the registration of the held-out view band')
# target_table records the sha256 of every builder file (r3a_target.CODE), the shot sampler among them.
needs_builder = needs_file('mh_character/mhc_spec.py', 'the older character generator',
                           'the target table records the sha256 of each builder file')

SLOTS = {'camera.set_view': {'yaw_deg': 0.0, 'pitch_deg': 3.0, 'roll_deg': 0.0},
         'camera.set_lens': {'focal_mm': 85.0},
         'camera.set_aperture': {'fstop': 8.0, 'dof': False},
         'camera.set_framing': {'face_frac': 0.36, 'face_y': 0.5, 'offset_x': 0.0}}
ENV = {'calls': [{'tool': 'env.lights_clear', 'args': {}},
                 {'tool': 'env.light', 'args': {'kind': 'area', 'azimuth_deg': 30.0, 'elevation_deg': 20.0,
                                                'distance_m': 2.0, 'size_m': 1.0, 'power_w': 300.0,
                                                'colour_k': None, 'reference_k': None, 'name': 'key',
                                                'colour_model': 'rgb', 'rgb': [1.0, 0.9, 0.8]}},
                 {'tool': 'camera.white_balance', 'args': {'kelvin': 5600.0, 'tint_offset': None}},
                 {'tool': 'camera.exposure', 'args': {'ev': 0.0}}]}
ENV_ROWS = [{'name': 'env.clear_lights', 'args': {}},
            {'name': 'env.add_light', 'args': {'kind': 'area', 'azimuth_deg': 30.0, 'elevation_deg': 20.0,
                                               'distance_m': 2.0, 'size_m': 1.0, 'power_w': 300.0, 'name': 'key',
                                               'gel_rgb': [1.0, 0.9, 0.8]}},
            {'name': 'camera.set_white_balance', 'args': {'kelvin': 5600.0}}]


HAIR = {'calls': [['hair.grow_style', {'style': 'short_straight', 'seed': 7}],
                  ['hair.set_colour', {'melanin': 0.6, 'redness': 0.1, 'grey_share': 0.0}]]}
HAIR_ROWS = [{'name': n, 'args': kw} for n, kw in HAIR['calls']]


def slots(i):
    s = copy.deepcopy(SLOTS)
    s['camera.set_view']['yaw_deg'] = float(10 * i)
    return s


def record(pid, k, n_shots=2):
    """A target record with the fields small_start and target_table read (no face is drawn)."""
    rec = PB.record(pid, k, n_shots)
    rec['face'] = {'ref': {'library': F.LIBRARY_NAME, 'id': pid, 'sha256': sha(f'face{k}')}, 'state_file': 'state.json',
                   'level': 'L2'}
    rec['skin'] = {'calls': [['skin.set_texture', {'index': 3}], ['skin.set_tone', {'tone': 'T2_medium'}],
                             ['skin.set_redness', {'region': 'cheeks', 'share': 0.4}]]}
    rec['eyes'] = {'calls': [['eyes.set_sclera_brightness', {'gain': 0.95}]]}
    rec['hair'] = copy.deepcopy(HAIR)          # R3b: a record's own hair rows, which r3b_rows keeps (no style draw)
    rec['env'] = {'class': 'studio', 'source': 'rig', 'record': copy.deepcopy(ENV)}
    rec['shots'] = [{'shot': f's{i + 1}', 'ref': f'ref{i + 1}', 'tier': 'P2', 'view': 'front', 'slots': slots(i),
                     'expression': 'neutral'} for i in range(n_shots)]
    return rec


def refs(k, n=2):
    return PB.refs(k, n)


def row(rec, verdict='PASS'):
    return PB.row(rec, verdict)


CHARACTER = [{'name': 'skin.set_texture', 'args': {'index': 3}},
             {'name': 'skin.set_tone', 'args': {'tone': 'T2_medium'}},
             {'name': 'skin.set_redness', 'args': {'region': 'cheeks', 'share': 0.4}},
             {'name': 'eyes.set_sclera_brightness', 'args': {'gain': 0.95}}]


def camera(i):
    return [{'name': n, 'args': slots(i)[n]} for n in T.CAMERA_CALLS]


def iris(rec):
    """R3b's iris rows of a record: prim/eyes.draw_iris of its seed under the r3b_target salt, the three rows the
    model sets (the record's tone has no pigment floor, so the first draw is kept)."""
    drawn = T.dep('eyes').draw_iris(int(rec['seed']), f'{T.R3B_SALT}/{rec["person_id"]}', 'T2_medium')
    return [{'name': n, 'args': dict(kw)} for n, kw in drawn if n in T.R3B_IRIS_ROWS]


class Base(PB.Case):
    gate = PB.R3aReleaseLedger.gate

    def setup_block(self, n=2, **kw):
        self.rf, _run = self.claim()
        self.L = T.Ledger(DEV, self.rf, self.ledger)
        self.recs = [record(f'dev{30600 + i}', 30600 + i) for i in range(n)]
        self.bd = PB.block_folder(os.path.join(self.tmp, 'blk'), self.recs, **kw)
        self.g = self.gate([row(r) for r in self.recs])
        return self.recs

    def ok(self, fn, *a, **kw):
        """fn(*a, **kw), whose exception is a test failure (the call must succeed)."""
        try:
            return fn(*a, **kw)
        except Exception as e:                    # noqa: BLE001 - any refusal fails the test
            self.fail(f'raised {type(e).__name__}: {str(e)[:200]}')


class SmallStart(Base):
    def test_returns_the_start(self):
        self.setup_block()
        out = T.small_start('dev30600', self.g, self.L, self.bd)
        self.assertEqual(out['version'], T.SMALL_START_VERSION)
        self.assertEqual(out['face'], {'library': 'identity_v21', 'id': 'dev30600', 'sha256': sha('face30600')})
        self.assertEqual((out['face_state_sha256'], out['recipe_sha256']), (sha('face30600'), sha('recipe30600')))
        self.assertEqual(out['setup'], CHARACTER + HAIR_ROWS + iris(self.recs[0]) + ENV_ROWS + camera(0))
        self.assertEqual([r['name'] for r in iris(self.recs[0])], list(T.R3B_IRIS_ROWS))
        self.assertEqual(out['setup_sha256'], hashlib.sha256(json.dumps(
            out['setup'], sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')).hexdigest())
        self.assertNotIn('face', {r['name'].split('.')[0] for r in out['setup']})      # ruling 1: no face row
        self.assertEqual(out['registry_entry'], {'dev30600': {
            'path': os.path.join(os.path.abspath(self.bd), 'dev30600', 'state.json'), 'sha256': sha('face30600'),
            'block': DEV, 'recipe_sha256': sha('recipe30600')}})
        self.assertEqual(out['meta']['adult_table_sha256'], self.g.sha256)
        self.assertEqual(out['meta']['adult_report_sha256'], self.g.report_sha256)
        self.assertEqual(out['meta']['face_state_sha256'], sha('face30600'))
        self.assertEqual((out['meta'].get('block'), out['block']), (DEV, DEV))     # P24c, 17 Nov: meta.block
        self.assertEqual(out['licence_tag'], M.LICENCE_TAG)
        self.assertEqual(out['env_note'], T.ENV_NOTE)
        out2 = T.small_start('dev30601', self.g, self.L, self.bd, ref='ref2')
        self.assertEqual(out2['setup'][-4:], camera(1))
        self.assertEqual(out2['ref'], 'ref2')
        self.assertEqual(TT.label_keys(out), set())
        for r in out['setup']:                                     # the episode spec's setup form
            self.assertEqual(set(r), {'name', 'args'})

    @needs_file('mh_hair2/styles2.json', 'the stored hair-style table')
    def test_a_record_without_hair_rows_gets_drawn_ones(self):
        rf, _run = self.claim()
        L = T.Ledger(DEV, rf, self.ledger)
        rec = record('dev30602', 30602)
        del rec['hair']                                  # R3b: the hair rows are then drawn from the record's seed
        bd = PB.block_folder(os.path.join(self.tmp, 'drawn'), [rec])
        out = T.small_start('dev30602', self.gate([row(rec)]), L, bd)
        HR = T.dep('hair')
        drawn = [{'name': n, 'args': dict(kw)} for n, kw in HR.draw_calls(HR.draw(int(rec['seed']), 'dev30602',
                                                                                    'T2_medium'))]
        self.assertEqual(out['setup'], CHARACTER + drawn + iris(rec) + ENV_ROWS + camera(0))

    def test_setup_sha256_form(self):
        rows = [{'name': 'skin.set_tone', 'args': {'tone': 'T2_medium', 'note': 'caf\u00e9'}}]       # not ASCII
        want = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(',', ':'),
                                         ensure_ascii=False).encode('utf-8')).hexdigest()
        self.assertEqual(T.setup_sha256(rows), want)                         # R2g-a's form, byte for byte
        self.assertNotEqual(T.setup_sha256(rows), T.sha_of(rows))            # not canon's ASCII escapes
        with self.assertRaises(ValueError):
            T.setup_sha256([{'name': 'x', 'args': {'v': float('nan')}}])

    def test_no_image_is_handed_out(self):
        self.setup_block()
        seen = []
        real = self.g.check

        def spy(kind, subject):
            seen.append((kind, list(subject['image_sha256'])))
            return real(kind, subject)
        self.g.check = spy
        T.small_start('dev30600', self.g, self.L, self.bd)
        self.assertEqual(seen, [(G.PERSON, [])])

    def test_refusals(self):
        recs = self.setup_block()
        self.refused(T.small_start, 'dev30600', self.g, None, self.bd, want="ledger of the target's own block")
        L2 = T.Ledger(PB.TRN, self.rf, self.ledger)
        self.refused(T.small_start, 'dev30600', self.g, L2, self.bd, want="ledger of the target's own block")
        self.refused(T.small_start, 'dev30600', None, self.L, self.bd, exc=G.GateRefused, want='r3a_gate.Gate')
        g_fail = self.gate([row(recs[0], verdict='FAIL'), row(recs[1])])
        self.refused(T.small_start, 'dev30600', g_fail, self.L, self.bd, exc=G.GateRefused, want='verdict FAIL')
        self.refused(T.small_start, 'dev30699', self.g, self.L, self.bd, exc=T.TargetError,
                     want="not in this block folder's draw")
        self.refused(T.small_start, 'dev30600', self.g, self.L, self.bd, ref='ref9', exc=T.TargetError,
                     want='has no shot')
        PB.SG.refuse('dev30601', 'face_overlap', 'p26a test', ledger_path=self.ledger)     # D2
        msg = self.refused(T.small_start, 'dev30601', self.g, self.L, self.bd, want='refused (face_overlap')
        self.assertIn('holds its place now', msg)
        g_fail2 = self.gate([row(recs[0], verdict='FAIL'), row(recs[1], verdict='FAIL')])
        self.refused(T.small_start, 'dev30600', g_fail2, None, self.bd, want="ledger of the target's own block")
        self.refused(T.small_start, 'dev30601', g_fail2, self.L, self.bd, want='refused (face_overlap')   # ledger first

    def test_folder_refusals(self):
        rf, _run = self.claim()
        L = T.Ledger(DEV, rf, self.ledger)
        rec = record('dev30602', 30602)
        g = self.gate([row(rec)])
        for i, kw in enumerate(({'marker': True}, {'stopped': True}, {'reach': {'n_flagged': 1}},
                                {'manifest': False})):
            bd = PB.block_folder(os.path.join(self.tmp, f'f{i}'), [rec], **kw)
            exc = T.TargetError if kw == {'manifest': False} else T.BlockStopped
            self.refused(T.small_start, 'dev30602', g, L, bd, exc=exc)
        nfu = dict(rec, not_for_use='x')
        self.refused(T.small_start, 'dev30602', g, L, PB.block_folder(os.path.join(self.tmp, 'nfu'), [nfu]),
                     exc=T.TargetError, want='not_for_use')
        bad_seed = dict(rec, seed=rec['seed'] + 1)
        self.refused(T.small_start, 'dev30602', g, L, PB.block_folder(os.path.join(self.tmp, 'seed'), [bad_seed]),
                     exc=T.TargetError, want="seed or k is not split_guard's")
        other_face = copy.deepcopy(rec)
        other_face['face']['ref']['id'] = 'dev30603'
        self.refused(T.small_start, 'dev30602', g, L, PB.block_folder(os.path.join(self.tmp, 'face'), [other_face]),
                     exc=T.TargetError, want='face ref is not its R3a face')
        bd = PB.block_folder(os.path.join(self.tmp, 'state'), [rec])
        with open(os.path.join(bd, 'dev30602', 'state.json'), 'wb') as f:
            f.write(b'another face')
        self.refused(T.small_start, 'dev30602', g, L, bd, exc=T.TargetError, want="state.json is not the record's")

    def test_a_label_key_refuses(self):
        rf, _run = self.claim()
        L = T.Ledger(DEV, rf, self.ledger)
        rec = record('dev30602', 30602)
        rec['skin']['calls'][1][1]['age'] = 'x'
        g = self.gate([row(rec)])
        bd = PB.block_folder(os.path.join(self.tmp, 'lab'), [rec])
        self.refused(T.small_start, 'dev30602', g, L, bd, exc=F.R3aFaceError, want="['age']")

    def test_opens_only_its_own_folder(self):
        self.setup_block()
        opened = opens(lambda: T.small_start('dev30600', self.g, self.L, self.bd))
        self.assertTrue(opened)
        self.assertEqual([R.label_kind(p) for p in opened if R.label_kind(p)], [])         # R-1: no label file
        roots = (os.path.realpath(self.tmp) + os.sep, os.path.realpath(ROOT) + os.sep)
        self.assertEqual([p for p in opened if not p.startswith(roots)], [])       # no data outside its own folder
        self.assertIn(os.path.join(os.path.realpath(self.bd), 'dev30600', 'target.json'), opened)


HOOK, OPENED = [False, False], []


def _hook(event, args):
    if event == 'open' and HOOK[0] and R.open_path(args) is not None:
        OPENED.append(os.path.realpath(R.open_path(args)))


def opens(fn):
    """The real paths fn opens (one audit hook per process, on only while fn runs)."""
    if not HOOK[1]:
        sys.addaudithook(_hook)
        HOOK[1] = True
    del OPENED[:]
    HOOK[0] = True
    try:
        fn()
    finally:
        HOOK[0] = False
    return list(OPENED)


class TableWrite(Base):
    def released(self, n=2):
        return {f'dev{30600 + i}': refs(30600 + i) for i in range(n)}

    @needs_builder
    def test_write_and_read(self):
        self.setup_block(3)
        rel = {'dev30602': refs(30602), 'dev30600': refs(30600)}
        path, tsha = T.target_table(self.bd, self.g, self.L, rel)
        self.assertEqual(path, os.path.join(os.path.abspath(self.bd), TT.FILE))
        with open(path, 'rb') as f:
            data = f.read()
        self.assertEqual(hashlib.sha256(data).hexdigest(), tsha)
        tab = TT.TargetTable(path, tsha)
        self.assertEqual([r['person_id'] for r in tab.obj['rows']], ['dev30600', 'dev30602'])     # manifest order
        r0 = tab.row_for_refs([r['image_sha256'] for r in refs(30600)])
        self.assertEqual(r0['face'], {'library': 'identity_v21', 'face_id': 'dev30600',
                                      'face_state_sha256': sha('face30600')})
        self.assertEqual(r0['state_file'], {'path': 'dev30600/state.json', 'sha256': sha('face30600')})
        self.assertEqual(r0['character'], CHARACTER + HAIR_ROWS + iris(self.recs[0]))     # R3b: hair, iris
        self.assertEqual(r0['env'], ENV_ROWS)
        self.assertEqual([x['camera'] for x in r0['refs']], [camera(0), camera(1)])
        self.assertEqual([(x['ref'], x['shot'], x['tier'], x['view'], x['size']) for x in r0['refs']],
                         [('ref1', 's1', 'P2', 'front', 512), ('ref2', 's2', 'P2', 'front', 512)])
        self.assertEqual(r0['refs_sha256'], TT.refs_sha256([r['image_sha256'] for r in refs(30600)]))
        self.assertEqual(tab.row('dev30602')['person_id'], 'dev30602')
        self.assertEqual(tab.obj['adult_table_sha256'], self.g.sha256)
        self.assertEqual(tab.obj['block'], DEV)
        self.assertIn('runner/r3a_target_table.py', tab.obj['code'])
        with open(os.path.join(self.bd, 'manifest.json'), 'rb') as f:
            self.assertEqual(tab.obj['draw_manifest_sha256'], hashlib.sha256(f.read()).hexdigest())
        bundle = T.release_target(self.recs[0], refs(30600), self.g, self.L, self.bd)
        tab.check_meta(r0, bundle['meta'])                                          # ruling 3
        self.assertEqual(bundle['meta'].get('block'), tab.obj['block'])             # P24c, 17 Nov: meta.block
        self.assertEqual(tab.row_for_refs([r['image_sha256'] for r in bundle['refs']]), r0)   # the bundle's own shas
        self.assertEqual(tab.registry(r0), {'dev30600': {
            'path': os.path.join(os.path.abspath(self.bd), 'dev30600', 'state.json'), 'sha256': sha('face30600'),
            'block': DEV, 'recipe_sha256': sha('recipe30600')}})

    @needs_builder
    def test_write_once(self):
        self.setup_block()
        a = T.target_table(self.bd, self.g, self.L, self.released())
        self.assertEqual(T.target_table(self.bd, self.g, self.L, self.released()), a)      # the same bytes again
        self.refused(T.target_table, self.bd, self.g, self.L, self.released(1), exc=T.TargetError,
                     want='exists with other bytes')
        with open(a[0], 'rb') as f:
            self.assertEqual(hashlib.sha256(f.read()).hexdigest(), a[1])

    def test_refusals_write_nothing(self):
        recs = self.setup_block()
        path = os.path.join(self.bd, TT.FILE)
        g_fail = self.gate([row(recs[0], verdict='FAIL'), row(recs[1])])
        self.refused(T.target_table, self.bd, g_fail, self.L, self.released(), exc=G.GateRefused, want='verdict FAIL')
        self.refused(T.target_table, self.bd, self.g, self.L, {'dev30600': refs(30600, 1)}, exc=T.TargetError,
                     want='1 refs for 2 shots')
        swapped = refs(30600)
        swapped[0]['shot'], swapped[1]['shot'] = 'ref2', 'ref1'
        self.refused(T.target_table, self.bd, self.g, self.L, {'dev30600': swapped}, exc=T.TargetError,
                     want='is handed out as')
        self.refused(T.target_table, self.bd, self.g, self.L, dict(self.released(), dev30699=refs(30699)),
                     exc=T.TargetError, want='released people are not in this draw folder')
        self.refused(T.target_table, self.bd, self.g, self.L, {}, exc=T.TargetError, want='needs the released')
        self.refused(T.target_table, self.bd, self.g, None, self.released(), want="ledger of the target's own block")
        self.refused(T.target_table, self.bd, self.g, self.L, {'dev30600': None}, exc=T.TargetError,
                     want='hands out its refs: a list')
        self.refused(T.target_table, self.bd, self.g, self.L, {'dev30600': T.NO_IMAGES}, exc=T.TargetError,
                     want='lists the refs handed out')
        self.assertFalse(os.path.exists(path))
        with open(os.path.join(self.bd, T.STOP_FILE), 'wb') as f:
            f.write(b'{}')
        self.refused(T.target_table, self.bd, self.g, self.L, self.released(), exc=T.BlockStopped)
        self.assertFalse(os.path.exists(path))

    def test_an_unscreened_image_refuses(self):
        self.setup_block()
        other = refs(30600)
        other[1]['image_sha256'] = sha('a new render')
        self.refused(T.release_target, self.recs[0], other, self.g, self.L, self.bd, exc=G.GateRefused,
                     want='no PASS shot')
        self.refused(T.target_table, self.bd, self.g, self.L, {'dev30600': other}, exc=G.GateRefused,
                     want='no PASS shot')

    def test_release_needs_a_list(self):
        self.setup_block()
        for bad in (None, T.NO_IMAGES, 'ref1'):
            self.refused(T.release_target, self.recs[0], bad, self.g, self.L, self.bd, exc=T.TargetError,
                         want='hands out its refs')
        self.refused(T.release_target, self.recs[0], None, self.g, None, self.bd,
                     want="ledger of the target's own block")                  # part 2's order: the ledger first
        with open(os.path.join(self.bd, T.STOP_FILE), 'wb') as f:
            f.write(b'{}')
        self.refused(T.release_target, self.recs[0], None, self.g, self.L, self.bd, exc=T.BlockStopped)   # the folder

    def test_images_bound_to_refs(self):
        self.setup_block()
        swapped = refs(30600)
        swapped[0]['image_sha256'], swapped[1]['image_sha256'] = swapped[1]['image_sha256'], swapped[0]['image_sha256']
        for fn, a in ((T.release_target, (self.recs[0], swapped, self.g, self.L, self.bd)),
                      (T.target_table, (self.bd, self.g, self.L, {'dev30600': swapped}))):
            self.refused(fn, *a, exc=T.TargetError, want='was screened as another shot')
        self.assertFalse(os.path.exists(os.path.join(self.bd, TT.FILE)))
        relabel = refs(30600)
        relabel[0]['shot'] = 'ref2'
        self.refused(T.release_target, self.recs[0], relabel, self.g, self.L, self.bd, exc=T.TargetError,
                     want='is handed out as')

    @needs_builder
    def test_checked_before_it_is_written(self):
        recs = self.setup_block()
        path = os.path.join(self.bd, TT.FILE)
        labelled = refs(30600)
        labelled[0]['view'] = {'age': 'x'}
        self.refused(T.target_table, self.bd, self.g, self.L, {'dev30600': labelled}, exc=T.TargetError,
                     want="label keys ['age']")
        self.assertFalse(os.path.exists(path))
        twin = row(recs[1])
        twin['shots'] = copy.deepcopy(row(recs[0])['shots'])          # dev30601's row screened dev30600's images
        g = self.gate([row(recs[0]), twin])
        self.refused(T.target_table, self.bd, g, self.L, {'dev30600': refs(30600), 'dev30601': refs(30600)},
                     exc=T.TargetError, want='refs_sha256 is listed twice')
        self.assertFalse(os.path.exists(path))

    @needs_builder
    def test_never_through_a_link(self):
        self.setup_block()
        path = os.path.join(self.bd, TT.FILE)
        outside = os.path.join(self.tmp, 'outside.json')
        with open(outside, 'wb') as f:
            f.write(b'outside')
        os.symlink(outside, path + '.tmp')                              # a planted temp file: never used
        p, h = T.target_table(self.bd, self.g, self.L, self.released())
        self.assertFalse(os.path.islink(p))
        with open(outside, 'rb') as f:
            self.assertEqual(f.read(), b'outside')
        with open(p, 'rb') as f:
            data = f.read()
        os.rename(p, outside)                                           # the table's own bytes, behind a link
        os.symlink(outside, p)
        self.refused(T.target_table, self.bd, self.g, self.L, self.released(), exc=T.TargetError,
                     want='is not a plain file')
        self.refused(TT.TargetTable, p, h, exc=TT.TargetTableRefused, want='cannot be read')
        os.remove(p)
        os.symlink(os.path.join(self.tmp, 'nowhere.json'), p)            # a dangling link: never followed
        self.refused(T.target_table, self.bd, self.g, self.L, self.released(), exc=T.TargetError,
                     want='is not a plain file')
        self.assertFalse(os.path.exists(os.path.join(self.tmp, 'nowhere.json')))
        os.remove(p)
        os.mkdir(p)
        self.refused(T.target_table, self.bd, self.g, self.L, self.released(), exc=T.TargetError,
                     want='is not a plain file')
        os.rmdir(p)
        os.mkfifo(p)                                                     # never blocks the writer
        self.refused(T.target_table, self.bd, self.g, self.L, self.released(), exc=T.TargetError,
                     want='exists with other bytes')
        os.remove(p)
        os.mkdir(p)
        os.rmdir(p)
        self.assertEqual(T.target_table(self.bd, self.g, self.L, self.released()), (p, h))
        self.assertEqual(hashlib.sha256(data).hexdigest(), h)

    @needs_builder
    def test_a_second_writer(self):
        self.setup_block()
        path = os.path.join(self.bd, TT.FILE)
        real = T.write_excl

        def first_another(p, data):
            real(p, b'another writer\'s table')                          # created between the build and the write
            return real(p, data)
        T.write_excl = first_another
        try:
            self.refused(T.target_table, self.bd, self.g, self.L, self.released(), exc=T.TargetError,
                         want='exists with other bytes')
        finally:
            T.write_excl = real
        with open(path, 'rb') as f:
            self.assertEqual(f.read(), b'another writer\'s table')        # never replaced

    def test_concurrent_writers(self):
        import threading
        d = os.path.join(self.tmp, 'race')
        os.makedirs(d)
        for n in range(3):
            p = os.path.join(d, f'f{n}.json')
            bar, won, lost = threading.Barrier(8), [], []

            def go(i):
                bar.wait()
                try:
                    T.write_once(p, b'writer %d ' % i * 5000)
                    won.append(i)
                except T.TargetError:
                    lost.append(i)
            ts = [threading.Thread(target=go, args=(i,)) for i in range(8)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            self.assertEqual((len(won), len(lost)), (1, 7))
            with open(p, 'rb') as f:
                self.assertEqual(f.read(), b'writer %d ' % won[0] * 5000)


@needs_builder
class TableRead(Base):
    def setUp(self):
        super().setUp()
        self.setup_block()
        self.path, self.sha = T.target_table(self.bd, self.g, self.L, {'dev30600': refs(30600),
                                                                      'dev30601': refs(30601)})
        with open(self.path, 'rb') as f:
            self.data = f.read()
        self.obj = json.loads(self.data)
        self.n = 0

    def put(self, data):
        """data written as another table file beside the manifest; returns (path, its sha256)."""
        self.n += 1
        p = os.path.join(self.bd, f'tab{self.n}.json')
        with open(p, 'wb') as f:
            f.write(data)
        return p, hashlib.sha256(data).hexdigest()

    def bad(self, obj=None, data=None, want=None, pin=None):
        p, h = self.put(T.canon(obj) if data is None else data)
        msg = self.refused(TT.TargetTable, p, pin or h, exc=TT.TargetTableRefused, want=want)
        for v in ('dev30600', 'dev30601', sha('face30600')):
            self.assertNotIn(v, msg)                              # the reason names the field, never a value
        return msg

    def edit(self, fn):
        o = copy.deepcopy(self.obj)
        fn(o)
        return o

    def test_opens(self):
        tab = TT.TargetTable(self.path, self.sha)
        self.assertEqual(sorted(tab.by_person), ['dev30600', 'dev30601'])

    def test_no_link_is_read(self):
        link = os.path.join(self.bd, 'link.json')
        os.symlink(self.path, link)
        self.refused(TT.TargetTable, link, self.sha, exc=TT.TargetTableRefused, want='cannot be read')
        st = os.path.join(self.bd, 'dev30600', 'state.json')
        os.rename(st, st + '.real')
        os.symlink(st + '.real', st)
        self.refused(TT.TargetTable, self.path, self.sha, exc=TT.TargetTableRefused,
                     want='state file cannot be read')
        os.remove(st)
        os.rename(st + '.real', st)
        mp = os.path.join(self.bd, 'manifest.json')
        os.rename(mp, mp + '.real')
        os.symlink(mp + '.real', mp)
        self.refused(TT.TargetTable, self.path, self.sha, exc=TT.TargetTableRefused,
                     want='draw manifest beside the table cannot be read')

    def test_pin_before_parse(self):
        self.bad(data=b'not json at all', pin=self.sha, want="sha256 is not its pin")
        self.bad(data=self.data, pin=sha('other'), want="sha256 is not its pin")
        self.refused(TT.TargetTable, self.path, 'abc', exc=TT.TargetTableRefused, want='not a sha256')
        self.refused(TT.TargetTable, os.path.join(self.bd, 'none.json'), self.sha, exc=TT.TargetTableRefused,
                     want='cannot be read')

    def test_json(self):
        self.bad(data=b'not json at all', want='not JSON')
        self.bad(data=self.data[:-1] + b',"rows":[]}', want='duplicated JSON key')
        self.bad(data=self.data.replace(b'"size":512', b'"size":NaN', 1), want='not JSON')

    def test_shape(self):
        self.bad(self.edit(lambda o: o.update(version='r3a_target_table_v0')), want='version')
        self.bad(self.edit(lambda o: o.update(test='R3:v1')), want='test')
        self.bad(self.edit(lambda o: o.update(extra=1)), want='exactly the keys')
        self.bad(self.edit(lambda o: o.pop('env_note')), want='exactly the keys')
        self.bad(self.edit(lambda o: o['rows'][0].update(extra=1)), want='exactly the keys')
        self.bad(self.edit(lambda o: o['rows'][0]['refs'][0].pop('tier')), want='exactly the keys')
        self.bad(self.edit(lambda o: o['rows'][0]['face'].update(library='identity_v1')), want='face.library')
        self.bad(self.edit(lambda o: o['rows'][0]['face'].update(face_id='dev30601')), want='face_id is not')
        self.bad(self.edit(lambda o: o['rows'][0]['refs'][0]['camera'].reverse()), want='four camera calls')
        self.bad(self.edit(lambda o: o['rows'][0]['env'].append({'name': 'env.clear_lights'})), want='exactly the keys')
        self.bad(self.edit(lambda o: o.update(rows=[])), want='rows is not')

    def test_label_keys(self):
        for k in ('age', 'ethnicity', 'cell'):
            self.bad(self.edit(lambda o: o['rows'][1]['character'][0]['args'].update({k: 'x'})), want='label keys')
        self.bad(self.edit(lambda o: o['rows'][0].update(cell=None)), want='label keys')

    def test_refs(self):
        self.bad(self.edit(lambda o: o['rows'][0].update(refs_sha256=sha('x'))), want='refs_sha256 is not')
        self.bad(self.edit(lambda o: o['rows'][0]['refs'].reverse()), want='refs_sha256 is not')

        def twice(o):
            o['rows'][1] = copy.deepcopy(o['rows'][0])
        self.bad(self.edit(twice), want='person is listed twice')

        def same_refs(o):
            o['rows'][1]['refs'] = copy.deepcopy(o['rows'][0]['refs'])
            o['rows'][1]['refs_sha256'] = o['rows'][0]['refs_sha256']
        self.bad(self.edit(same_refs), want='refs_sha256 is listed twice')

    def test_manifest(self):
        def face(o):
            o['rows'][0]['face']['face_state_sha256'] = sha('face30601')
            o['rows'][0]['state_file']['sha256'] = sha('face30601')
        self.bad(self.edit(face), want="face or recipe sha256 is not the draw manifest's")
        self.bad(self.edit(lambda o: o['rows'][0].update(recipe_sha256=sha('r'))),
                 want="face or recipe sha256 is not the draw manifest's")
        self.bad(self.edit(lambda o: o['rows'][0]['state_file'].update(path='dev30601/state.json')),
                 want="state file is not the draw manifest's")
        self.bad(self.edit(lambda o: o.update(draw_manifest_sha256=sha('m'))), want='not the one the table names')
        self.bad(self.edit(lambda o: o.update(block='dev30000-dev30199')), want="block is not its draw manifest's")

        def gone(o):
            o['rows'][0]['person_id'] = o['rows'][0]['face']['face_id'] = 'dev30605'
        self.bad(self.edit(gone), want='not in the draw manifest')
        with open(os.path.join(self.bd, 'dev30601', 'state.json'), 'wb') as f:
            f.write(b'another face')
        self.bad(data=self.data, want="state file's bytes are not")
        with open(os.path.join(self.bd, 'manifest.json'), 'ab') as f:
            f.write(b' ')
        self.bad(data=self.data, want='not the one the table names')

    def test_lookup_and_meta(self):
        tab = TT.TargetTable(self.path, self.sha)
        ims = [r['image_sha256'] for r in refs(30601)]
        self.assertEqual(tab.row_for_refs(ims)['person_id'], 'dev30601')
        self.refused(tab.row_for_refs, list(reversed(ims)), exc=TT.TargetTableRefused, want='no row')
        self.refused(tab.row_for_refs, ims[:1], exc=TT.TargetTableRefused, want='no row')
        self.refused(tab.row_for_refs, [], exc=TT.TargetTableRefused, want='non-empty list')
        self.refused(tab.row, 'dev30602', exc=TT.TargetTableRefused, want='no row')
        r = tab.row('dev30601')
        meta = {'face_state_sha256': sha('face30601'), 'recipe_sha256': sha('recipe30601')}
        tab.check_meta(r, meta)
        self.refused(tab.check_meta, r, dict(meta, face_state_sha256=sha('face30600')), exc=TT.TargetTableRefused,
                     want='face_state_sha256 is not')
        self.refused(tab.check_meta, r, dict(meta, recipe_sha256=sha('recipe30600')), exc=TT.TargetTableRefused,
                     want='recipe_sha256 is not')
        r['face']['face_id'] = 'changed'
        self.assertEqual(tab.row('dev30601')['face']['face_id'], 'dev30601')      # a deep copy each time


def png(text, w=4, h=3):
    """A stripped PNG (pngstrip's own output) whose pixels come from text."""
    P = R.pngstrip()
    rgb = hashlib.sha256(text.encode()).digest() * (w * h * 3 // 32 + 1)
    return P.strip(P.write_rgb(w, h, rgb[:w * h * 3]))


def unstripped(text):
    """The same pixels with a text chunk, as a render leaves the worker."""
    data = png(text)
    body = b'Date\x002026-11-17'
    ch = len(body).to_bytes(4, 'big') + b'tEXt' + body + (zlib.crc32(b'tEXt' + body) & 0xffffffff).to_bytes(4, 'big')
    return data[:33] + ch + data[33:]


class ScreenInput(Base):
    def setUp(self):
        super().setUp()
        self.setup_block()
        self.out = os.path.join(self.tmp, 'scr')

    def folder(self, edit_rows=None, edit_sm=None):
        """A render folder of the block's two people as run() writes it (no smoke), edited before it is written."""
        os.makedirs(self.out, exist_ok=True)
        rows = []
        for rec in self.recs:
            pid = rec['person_id']
            os.makedirs(os.path.join(self.out, pid), exist_ok=True)
            for s in rec['shots']:
                img = png(f'image {pid} {s["ref"]}')
                with open(os.path.join(self.out, pid, f'{s["ref"]}.png'), 'wb') as f:
                    f.write(img)
                rows.append({'person_id': pid, 'ref': s['ref'], 'shot': s['shot'],
                             'image_sha256': hashlib.sha256(img).hexdigest(), 'env_status': 'built',
                             'character_rows_sha256': T.sha_of(T.character_rows(rec)), 'smoke': False})
        rows.append({'person_id': 'r3a_pool_mean', 'ref': 'front_default', 'shot': None, 'image_sha256': sha('pool'),
                     'env_status': R.POOL_ENV_STATUS, 'character_rows_sha256': sha('start'), 'smoke': False})
        if edit_rows:
            edit_rows(rows)
        data = ''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows).encode()
        with open(os.path.join(self.out, 'renders.jsonl'), 'wb') as f:
            f.write(data)
        with open(os.path.join(self.bd, 'manifest.json'), 'rb') as f:
            msha = hashlib.sha256(f.read()).hexdigest()
        sm = {'version': R.VERSION, 'smoke': False, 'renders_sha256': hashlib.sha256(data).hexdigest(), 'block': DEV,
              'people': [r['person_id'] for r in self.recs], 'draw_manifest_sha256': msha}
        if edit_sm:
            edit_sm(sm)
        with open(os.path.join(self.out, 'screen_manifest.json'), 'w') as f:
            json.dump(sm, f)
        return rows

    def bad(self, want, **kw):
        self.folder(**kw)
        return self.refused(R.screen_people, self.out, self.bd, exc=R.RenderError, want=want)

    def test_people_rows(self):
        rows = self.folder()
        want = [T.people_row(rec, [r['image_sha256'] for r in rows if r['person_id'] == rec['person_id']])
                for rec in self.recs]
        self.assertEqual(R.screen_people(self.out, self.bd), want)
        self.assertEqual([s['shot'] for s in want[0]['shots']], ['ref1', 'ref2'])     # what the gate binds (S4)

    def test_smoke_never_screened(self):
        self.bad('a smoke render folder is never screened', edit_sm=lambda sm: sm.update(smoke=True))
        self.bad('a smoke render folder is never screened', edit_sm=lambda sm: sm.pop('smoke'))
        self.bad('a smoke render folder is never screened', edit_sm=lambda sm: sm.update(smoke=0))
        self.bad('holds a smoke row', edit_rows=lambda rows: rows[1].update(smoke=True))
        self.bad('holds a smoke row', edit_rows=lambda rows: rows[-1].pop('smoke'))         # the pooled mean's too

    def test_other_refusals(self):
        self.bad('renders_sha256', edit_sm=lambda sm: sm.update(renders_sha256=sha('x')))
        self.bad('not of this draw', edit_sm=lambda sm: sm.update(draw_manifest_sha256=sha('x')))
        self.bad('not of this draw', edit_sm=lambda sm: sm.update(block='trn10000-trn10024'))
        self.bad('output', edit_sm=lambda sm: sm.update(version='r3a_render_v0'))
        self.bad('names no people', edit_sm=lambda sm: sm.update(people=[]))
        self.bad("not its record's refs, each once", edit_rows=lambda rows: rows.pop(1))
        self.bad("not its record's refs, each once", edit_rows=lambda rows: rows.insert(0, dict(rows[0])))
        self.bad('does not name', edit_rows=lambda rows: rows.append({'person_id': 'dev30699', 'smoke': False}))
        for k, v in (('shot', 's9'), ('env_status', 'built without env.set_hdri'), ('character_rows_sha256', None)):
            self.bad("is not its record shot's", edit_rows=lambda rows: rows[0].update({k: v}))
        self.folder()
        with open(os.path.join(self.out, 'dev30600', 'ref1.png'), 'wb') as f:
            f.write(b'another image')
        self.refused(R.screen_people, self.out, self.bd, exc=R.RenderError, want="not the row's image_sha256")
        raw = unstripped('image dev30600 ref1')
        self.assertEqual(R.pngstrip().strip(raw), png('image dev30600 ref1'))
        shutil.rmtree(self.out)                                   # part 3b: the row names the unstripped bytes' sha
        self.folder(edit_rows=lambda rows: rows[0].update(image_sha256=hashlib.sha256(raw).hexdigest()))
        with open(os.path.join(self.out, 'dev30600', 'ref1.png'), 'wb') as f:
            f.write(raw)
        self.refused(R.screen_people, self.out, self.bd, exc=R.RenderError, want="not pngstrip.strip's output")
        os.remove(os.path.join(self.out, 'dev30600', 'ref1.png'))
        self.refused(R.screen_people, self.out, self.bd, exc=R.RenderError, want='image file cannot be read')
        self.folder()
        sm = os.path.join(self.out, 'screen_manifest.json')
        os.rename(sm, sm + '.real')
        os.symlink(sm + '.real', sm)
        self.refused(R.screen_people, self.out, self.bd, exc=R.RenderError, want='no readable')
        os.remove(sm)
        self.folder()
        st = os.path.join(self.bd, 'dev30601', 'state.json')
        with open(st, 'rb') as f:
            keep = f.read()
        with open(st, 'wb') as f:
            f.write(b'another face')
        self.refused(R.screen_people, self.out, self.bd, exc=R.RenderError, want="state.json is not the record's")
        with open(st, 'wb') as f:
            f.write(keep)
        self.assertEqual(len(R.screen_people(self.out, self.bd)), 2)
        with open(os.path.join(self.bd, T.STOP_FILE), 'wb') as f:
            f.write(b'{}')
        self.refused(R.screen_people, self.out, self.bd, exc=R.RenderError, want='stop marker')

    def test_run_stamps_smoke(self):
        got = []

        def row(pid, ref, smoke):
            rec = full_shot(f'{pid} {ref}')
            return {'person_id': pid, 'ref': ref, 'smoke': smoke is True, 'image_sha256': sha(f'{pid} {ref}'),
                    'summary': R.shot_summary(rec), '_record': rec}

        def target(t, faces, out, device, tier, threads, smoke, template=None, session=None):
            got.append(template)
            return [row(t['person_id'], s['ref'], smoke) for s in t['shots']], {}

        def pool(pool_sha, faces, out, device, tier, threads, smoke, template=None):
            got.append(template)
            return [row('r3a_pool_mean', 'front_default', smoke)], {}
        for n, f in (('render_target', target), ('render_pool_mean', pool)):
            self.addCleanup(setattr, R, n, getattr(R, n))
            setattr(R, n, f)
        ps = os.path.join(self.tmp, 'pool_state.json')
        with open(ps, 'wb') as f:
            f.write(b'{}')
        sm, rows = R.run(os.path.join(self.bd, 'manifest.json'), ps, self.out, smoke=True, template=MH)
        self.assertEqual(got, [MH] * 3)                              # both people and the pooled mean
        self.assertIs(sm['smoke'], True)
        self.assertEqual(sm['png'], {'pngstrip_sha256': T.sha256_file(R.PNGSTRIP),
                                     'zlib_runtime': zlib.ZLIB_RUNTIME_VERSION})
        self.assertEqual(sm['pool_start'], {'function': 'scene_server/episode.start_calls', 'seed': 0,
                                            'episode_version': R._episode().VERSION})
        with open(os.path.join(self.out, 'screen_manifest.json'), 'rb') as f:
            self.assertIs(json.loads(f.read())['smoke'], True)
        self.assertEqual(len(rows), 5)
        self.refused(R.screen_people, self.out, self.bd, exc=R.RenderError, want='a smoke render folder')
        self.refused(R.run, os.path.join(self.bd, 'manifest.json'), ps, self.out, smoke=True, exc=R.RenderError,
                     want='renders.jsonl exists in --out')


def full_shot(label, **over):
    """A worker shot record of the form P24c's full tasks need (r3a_render.record_problem): shot_m1_v1, every
    prim/camera.MATCH_NEED key, projection.mm_per_px_face_ctr and res; the shot summary's fields filled."""
    PC = R._camera()
    rec = {k: f'{k} of {label}' for k in PC.MATCH_NEED}
    rec.update(version=PC.RECORD_VERSION, ev=0.5, ev_clipped=False, face_frac_applied=0.42, face_frac_asked=0.42,
               resolved=True, h3={'zone': 'front'}, projection={'mm_per_px_face_ctr': 0.21, 'px_face_ctr': [1.0, 2.0]},
               res=[768, 1024], light={'kind': 'grey', 'n': 3}, face={'source': 'fake', 'version': 1})
    rec.update(over)
    return rec


def render_png(label):
    """The stripped bytes Fake stores for the render named label (each render's own pixels)."""
    return png(f'a render: {label}')


class Fake:
    """A stand-in Session: records its template, the face load and every cell; each render its own file (a PNG
    that differs per label, as a worker's renders do) and a full shot record (full_shot); shot_of(label) may
    replace a record."""
    made, png, shot_of, same_bytes = [], None, None, False

    def __init__(self, faces, label, device='GPU', threads=2, nice=19, budget=400, smoke=False, template=None,
                 r3a_pool=None, r3a_start_person=None, expr=False):
        self.cells, self.timing, self.self_test = [], {}, {}
        self.r3a_pool = r3a_pool                                          # S1 enabler: None on every draw's render
        self.expr = expr                                                  # as Session: expressions on the mh template
        self.template = template
        self.built = R.built_for(template) + (('expr',) if expr and R.template_spec(template)[0] == 'mh' else ())
        type(self).made.append(self)

    def load_face(self, pid, sha256):
        self.cells.append(('load', pid))

    def cell(self, label, calls):
        self.cells.append((label, list(calls)))
        return [None] * len(calls)

    def render(self, label, tier):
        self.cells.append((label, 'render'))
        path = os.path.join(os.path.dirname(self.png), f'render_{len(self.cells)}_{id(self)}.png')
        with open(path, 'wb') as f:
            f.write(unstripped('a render: one' if type(self).same_bytes else f'a render: {label}'))
        shot = type(self).shot_of(label) if type(self).shot_of is not None else full_shot(label)
        return {'file': path, 'size': [512, 512], 'shot': shot}

    def close(self):
        pass


MH = 'mh:/data/chars/c01'


class CharacterPath(Base):
    def setUp(self):
        super().setUp()
        self.setup_block(1)
        self.rec = copy.deepcopy(self.recs[0])
        for s in self.rec['shots']:
            s['h3'] = {'zone': 'front'}
        path = os.path.join(self.tmp, 'render.png')
        with open(path, 'wb') as f:
            f.write(unstripped('a render'))
        Fake.png, Fake.made = path, []
        self.addCleanup(setattr, R, 'Session', R.Session)
        self.addCleanup(setattr, R, 'S3_LIFTED', R.S3_LIFTED)
        R.Session = Fake

    def test_character_rows_sent(self):
        R.S3_LIFTED = True
        rows, _tm = R.render_target(self.rec, {}, os.path.join(self.tmp, 'o1'), 'CPU', 'P2', smoke=False, template=MH)
        self.assertEqual(Fake.made[0].template, MH)
        self.assertEqual({f.r3a_pool for f in Fake.made}, {None})            # S1 enabler: a draw's render has no pool
        cells = Fake.made[0].cells
        self.assertEqual(cells[0], ('load', 'dev30600'))
        self.assertEqual(cells[1], ('dev30600 character', [(r['name'], r['args']) for r in T.character_rows(self.rec)]))
        self.assertEqual(cells[1][1][0], ('skin.set_texture', {'index': 3}))
        self.assertEqual(cells[2][0], 'dev30600 env')
        self.assertEqual({r['character_rows_sha256'] for r in rows}, {T.sha_of(T.character_rows(self.rec))})
        self.assertEqual({r['smoke'] for r in rows}, {False})
        for r in rows:                                          # part 3b: stored = strip(raw), sha of the stored bytes
            with open(os.path.join(self.tmp, 'o1', 'dev30600', f'{r["ref"]}.png'), 'rb') as f:
                kept = f.read()
            self.assertEqual(kept, render_png(f'dev30600 {r["ref"]} render'))
            self.assertEqual(r['image_sha256'], hashlib.sha256(kept).hexdigest())

    @needs_band
    def test_pool_mean_screening_shots(self):
        R.S3_LIFTED = True
        rows, _tm = self.ok(R.render_pool_mean, sha('pool'), {}, os.path.join(self.tmp, 'o4'), 'CPU', 'P2',
                            smoke=False, template=MH)
        shots = T.pool_screen_shots()
        self.assertEqual(len(shots), 28)                    # R3b: the 7 start textures (prim/skin) x 4 tones
        self.assertEqual([r['ref'] for r in rows], [sh['ref'] for sh in shots])
        built = R.built_for(MH)
        starts = [R.pool_start_rows(sh, built) for sh in shots]
        cells = Fake.made[0].cells
        self.assertEqual(cells[0], ('load', 'r3a_pool_mean'))
        self.assertEqual(cells[1], ('pool mean start', [(r['name'], r['args']) for r in starts[0]]))
        want = []
        for sh in shots:                                        # then one skin cell and the render; no camera call
            want += [(f'pool mean {sh["ref"]} skin', [(n, kw) for n, kw in sh['skin']]),
                     (f'pool mean {sh["ref"]} render', 'render')]
        self.assertEqual(cells[2:], want)
        self.assertEqual(cells[2][1], [('skin.set_texture', {'index': 22}), ('skin.set_tone', {'tone': 'T1_light'})])
        for sh, r, st in zip(shots, rows, starts):
            self.assertEqual(r['character_rows_sha256'], T.sha_of(st))
            self.assertEqual((r['env_status'], r['smoke'], r['person_id']), ('start', False, 'r3a_pool_mean'))
            with open(os.path.join(self.tmp, 'o4', 'r3a_pool_mean', f'{sh["ref"]}.png'), 'rb') as f:
                kept = f.read()
            self.assertEqual(kept, render_png(f'pool mean {sh["ref"]} render'))
            self.assertEqual(r['image_sha256'], hashlib.sha256(kept).hexdigest())

    @needs_band
    def test_pool_start_rows(self):
        """Ruling 1: a pool shot's rows are the runner's own full-episode start (episode.start_calls) of its
        texture and tone: those two first, the start defaults, then the env start rig last; no seed reaches them."""
        EP = R._episode()
        built = R.built_for(MH)
        env = [{'name': n, 'args': kw} for n, kw in EP.ENV.start_calls()]
        eyes = [{'name': n, 'args': kw} for n, kw in EP.EYES.start_defaults(frozenset(built))]
        self.assertEqual([r['name'] for r in env], ['env.set_grey_world'] + ['env.add_light'] * 3)
        self.assertEqual([r['name'] for r in eyes], ['eyes.set_sclera_brightness'])
        for sh in T.pool_screen_shots():
            st = R.pool_start_rows(sh, built)
            skin = R.pool_skin_rows(sh)
            self.assertEqual(st[:2], skin)
            self.assertEqual(st[-4:], env)
            mid = st[2:-4]
            self.assertEqual(mid[-1:], eyes)
            for r in mid[:-1]:                                  # P6b's start defaults are skin rows, never drawn ones
                self.assertTrue(r['name'].startswith('skin.') and r['name'] not in ('skin.set_texture',
                                                                                    'skin.set_tone'), r['name'])
            for seed, eid in ((1, 'another'), (99, f'r3a_pool_mean/{sh["ref"]}')):
                got, _rec = EP.start_calls(seed, eid, [(n, kw) for n, kw in sh['skin']], built=built)
                self.assertEqual([{'name': n, 'args': kw} for n, kw in got], st)
        topo = R.pool_start_rows(None, R.built_for(None))
        self.assertEqual(topo, env)                             # the topo template: the env start alone

    @needs_band
    def test_pool_start_rows_checked(self):
        R.S3_LIFTED = True
        real = R.pool_start_rows
        self.addCleanup(setattr, R, 'pool_start_rows', real)
        R.pool_start_rows = lambda sh, built: real(sh, built) + ([] if sh['ref'] != 'pool_T3_087' else
                                                                 [{'name': 'eyes.set_sclera_brightness',
                                                                   'args': {'gain': 1.1}}])
        self.refused(R.render_pool_mean, sha('pool'), {}, os.path.join(self.tmp, 'o5'), 'CPU', 'P2', smoke=False,
                     template=MH, exc=R.RenderError, want='pool_T3_087: its start rows are not')
        self.assertEqual(Fake.made[0].cells, [('load', 'r3a_pool_mean')])       # refused before any start cell

    def test_a_smoke_only_until_the_lift(self):
        for lifted, t in ((False, None), (False, MH), (True, None)):
            R.S3_LIFTED = lifted
            for flag in (False, None, 1):
                self.refused(R.render_target, self.rec, {}, os.path.join(self.tmp, 'o2'), 'CPU', 'P2', smoke=flag,
                             template=t, exc=R.RenderError, want='production refs (no --smoke) are refused')
                self.refused(R.render_pool_mean, sha('pool'), {}, os.path.join(self.tmp, 'o2'), 'CPU', 'P2',
                             smoke=flag, template=t, exc=R.RenderError, want='production refs (no --smoke) are refused')
        self.assertEqual(Fake.made, [])                             # refused before any session
        R.S3_LIFTED = False
        rows, _tm = R.render_target(self.rec, {}, os.path.join(self.tmp, 'o3'), 'CPU', 'P2', smoke=True)
        self.assertNotIn('dev30600 character', [c[0] for c in Fake.made[0].cells])
        self.assertEqual({(r['character_rows_sha256'], r['smoke']) for r in rows}, {(None, True)})
        prows, _tm = R.render_pool_mean(sha('pool'), {}, os.path.join(self.tmp, 'o3'), 'CPU', 'P2', smoke=True)
        rig = R.pool_start_rows(None, R.built_for(None))
        self.assertEqual([(r['ref'], r['character_rows_sha256'], r['smoke']) for r in prows],
                         [('front_default', T.sha_of(rig), True)])   # the topo template: one render in the env start
        self.assertEqual(Fake.made[1].cells[1:], [('pool mean start', [(r['name'], r['args']) for r in rig]),
                                                  ('pool mean render', 'render')])


@needs_band
class PoolBase(Base):
    def setUp(self):
        super().setUp()
        self.recs = [record(f'dev{30600 + i}', 30600 + i) for i in range(2)]
        for rec in self.recs:
            for sh in rec['shots']:
                sh['h3'] = {'zone': 'front'}                    # render_target reports the drawn zone
        self.bd = PB.block_folder(os.path.join(self.tmp, 'blk'), self.recs)
        self.out = os.path.join(self.tmp, 'scr')
        raw = os.path.join(self.tmp, 'render.png')
        with open(raw, 'wb') as f:
            f.write(unstripped('a render'))
        Fake.png, Fake.made = raw, []
        for n, v in (('Session', Fake), ('S3_LIFTED', True)):
            self.addCleanup(setattr, R, n, getattr(R, n))
            setattr(R, n, v)
        self.ps = os.path.join(self.tmp, 'pool_state.json')
        with open(self.ps, 'wb') as f:
            f.write(b'{"pool": 1}')
        self.pool = {'person_id': M.POOL_MEAN_ID, 'shots': T.pool_screen_shots(),
                     'meta': {'face_state_sha256': T.sha256_file(self.ps), 'recipe_sha256': sha('poolr')}}

    def run_mh(self, **kw):
        for n in ('render_target', 'render_pool_mean'):
            self.assertIs(getattr(R, n).__module__, R.__name__)
        return R.run(os.path.join(self.bd, 'manifest.json'), self.ps, self.out, **kw)

    def rewrite(self, edit):
        """Edit renders.jsonl's rows and re-pin it in the render manifest."""
        rp, mp = os.path.join(self.out, 'renders.jsonl'), os.path.join(self.out, 'screen_manifest.json')
        with open(rp, 'rb') as f:
            rows = [json.loads(ln) for ln in f.read().decode().splitlines()]
        edit(rows)
        data = ''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows).encode()
        with open(rp, 'wb') as f:
            f.write(data)
        with open(mp, 'rb') as f:
            sm = json.loads(f.read())
        sm['renders_sha256'] = hashlib.sha256(data).hexdigest()
        with open(mp, 'wb') as f:
            f.write(json.dumps(sm).encode())


class ScreenPool(PoolBase):
    def test_the_pool_row(self):
        sm, rows = self.run_mh(template=MH)
        self.assertEqual((sm['template'], sm['built']), ('mh:c01', ['face', 'env', 'skin', 'eyes', 'hair', 'camera']))
        hs = [hashlib.sha256(render_png(f'pool mean {sh["ref"]} render')).hexdigest() for sh in self.pool['shots']]
        self.assertEqual(self.ok(R.screen_pool, self.out, self.pool), T.pool_people_row(self.pool, hs))
        self.assertEqual(len(R.screen_people(self.out, self.bd)), 2)        # the people rows from the same folder

    def test_refusals(self):
        self.run_mh(template=MH)
        bad = dict(self.pool, meta=dict(self.pool['meta'], face_state_sha256=sha('x')))
        self.refused(R.screen_pool, self.out, bad, exc=R.RenderError, want='not the pooled mean this render folder')
        self.refused(R.screen_pool, self.out, dict(self.pool, person_id='dev30600'), exc=R.RenderError,
                     want='not the pooled mean this render folder')
        self.refused(R.screen_pool, self.out, dict(self.pool, shots=self.pool['shots'][:-1]), exc=R.RenderError,
                     want='not the screening shots')
        ref = os.path.join(self.out, 'r3a_pool_mean', 'pool_T2_043.png')
        with open(ref, 'rb') as f:
            keep = f.read()
        with open(ref, 'wb') as f:
            f.write(png('another render'))
        self.refused(R.screen_pool, self.out, self.pool, exc=R.RenderError, want="not the row's image_sha256")
        with open(ref, 'wb') as f:
            f.write(unstripped('a render'))
        self.rewrite(lambda rows: next(r for r in rows if r['ref'] == 'pool_T2_043').update(
            image_sha256=hashlib.sha256(unstripped('a render')).hexdigest()))
        self.refused(R.screen_pool, self.out, self.pool, exc=R.RenderError, want="not pngstrip.strip's output")
        with open(ref, 'wb') as f:
            f.write(keep)
        self.rewrite(lambda rows: next(r for r in rows if r['ref'] == 'pool_T2_043').update(
            image_sha256=hashlib.sha256(keep).hexdigest()))
        self.assertEqual(R.screen_pool(self.out, self.pool)['person_id'], M.POOL_MEAN_ID)
        for edit, want in (
                (lambda rows: rows.remove(next(r for r in rows if r['ref'] == 'pool_T4_152')), 'each once'),
                (lambda rows: rows.append(dict(next(r for r in rows if r['ref'] == 'pool_T1_022'))), 'each once'),
                (lambda rows: next(r for r in rows if r['ref'] == 'pool_T3_087').update(
                    character_rows_sha256=sha('x')), 'in its full-episode start rows'),
                (lambda rows: next(r for r in rows if r['ref'] == 'pool_T3_087').update(   # the skin rows alone
                    character_rows_sha256=T.sha_of(R.pool_skin_rows(
                        next(sh for sh in T.pool_screen_shots() if sh['ref'] == 'pool_T3_087')))),
                 'in its full-episode start rows'),
                (lambda rows: next(r for r in rows if r['ref'] == 'pool_T3_087').update(env_status='built'),
                 'in its full-episode start rows')):
            self.rewrite(edit)
            self.refused(R.screen_pool, self.out, self.pool, exc=R.RenderError, want=want)
            shutil.rmtree(self.out)
            Fake.made = []
            self.run_mh(template=MH)

    def test_smoke_and_topo_folders(self):
        self.run_mh(smoke=True, template=MH)
        self.refused(R.screen_pool, self.out, self.pool, exc=R.RenderError, want='a smoke render folder')
        shutil.rmtree(self.out)
        self.run_mh(smoke=True)
        self.rewrite(lambda rows: [r.update(smoke=False) for r in rows])
        mp = os.path.join(self.out, 'screen_manifest.json')
        with open(mp, 'rb') as f:
            sm = json.loads(f.read())
        with open(mp, 'wb') as f:
            f.write(json.dumps(dict(sm, smoke=False)).encode())
        self.refused(R.screen_pool, self.out, self.pool, exc=R.RenderError, want='did not build skin and eyes')
        mp = os.path.join(self.out, 'screen_manifest.json')
        shutil.rmtree(self.out)
        Fake.made = []
        self.run_mh(template=MH)
        for built in (['face', 'env', 'skin', 'camera'], 'face env skin eyes'):
            with open(mp, 'rb') as f:
                sm = json.loads(f.read())
            with open(mp, 'wb') as f:
                f.write(json.dumps(dict(sm, built=built)).encode())
            self.refused(R.screen_pool, self.out, self.pool, exc=R.RenderError, want='did not build skin and eyes')


class SkipPool(PoolBase):
    """--skip-pool (the coordinator's ruling of 17 Nov): a later hold renders only its people when an earlier
    production folder of the same pooled mean, template, tier and device holds the 28 screening shots."""

    def later(self, people='dev30601', **kw):
        out = os.path.join(self.tmp, 'scr2')
        return out, R.run(os.path.join(self.bd, 'manifest.json'), self.ps, out, people=[people], template=MH, **kw)

    def test_a_later_hold_renders_its_people_only(self):
        sm1, _ = self.run_mh(template=MH, people=['dev30600'])
        n_pool = sum(f.template is not None and any(c[0] == 'pool mean start' for c in f.cells) for f in Fake.made)
        self.assertEqual(n_pool, 1)
        Fake.made = []
        out, (sm, rows) = self.later(skip_pool=self.out)
        self.assertEqual(len(Fake.made), 1)                          # one session: the person's, no pooled mean
        self.assertFalse(any(r['person_id'] == 'r3a_pool_mean' for r in rows))
        self.assertNotIn('r3a_pool_mean', sm['timings'])
        self.assertEqual(sm.get('pool_from'), {'screen_manifest_sha256': T.sha256_file(
            os.path.join(self.out, 'screen_manifest.json')), 'renders_sha256': sm1['renders_sha256'], 'n_rows': 28})
        self.assertEqual([r['person_id'] for r in R.screen_people(out, self.bd)], ['dev30601'])
        self.refused(R.screen_pool, out, self.pool, exc=R.RenderError, want='skipped the pooled mean')
        self.assertEqual(R.screen_pool(self.out, self.pool)['person_id'], M.POOL_MEAN_ID)
        sm0, _ = R.run(os.path.join(self.bd, 'manifest.json'), self.ps, os.path.join(self.tmp, 'scr3'),
                       people=['dev30601'], template=MH)
        self.assertNotIn('pool_from', sm0)                           # the default renders the pooled mean
        self.assertIn('r3a_pool_mean', sm0['timings'])

    def test_refusals(self):
        self.run_mh(template=MH, people=['dev30600'])
        mp = os.path.join(self.out, 'screen_manifest.json')
        with open(mp, 'rb') as f:
            keep_sm = f.read()

        def refuses(want, **kw):
            Fake.made = []
            with self.assertRaises(R.RenderError) as cm:
                self.later(**kw)
            self.assertIn(want, str(cm.exception))
            self.assertEqual(Fake.made, [])                          # refused before any session
            self.assertFalse(os.path.exists(os.path.join(self.tmp, 'scr2', 'screen_manifest.json')))
        refuses('never with --smoke', skip_pool=self.out, smoke=True)
        refuses('no readable screen_manifest', skip_pool=os.path.join(self.tmp, 'nothing'))
        refuses('its tier is not', skip_pool=self.out, tier='P1')
        refuses('its device is not', skip_pool=self.out, device='CPU')
        with open(self.ps, 'wb') as f:
            f.write(b'{"pool": 2}')
        refuses('its pool_mean_state_sha256 is not', skip_pool=self.out)
        with open(self.ps, 'wb') as f:
            f.write(b'{"pool": 1}')
        for k, v in (('template', 'mh:c02'), ('built', ['face', 'env', 'camera']), ('smoke', True),
                     ('version', 'r3a_render_v2')):
            with open(mp, 'wb') as f:
                f.write(json.dumps(dict(json.loads(keep_sm), **{k: v})).encode())
            refuses('--skip-pool refused', skip_pool=self.out)
        with open(mp, 'wb') as f:
            f.write(json.dumps(dict(json.loads(keep_sm), pool_from={'n_rows': 28})).encode())
        refuses('skipped the pooled mean itself', skip_pool=self.out)
        with open(mp, 'wb') as f:
            f.write(keep_sm)
        for edit, want in (
                (lambda rows: rows.append(dict(next(r for r in rows if r['ref'] == 'pool_T4_152'))), 'each once'),
                (lambda rows: rows.remove(next(r for r in rows if r['ref'] == 'pool_T4_152')), 'each once'),
                (lambda rows: next(r for r in rows if r['ref'] == 'pool_T3_087').update(env_status='built'),
                 'full-episode start rows'),
                (lambda rows: next(r for r in rows if r['ref'] == 'pool_T3_087').update(
                    character_rows_sha256=sha('other rows')), 'full-episode start rows'),
                (lambda rows: next(r for r in rows if r['ref'] == 'pool_T3_087').update(
                    image_sha256=sha('x')), "not the row's image_sha256")):
            self.rewrite(edit)
            refuses(want, skip_pool=self.out)
            shutil.rmtree(self.out)
            Fake.made = []
            self.run_mh(template=MH, people=['dev30600'])
        os.remove(os.path.join(self.out, 'r3a_pool_mean', 'pool_T1_022.png'))
        refuses('cannot be read', skip_pool=self.out)


class CodeNote(PoolBase):
    """--code-note (coordinator): the manifest records the code a folder rendered with, {base_commit,
    worker_fix_commit, worker_fix_diff_sha256, episode_version} with the backend's worker.py sha256."""

    NOTE = {'base_commit': '744a3f9', 'worker_fix_commit': 'abcdef1', 'worker_fix_diff_sha256': 'a' * 64}

    def note(self, **over):
        p = os.path.join(self.tmp, f'code_note_{len(os.listdir(self.tmp))}.json')
        with open(p, 'w') as f:
            json.dump(dict(dict(self.NOTE, episode_version=R._episode().VERSION), **over), f)
        return p

    def test_the_manifest_records_the_code(self):
        code = R.code_note(self.note())
        sm, _rows = self.run_mh(template=MH, code=code)
        want = dict(self.NOTE, episode_version=R._episode().VERSION,
                    worker_sha256=R.sha256_file(R._imports()[0].WORKER_PY))
        self.assertEqual(sm.get('code'), want)
        with open(os.path.join(self.out, 'screen_manifest.json'), 'rb') as f:
            self.assertEqual(json.loads(f.read()).get('code'), want)

    def test_no_note_no_code(self):
        sm, _rows = self.run_mh(template=MH)
        self.assertNotIn('code', sm)

    def test_note_refusals(self):
        for name, p, want in (
                ('unreadable', os.path.join(self.tmp, 'none.json'), 'not a readable JSON'),
                ('a key short', self.note(base_commit=None), 'commits are hex'),
                ('another key', self.note(extra='x'), 'is exactly'),
                ('a commit not hex', self.note(worker_fix_commit='HEAD'), 'commits are hex'),
                ('a diff sha not 64 hex', self.note(worker_fix_diff_sha256='a' * 63), '64 hex'),
                ('another episode version', self.note(episode_version='episode_m1_v0'), 'not this tree')):
            with self.subTest(name), self.assertRaisesRegex(R.RenderError, want):
                R.code_note(p)
        with open(self.note(), 'rb') as f:
            obj = json.loads(f.read())
        del obj['base_commit']
        p = os.path.join(self.tmp, 'short.json')
        with open(p, 'w') as f:
            json.dump(obj, f)
        with self.assertRaisesRegex(R.RenderError, 'is exactly'):
            R.code_note(p)

    def test_run_refuses_a_code_record_of_another_worker(self):
        code = dict(R.code_note(self.note()), worker_sha256='0' * 64)
        with self.assertRaisesRegex(R.RenderError, 'this tree\'s worker.py'):
            self.run_mh(template=MH, code=code)
        self.assertEqual(Fake.made, [])
        for n in ('renders.jsonl', R.SHOT_RECORDS, 'screen_manifest.json'):
            self.assertFalse(os.path.exists(os.path.join(self.out, n)), n)


class ShotRecords(PoolBase):
    """shot_records.jsonl (P24c's row form): run() writes one row per image, {image_sha256 of the
    stored bytes, person_id (the pooled mean's POOL_MEAN_ID), shot (the ref), record (the worker's img['shot'] as
    returned)}, canonical compact lines, pinned in the manifest; a record P24c's full tasks cannot use stops the hold
    at that render; the write-time cross-check against the shot summary; shot_records() reads it back or refuses."""

    def setUp(self):
        super().setUp()
        for n in ('shot_of', 'same_bytes'):
            self.addCleanup(setattr, Fake, n, getattr(Fake, n))

    def nothing_written(self, out=None):
        out = out or self.out
        for n in ('renders.jsonl', R.SHOT_RECORDS, 'screen_manifest.json'):
            self.assertFalse(os.path.exists(os.path.join(out, n)), n)

    def test_the_folder_holds_each_images_full_record(self):
        sm, rows = self.run_mh(template=MH)
        with open(os.path.join(self.out, R.SHOT_RECORDS), 'rb') as f:
            data = f.read()
        self.assertEqual(sm['shot_records_sha256'], hashlib.sha256(data).hexdigest())
        lines = data.split(b'\n')
        self.assertEqual(lines[-1], b'')
        recs = [json.loads(ln) for ln in lines[:-1]]
        self.assertEqual(len(recs), len(rows))
        self.assertEqual(sm['n_shot_records'], len(rows))
        for ln, r in zip(lines[:-1], recs):
            self.assertEqual(ln, json.dumps(r, sort_keys=True, separators=(',', ':')).encode())
            self.assertEqual(sorted(r), ['image_sha256', 'person_id', 'record', 'shot'])
        by = {r['image_sha256']: r for r in recs}
        self.assertEqual(len(by), len(recs))
        for row in rows:                                    # the record is the worker's, as returned
            self.assertNotIn('_record', row)
            r = by[row['image_sha256']]
            pid = M.POOL_MEAN_ID if row['person_id'] == 'r3a_pool_mean' else row['person_id']
            label = f'pool mean {row["ref"]} render' if row['person_id'] == 'r3a_pool_mean' else \
                f'{row["person_id"]} {row["ref"]} render'
            self.assertEqual((r['person_id'], r['shot'], r['record']), (pid, row['ref'], full_shot(label)))
        with open(os.path.join(self.out, 'renders.jsonl'), 'rb') as f:
            self.assertNotIn(b'_record', f.read())              # renders.jsonl holds no record
        g14 = [(p['person_id'], s['shot'], s['image_sha256']) for p in R.screen_people(self.out, self.bd)
               for s in p['shots']]
        pr = R.screen_pool(self.out, self.pool)
        g14 += [(pr['person_id'], s['shot'], s['image_sha256']) for s in pr['shots']]
        self.assertEqual(sorted(g14), sorted((r['person_id'], r['shot'], r['image_sha256']) for r in recs))
        self.assertEqual(R.shot_records(self.out), recs)

    def test_a_record_p24c_cannot_use_stops_the_hold_at_that_render(self):
        PC = R._camera()
        cases = {
            'no record': (None, 'returned no shot record'),
            'another version': (dict(version='shot_m0'), 'is not shot_m1_v1'),
            'no projection': (dict(projection=None), 'mm_per_px_face_ctr'),
            'a zero scale': (dict(projection={'mm_per_px_face_ctr': 0}), 'mm_per_px_face_ctr'),
            'a bool scale': (dict(projection={'mm_per_px_face_ctr': True}), 'mm_per_px_face_ctr'),
            'no res': (dict(res=None), 'res [width, height]'),
            'a short res': (dict(res=[768]), 'res [width, height]'),
            'a float res': (dict(res=[768.0, 1024]), 'res [width, height]'),
        }
        for k in PC.MATCH_NEED:
            cases[f'no {k}'] = ('drop:' + k, 'is not shot_m1_v1' if k == 'version' else 'prim/camera.MATCH_NEED')
        for name, (over, want) in cases.items():
            with self.subTest(name):
                def shot_of(label, over=over):
                    if over is None:
                        return None
                    rec = full_shot(label)
                    if isinstance(over, str):
                        rec.pop(over.split(':', 1)[1])
                    else:
                        rec.update(over)
                    return rec
                Fake.shot_of, Fake.made = staticmethod(shot_of), []
                shutil.rmtree(self.out, ignore_errors=True)
                self.refused(self.run_mh, template=MH, exc=R.RenderError, want=want)
                renders = [c for f in Fake.made for c in f.cells if c[1] == 'render']
                self.assertEqual(len(renders), 1)               # stopped at its first render
                self.nothing_written()

    def test_the_pooled_means_records_stop_at_its_first_render(self):
        Fake.shot_of = staticmethod(lambda label: full_shot(label, res=None) if label.startswith('pool mean')
                                    else full_shot(label))
        self.refused(self.run_mh, template=MH, exc=R.RenderError, want='pool mean pool_T1_022: the shot record')
        pool = [c for f in Fake.made for c in f.cells if c[1] == 'render' and c[0].startswith('pool mean')]
        self.assertEqual(len(pool), 1)
        self.nothing_written()

    def test_json_and_r1_refusals_write_nothing(self):
        for name, over, want in (('NaN', dict(ev_meter=float('nan')), 'not JSON (or holds NaN)'),
                                 ('a label key', dict(face={'source': 'x', 'age': 'young'}), 'R-1'),
                                 ('a value JSON changes', dict(ev=(0.5,)), 'disagrees with the row')):
            with self.subTest(name):
                Fake.shot_of, Fake.made = staticmethod(lambda label, over=over: full_shot(label, **over)), []
                shutil.rmtree(self.out, ignore_errors=True)
                self.refused(self.run_mh, template=MH, exc=R.RenderError, want=want)
                self.nothing_written()

    def test_the_summary_cross_check(self):
        rec = full_shot('x')
        row = {'person_id': 'dev30600', 'ref': 'ref1', 'image_sha256': sha('img'), 'summary': R.shot_summary(rec)}
        self.assertEqual(R.shot_record_row(row, rec), {'image_sha256': sha('img'), 'person_id': 'dev30600',
                                                       'shot': 'ref1', 'record': rec})
        pool = dict(row, person_id='r3a_pool_mean')
        self.assertEqual(R.shot_record_row(pool, rec)['person_id'], M.POOL_MEAN_ID)
        for k in R.SUMMARY_CHECKED:
            with self.subTest(k):
                bad = dict(row, summary=dict(row['summary'], **{k: 'other'}))
                self.refused(R.shot_record_row, bad, rec, exc=R.RenderError, want=f'shot summary ({k})')
                gone = dict(row, summary={x: v for x, v in row['summary'].items() if x != k})
                self.refused(R.shot_record_row, gone, rec, exc=R.RenderError, want=f'shot summary ({k})')
        for k, v in (('image_sha256', 'abc'), ('ref', ''), ('person_id', None)):
            with self.subTest(k):
                self.refused(R.shot_record_row, dict(row, **{k: v}), rec, exc=R.RenderError,
                             want='no image sha256, person or ref')

    def test_two_images_of_one_sha_refuse(self):
        Fake.same_bytes = True
        self.refused(self.run_mh, template=MH, exc=R.RenderError, want='the same sha256')
        self.nothing_written()

    def test_written_once(self):
        os.makedirs(self.out)
        with open(os.path.join(self.out, R.SHOT_RECORDS), 'wb') as f:
            f.write(b'')
        self.refused(self.run_mh, template=MH, exc=R.RenderError, want='shot_records.jsonl exists in --out')
        self.assertEqual(Fake.made, [])                         # refused before any session

    def test_the_reader_refuses(self):
        self.run_mh(template=MH)
        sp, mp = os.path.join(self.out, R.SHOT_RECORDS), os.path.join(self.out, 'screen_manifest.json')
        with open(sp, 'rb') as f:
            keep = f.read()
        with open(mp, 'rb') as f:
            keep_sm = f.read()

        def put(lines, pin=True):
            data = b''.join(lines)
            with open(sp, 'wb') as f:
                f.write(data)
            sm = json.loads(keep_sm)
            if pin:
                sm['shot_records_sha256'] = hashlib.sha256(data).hexdigest()
            with open(mp, 'wb') as f:
                f.write(json.dumps(sm).encode())
        rows = [ln + b'\n' for ln in keep.split(b'\n')[:-1]]
        r0 = json.loads(rows[0])
        line = lambda r: json.dumps(r, sort_keys=True, separators=(',', ':')).encode() + b'\n'
        cases = (
            (rows, False, None),                                                   # unchanged: passes
            ([rows[0][:-2] + b' }\n'] + rows[1:], True, "P24c's row form"),
            (rows[1:], True, 'one row per render row'),
            (rows + [rows[0]], True, 'one row per render row'),
            ([line(dict(r0, extra=1))] + rows[1:], True, "P24c's row form"),
            ([line(dict(r0, record={k: v for k, v in r0['record'].items() if k != 'projection'}))] + rows[1:], True,
             'mm_per_px_face_ctr'),
            ([line(dict(r0, shot='refX'))] + rows[1:], True, 'one row per render row'),
            ([line(dict(r0, person_id='r3a_pool_mean'))] + rows[1:], True, 'one row per render row'),
            (rows[:-1] + [rows[-1][:-1]], True, 'the last line is torn'),
            ([rows[0].replace(b'record', b'recorx', 1)] + rows[1:], False, 'shot_records_sha256'),
        )
        for lines, pin, want in cases:
            with self.subTest(want):
                put(lines, pin)
                if want is None:
                    self.assertEqual(len(R.shot_records(self.out)), len(rows))
                else:
                    self.refused(R.shot_records, self.out, exc=R.RenderError, want=want)
        os.remove(sp)
        with open(mp, 'wb') as f:
            f.write(keep_sm)
        self.refused(R.shot_records, self.out, exc=R.RenderError, want='no readable shot_records.jsonl')
        os.symlink(os.path.join(self.tmp, 'elsewhere.jsonl'), sp)
        with open(os.path.join(self.tmp, 'elsewhere.jsonl'), 'wb') as f:
            f.write(keep)
        self.refused(R.shot_records, self.out, exc=R.RenderError, want='no readable shot_records.jsonl')


class People(Base):
    ORDER = (30605, 30600, 30603, 30601, 30602, 30604, 30606, 30607)    # the manifest's order, not id order

    def make(self, ks=ORDER, fail=()):
        """A draw folder of people dev<k> in the order of ks; the gate PASS for each but those in fail."""
        self.rf, _run = self.claim()
        self.L = T.Ledger(DEV, self.rf, self.ledger)
        self.recs = [record(f'dev{k}', k) for k in ks]
        self.bd = PB.block_folder(os.path.join(self.tmp, 'blk'), self.recs)
        self.g = self.gate([row(r, 'FAIL' if r['k'] in fail else 'PASS') for r in self.recs])
        return self.bd

    def spy(self):
        seen, real = [], self.g.check

        def check(kind, subject):
            seen.append((subject['person_id'], list(subject['image_sha256'])))
            return real(kind, subject)
        self.g.check = check
        return seen

    def table(self, released):
        path, tsha = T.target_table(self.bd, self.g, self.L, {f'dev{k}': refs(k) for k in released})
        return TT.TargetTable(path, tsha)

    def given(self, *a, **kw):
        """people(*a, **kw), whose refusal is a test failure (the call must give its people)."""
        try:
            return T.people(*a, **kw)
        except Exception as e:                    # noqa: BLE001 - any refusal fails the test
            self.fail(f'refused: {type(e).__name__}: {str(e)[:200]}')

    def test_n_spares(self):
        for n, s in ((1, 1), (4, 1), (5, 1), (6, 2), (25, 5), (100, 20), (150, 30)):
            self.assertEqual(T.n_spares(n), s)
        self.assertEqual([T.n_spares(n) for n in range(1, 401)], [-(-n // 5) for n in range(1, 401)])

    def test_small_in_manifest_order(self):
        self.make(fail=(30602,))
        PB.SG.refuse('dev30604', 'face_overlap', 'p26a test', ledger_path=self.ledger)
        msg = self.refused(T.people, 'small', self.bd, 7, self.g, self.L, exc=T.TargetError,
                           want='6 admissible people in the block, fewer than n = 7; not admitted: 1 by split_guard, 1 '
                                'by the gate, 0 not in the target table')
        self.assertIn('(first: dev30602: verdict FAIL', msg)                    # the manifest's first refusal
        skipped = {'split_guard': 1, 'gate': 1, 'table': 0}
        seen = self.spy()
        out = T.people('small', self.bd, 4, self.g, self.L)
        self.assertEqual(out, {'list': ['dev30605', 'dev30600', 'dev30603', 'dev30601'], 'spares': ['dev30606'],
                               'spares_short': 0, 'skipped': skipped})
        self.assertEqual({tuple(im) for _p, im in seen}, {()})                  # no image handed out
        self.assertEqual(T.people('small', self.bd, 4, self.g, self.L), out)      # deterministic
        self.assertEqual(T.people('small', self.bd, 1, self.g, self.L),
                         {'list': ['dev30605'], 'spares': ['dev30600'], 'spares_short': 0, 'skipped': skipped})
        self.assertEqual(T.people('small', self.bd, 5, self.g, self.L),
                         {'list': ['dev30605', 'dev30600', 'dev30603', 'dev30601', 'dev30606'],
                          'spares': ['dev30607'], 'spares_short': 0, 'skipped': skipped})
        self.assertEqual(self.given('small', self.bd, 6, self.g, self.L),        # exactly n: the spares run short
                         {'list': ['dev30605', 'dev30600', 'dev30603', 'dev30601', 'dev30606', 'dev30607'],
                          'spares': [], 'spares_short': 2, 'skipped': skipped})

    def test_spares_run_short(self):
        ks = tuple(range(30600, 30620))
        self.make(ks=ks, fail=(30610,))                                         # 19 admissible
        out = self.given('small', self.bd, 12, self.g, self.L)                  # more than n + n_spares(n)
        self.assertEqual((out['list'][-1], out['spares'], out['spares_short']),
                         ('dev30612', ['dev30613', 'dev30614', 'dev30615'], 0))
        out = self.given('small', self.bd, 16, self.g, self.L)                  # n + 3 of n + 4
        self.assertEqual(out, {'list': [f'dev{k}' for k in ks[:17] if k != 30610],
                               'spares': ['dev30617', 'dev30618', 'dev30619'], 'spares_short': 1,
                               'skipped': {'split_guard': 0, 'gate': 1, 'table': 0}})
        self.assertEqual(len(out['list']), 16)
        self.assertEqual(out['list'][-1], 'dev30616')
        out = self.given('small', self.bd, 19, self.g, self.L)                  # exactly n
        self.assertEqual((len(out['list']), out['spares'], out['spares_short']), (19, [], 4))
        self.refused(T.people, 'small', self.bd, 20, self.g, self.L, exc=T.TargetError,
                     want='19 admissible people in the block, fewer than n = 20; not admitted: 0 by split_guard, 1 by '
                          'the gate, 0 not in the target table')

    @needs_builder
    def test_full_from_the_table(self):
        self.make(ks=(30600, 30601, 30602, 30603, 30604, 30605, 30606))
        tab = self.table((30600, 30601, 30603, 30604, 30605, 30606))           # dev30602 is not released
        PB.SG.refuse('dev30604', 'face_overlap', 'p26a test', ledger_path=self.ledger)
        self.refused(T.people, 'full', self.bd, 6, self.g, self.L, table=tab, exc=T.TargetError,
                     want='5 admissible people in the block, fewer than n = 6; not admitted: 1 by split_guard, 0 by '
                          'the gate, 1 not in the target table')
        seen = self.spy()
        out = T.people('full', self.bd, 4, self.g, self.L, table=tab)
        skipped = {'split_guard': 1, 'gate': 0, 'table': 1}
        self.assertEqual(out, {'list': ['dev30600', 'dev30601', 'dev30603', 'dev30605'], 'spares': ['dev30606'],
                               'spares_short': 0, 'skipped': skipped})
        self.assertEqual(self.given('full', self.bd, 5, self.g, self.L, table=tab),     # exactly n
                         {'list': ['dev30600', 'dev30601', 'dev30603', 'dev30605', 'dev30606'], 'spares': [],
                          'spares_short': 1, 'skipped': skipped})
        self.assertEqual(dict(seen)['dev30600'], [r['image_sha256'] for r in tab.row('dev30600')['refs']])
        self.assertEqual(dict(seen)['dev30600'], [sha('img30600_0'), sha('img30600_1')])
        self.assertNotIn('dev30602', dict(seen))
        self.assertEqual(T.people('small', self.bd, 4, self.g, self.L),            # both kinds may list a person
                         {'list': ['dev30600', 'dev30601', 'dev30602', 'dev30603'], 'spares': ['dev30605'],
                          'spares_short': 0, 'skipped': {'split_guard': 1, 'gate': 0, 'table': 0}})
        with open(os.path.join(self.bd, 'dev30602', 'state.json'), 'wb') as f:   # not released, still checked
            f.write(b'another face')
        self.refused(T.people, 'full', self.bd, 1, self.g, self.L, table=tab, exc=T.TargetError,
                     want="state.json is not the record's")

    @needs_builder
    def test_full_table_checks(self):
        self.make(ks=(30600, 30601, 30602))
        tab = self.table((30600, 30601))
        for t in (None, 'target_table.json', tab.obj):
            self.refused(T.people, 'full', self.bd, 1, self.g, self.L, table=t, exc=T.TargetError,
                         want='full targets come only from')
        self.refused(T.people, 'small', self.bd, 1, self.g, self.L, table=tab, exc=T.TargetError, want='pass no table')
        bd2 = PB.block_folder(os.path.join(self.tmp, 'blk2'), self.recs)            # the same manifest bytes
        self.refused(T.people, 'full', bd2, 1, self.g, self.L, table=tab, exc=T.TargetError,
                     want="not this draw folder's")
        g2 = self.gate([row(r) for r in self.recs] + [row(record('dev30609', 30609))])
        self.refused(T.people, 'full', self.bd, 1, g2, self.L, table=tab, exc=T.TargetError,
                     want='another G14 table or report')
        self.assertEqual(T.people('full', self.bd, 1, self.g, self.L, table=tab),
                         {'list': ['dev30600'], 'spares': ['dev30601'], 'spares_short': 0,
                          'skipped': {'split_guard': 0, 'gate': 0, 'table': 1}})
        mp = os.path.join(self.bd, 'manifest.json')
        with open(mp, 'rb') as f:
            mfst = json.loads(f.read())
        with open(mp, 'wb') as f:                                      # the same people, other bytes
            f.write(json.dumps(mfst, indent=1).encode())
        self.refused(T.people, 'full', self.bd, 1, self.g, self.L, table=tab, exc=T.TargetError,
                     want="not this draw folder's")

    def test_refusals(self):
        self.make()
        for k in ('Full', None, 'train', ''):
            self.refused(T.people, k, self.bd, 1, self.g, self.L, exc=T.TargetError, want='is not one of full, small')
        for n in (0, -1, True, 2.0, '3', None):
            self.refused(T.people, 'small', self.bd, n, self.g, self.L, exc=T.TargetError, want='whole number')
        self.refused(T.people, 'small', self.bd, 1, None, self.L, exc=G.GateRefused, want='people needs the')
        self.refused(T.people, 'small', self.bd, 1, self.g, None, want="ledger of the draw folder's own block")
        L2 = T.Ledger(PB.TRN, self.rf, self.ledger)
        self.refused(T.people, 'small', self.bd, 1, self.g, L2, want="ledger of the draw folder's own block")
        self.assertEqual(T.people('small', self.bd, 1, self.g, self.L)['list'], ['dev30605'])
        last = os.path.join(self.bd, 'dev30607', 'state.json')            # anyone's tampered file refuses
        with open(last, 'wb') as f:
            f.write(b'another face')
        self.refused(T.people, 'small', self.bd, 1, self.g, self.L, exc=T.TargetError,
                     want="state.json is not the record's")
        with open(last, 'wb') as f:
            f.write(b'face30607')
        with open(os.path.join(self.bd, T.STOP_FILE), 'wb') as f:
            f.write(b'{}')
        self.refused(T.people, 'small', self.bd, 1, self.g, self.L, exc=T.BlockStopped, want='stop marker')

    def test_folder_refusals(self):
        rf, _run = self.claim()
        L = T.Ledger(DEV, rf, self.ledger)
        recs = [record(f'dev{k}', k) for k in (30600, 30601, 30602)]
        g = self.gate([row(r) for r in recs])
        nfu = PB.block_folder(os.path.join(self.tmp, 'nfu'), recs[:2] + [dict(recs[2], not_for_use='x')])
        self.refused(T.people, 'small', nfu, 1, g, L, exc=T.TargetError, want='not_for_use')
        dup = PB.block_folder(os.path.join(self.tmp, 'dup'), recs)
        mp = os.path.join(dup, 'manifest.json')
        with open(mp, 'rb') as f:
            mfst = json.loads(f.read())
        mfst['people'].append(dict(mfst['people'][0]))
        with open(mp, 'wb') as f:
            f.write(T.canon(mfst))
        self.refused(T.people, 'small', dup, 1, g, L, exc=T.TargetError, want='lists a person twice')

    @needs_builder
    def test_label_free(self):
        self.make()
        tab = self.table(self.ORDER)
        opened = opens(lambda: (T.people('small', self.bd, 2, self.g, self.L),
                                T.people('full', self.bd, 2, self.g, self.L, table=tab)))
        self.assertIn(os.path.join(os.path.realpath(self.bd), 'dev30603', 'target.json'), opened)
        self.assertEqual([R.label_kind(p) for p in opened if R.label_kind(p)], [])
        roots = (os.path.realpath(self.tmp) + os.sep, os.path.realpath(ROOT) + os.sep)
        self.assertEqual([p for p in opened if not p.startswith(roots)], [])


def sha256_of(b):
    return hashlib.sha256(b).hexdigest()


class ReleaseIntoRunner(Base):
    """p24c_f1 (17 Nov ruling (b1)): release_target's refs go into a full r3a spec as they are. Each ref's 'shot' is its
    G14 label (its record shot's ref name), so the runner takes a ref whose image_id is that label: r3a_prebegin admits
    the bundle (the label rule, each file against its image_sha256, the same people gate release_target used, which
    screened each image as that ref) and reads each ref's shot record from the run's pinned shot records file by the
    ref's image_sha256. A released ref whose image_id is not its label is refused by the spec check."""

    def gate_files(self, name, rows):
        raw = ''.join(json.dumps(r, sort_keys=True, separators=(',', ':')) + '\n' for r in rows).encode()
        tp = os.path.join(self.tmp, name + '.jsonl')
        with open(tp, 'wb') as f:
            f.write(raw)
        rraw = json.dumps({'go': True, 'dry_run': False, 'table_sha256': sha256_of(raw)}).encode()
        rp = os.path.join(self.tmp, name + '_report.json')
        with open(rp, 'wb') as f:
            f.write(rraw)
        return tp, sha256_of(raw), rp, sha256_of(rraw)

    def test_release_refs_run_in_a_full_spec(self):
        import runner.episode as RE
        import runner.r3a_pins as PINS
        from PIL import Image
        (rec,) = self.setup_block(n=1)
        refs = []
        for i, s in enumerate(rec['shots']):
            p = os.path.join(self.tmp, s['ref'] + '.png')
            Image.new('RGB', (48, 64), (90 + 40 * i, 60, 30)).save(p)
            with open(p, 'rb') as f:
                refs.append({'image_id': s['ref'], 'view': 'front', 'size': [48, 64], 'file': p, 'shot': s['ref'],
                             'image_sha256': sha256_of(f.read())})
        people = self.gate_files('people', [dict(row(rec), shots=[
            {'shot': r['shot'], 'image_sha256': r['image_sha256'], 'verdict': 'PASS'} for r in refs])])
        g = G.Gate(*people)
        bundle = self.ok(T.release_target, rec, refs, g, self.L, self.bd)
        self.assertEqual([r['shot'] for r in bundle['refs']], ['ref1', 'ref2'])
        state = os.path.join(self.tmp, 'pool_state.json')
        with open(state, 'wb') as f:
            f.write(b'pooled mean stand-in')
        with open(state, 'rb') as f:
            ssha = sha256_of(f.read())
        pool = self.gate_files('pool', [PB.pool_row(face=ssha)])
        records = {r['image_id']: {**{k: 'standin' for k in RE.SHOT_RECORD_NEED}, 'version': RE.SHOT_RECORD_VERSION,
                                   'projection': {'mm_per_px_face_ctr': 0.25}, 'res': [48, 64]} for r in refs}
        raw = ''.join(json.dumps({'image_sha256': r['image_sha256'], 'person_id': rec['person_id'], 'shot': r['shot'],
                                  'record': records[r['image_id']]}, sort_keys=True, separators=(',', ':')) + '\n'
                      for r in refs).encode()
        sp = os.path.join(self.tmp, 'shot_records.jsonl')
        with open(sp, 'wb') as f:
            f.write(raw)
        stand = dict(PREREG_R3A_SHA256='3' * 64, LICENCE_TAG_R3A=M.LICENCE_TAG,
                     SYSTEM_PINS_R3A={'system_code.txt': '0' * 64}, K_TABLE_R3A_SHA256=None)
        with mock.patch.multiple(PINS, **stand):
            cfg = RE.RunConfig('p24-test', 'stub', 1, 'x', mode='r3a', people_table=people[0],
                               people_table_sha256=people[1], people_report=people[2], people_report_sha256=people[3],
                               pool_table=pool[0], pool_table_sha256=pool[1], pool_report=pool[2],
                               pool_report_sha256=pool[3], groom_builder=RE.GROOM_BUILDER_R3A,
                               start_face={'state': state, 'sha256': ssha, 'recipe_sha256': sha('poolr')},
                               shot_records={'path': sp, 'sha256': sha256_of(raw)})
        spec = {'task_id': 'f1_release', 'kind': 'full', 'family': 'face_delta', 'form': 'code',
                'template': 'mh:standin', 'refs': bundle['refs'], 'meta': bundle['meta'], 'setup': [],
                'opening': [{'user': 'match the reference'}], 'start_seed': 7,
                'start_face': {'library': F.LIBRARY_NAME, 'id': F.POOL_MEAN_FACE, 'sha256': ssha}}
        self.assertEqual(RE.spec_problems(spec), [])
        pre = self.ok(RE.r3a_prebegin, spec, cfg)
        self.assertEqual(pre['shots'], records)
        self.assertEqual(sorted(pre['images']), ['ref1', 'ref2'])
        self.assertEqual(RE.episode_refs(spec['refs'], pre), [dict(r, shot=records[r['image_id']]) for r in refs])
        other = [dict(r, image_id=f'img_{i}') for i, r in enumerate(bundle['refs'])]     # an id that is not the label
        self.assertEqual(len(RE.spec_problems(dict(spec, refs=other))), 2)


class FakeDetails:
    """backend.Details' shape: items capped at cap, n counts every one added."""

    def __init__(self, cap=10):
        self.items, self.n, self.cap = [], 0, cap

    def add(self, where, detail, typ='SkinLibError'):
        self.n += 1
        if len(self.items) < self.cap:
            self.items.append({'ref': f'd{self.n}', 'where': where, 'type': typ, 'detail': detail})


class RefusalDetails(unittest.TestCase):
    """A refused call leaves the backend's details in the hold's log, scrubbed (coordinator, 17 Nov: h3's stop on
    dev30610's skin.set_texture, ref d1, left no evidence)."""

    def test_scrub_detail(self):
        t = R.scrub_detail('a\n  b /data/x/y/i119/s1/basecolor.png sha of maps.json, near studio_09_4k here',
                           hdri=('studio_09', 'studio_09_4k'))
        self.assertEqual(t, 'a b <path> sha of <file>, near <hdri id> here')
        self.assertEqual(len(R.scrub_detail('x' * 1000)), R.DETAIL_CHARS)
        self.assertNotIn('/', R.scrub_detail('see ~/a/b and /c'))

    def test_details_since_the_mark(self):
        self.assertEqual((R.detail_mark(None), R.refusal_details(None, (0, 0))), ((0, 0), []))
        d = FakeDetails(cap=3)
        d.add('old', 'before the cell')
        mark = R.detail_mark(d)
        self.assertEqual(mark, (1, 1))
        d.add('skin.set_texture skin', "skin library: set i119/s1 (T2_medium) basecolor: i119/s1/a.png sha256 0123 "
                                       "is not its manifest's 4567")
        d.add('materialize skin', 'second')
        d.add('materialize skin', 'third, past the cap')
        lines = R.refusal_details(d, mark)
        self.assertEqual(len(lines), 3, lines)
        self.assertTrue(lines[0].startswith('d2 skin.set_texture skin SkinLibError: skin library: set i119'), lines)
        self.assertIn("is not its manifest's 4567", lines[0])
        self.assertNotIn('/', lines[0])
        self.assertEqual(lines[1:], ['d3 materialize skin SkinLibError: second',
                                     "1 more details were not kept (the backend's detail cap)"])

    def session(self, d, handle, end):
        class Server:
            def begin(self, label, client=None):
                pass

        srv = Server()
        srv.handle = handle
        s = R.Session.__new__(R.Session)
        s.server, s.tok, s.backend, s.end = srv, 'tok', types.SimpleNamespace(details=d), end
        return s

    def test_a_refused_call_carries_and_logs_its_details(self):
        d = FakeDetails()
        d.add('earlier', 'an older refusal')

        def handle(n, kw, client=None):
            d.add(f'{n} skin', 'the set /data/lib/i1/s0/x.png failed near hdri_sky_1')
            return {'error': f'{n}: refused (ref d{d.n})'}
        s = self.session(d, handle, lambda ok: {'ok': ok})
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(R.RenderError) as cm:
            s.cell('dev1 character', [('skin.set_texture', {'index': 1}), ('env.set_hdri', {'hdri_id': 'hdri_sky_1'})])
        want = ['d2 skin.set_texture skin SkinLibError: the set <path> failed near <hdri id>']
        self.assertEqual(str(cm.exception), 'dev1 character: skin.set_texture refused: skin.set_texture: refused '
                                            '(ref d2)')
        self.assertEqual(getattr(cm.exception, 'details', None), want)
        self.assertEqual(err.getvalue(), f'refusal detail: {want[0]}\n')

    def test_a_cell_undone_at_commit_carries_its_details(self):
        d = FakeDetails()

        def end(ok):
            d.add('materialize skin', 'boom')
            return {'ok': False, 'notes': ['undone']}
        s = self.session(d, lambda n, kw, client=None: {'ok': 1}, end)
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(R.RenderError) as cm:
            s.cell('dev1 character', [('skin.set_texture', {'index': 1})])
        self.assertTrue(str(cm.exception).startswith('dev1 character: the cell did not commit'), str(cm.exception))
        self.assertEqual(getattr(cm.exception, 'details', None), ['d1 materialize skin SkinLibError: boom'])
        self.assertEqual(err.getvalue(), 'refusal detail: d1 materialize skin SkinLibError: boom\n')


class Alone(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(TT.LIBRARY, F.LIBRARY_NAME)
        self.assertEqual(TT.TEST, M.TEST)
        self.assertLessEqual(set(F.FORBIDDEN_KEYS), set(TT.LABEL_KEYS))
        self.assertEqual(T.CAMERA_CALLS, ('camera.set_view', 'camera.set_lens', 'camera.set_aperture',
                                          'camera.set_framing'))

    def test_imports_nothing_of_the_builder(self):
        code = ('import os, sys; sys.path.insert(0, sys.argv[1]); os.environ.pop("OPENBLAS_NUM_THREADS", None); '
                'import runner.r3a_target_table; print(sorted(m for m in sys.modules if m.startswith("runner.")), '
                '"numpy" in sys.modules, os.environ.get("OPENBLAS_NUM_THREADS"))')
        p = subprocess.run([sys.executable, '-I', '-B', '-c', code, ROOT], capture_output=True, text=True, timeout=60,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
        self.assertEqual(p.stdout.strip(), "['runner.r3a_target_table'] False None", p.stderr[-500:])


if __name__ == '__main__':
    unittest.main()
