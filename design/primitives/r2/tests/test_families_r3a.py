"""r2/tests/test_families_r3a.py (package R2g-a): R3a's task families, specs, family checks and system text, on a fake
people source (FakeSource: P26a part 3's small_start, small_start_authority, precheck_adjust, the full release, the
pooled-mean start and the target table, deterministic per person). Pure: no Blender, no server, no D: (the block
ledger is read, never written). The builders read three inputs this repository does not ship: small builds draw hair
styles and places (the stored hair-style table and the pinned HDRI place manifest), and full builds also read the skin
library's find table (the MetaHuman library). Tests that build tasks skip without them. No subTest
(run_tests.py drops them); a refusal test fails as an assertion whatever the code raises instead (raises()).

    R2_TEST_TMP=/var/tmp/<ext4 folder> nice -n 19 ~/venvs/chargen-model/bin/python -I -B \\
        design/primitives/r2/tests/test_families_r3a.py [--shuffle SEED] [--split] [-k PATTERN]
"""
import ast
import collections
import contextlib
import copy
import hashlib
import importlib.util
import inspect
import json
import os
import random
import re
import shutil
import sys
import tempfile
import unittest.mock

_spec = importlib.util.spec_from_file_location('r2_testlib', os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                          'r2_testlib.py'))
T = importlib.util.module_from_spec(_spec)
sys.modules['r2_testlib'] = T
_spec.loader.exec_module(T)
T.require_lfm3()           # r2 loads only with the LFM3 tokenizer and chat template

FR, O, D, PL, FAM, CB = T.load_r2('r2.families_r3a', 'r2.oracle_r2', 'r2.drive', 'r2.plans', 'r2.families',
                                   'r2.oracle_calib')
E, R, M = FR.runner()
EX = R.exporter()
ROOT = FR.ROOT
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from testneeds import dir_reason, file_reason, needs_file  # noqa: E402

# What the builders read that this repository does not ship. generate() draws hair styles (find(kind='hair_style'):
# scene_server/prim/hair.py's table) and places (find(kind='hdri'): the pinned manifest of scene_server/prim/env.py);
# full_episode() also reads find('skin')'s table (scene_server/prim/skin_find.py on the skin library).
_PE = FR.light_module().env_mod()
HAIR_WHY = file_reason('mh_hair2/styles2.json', 'the stored hair-style table')
PLACES_WHY = file_reason(os.path.join(_PE.HDRI_MANIFEST_DIR, _PE.HDRI_MANIFEST_NAME),
                         'the pinned HDRI place manifest (it names the places)')
SKIN_WHY = dir_reason('CHARGEN_MH_LIB', FR.MH_LIB_DEFAULT, 'the MetaHuman library',
                      ('skins2k/labels/epic_texture_attributes.json', 'skins2k/skin_labels.json'))
SMALL_BUILD_WHY = '; '.join(w for w in (HAIR_WHY, PLACES_WHY) if w) or None
FULL_BUILD_WHY = '; '.join(w for w in (HAIR_WHY, PLACES_WHY, SKIN_WHY) if w) or None
needs_small_build = unittest.skipIf(SMALL_BUILD_WHY is not None, SMALL_BUILD_WHY or '')
needs_full_build = unittest.skipIf(FULL_BUILD_WHY is not None, FULL_BUILD_WHY or '')
# The tests marked with these were written for the R3a freeze (its blocks, mix and row pins) and have not been run on
# the current builders here: with the inputs present, check their expected counts and pins first.
LEDGER = os.path.join(ROOT, 'photoreal', 'block_ledger.json')
API_SHA = 'f35103e7109676a3d4872e39e8fc5c784dc2fdaf4391bb0d5ca405e7daa64122'   # this repository's api.json (measure.light's licence text updated)
CHEAT_SHA = '775584d20adc31a53327889a786c6613888ce49d4d2e1f701764ff0d00084b6c'       # main 744a3f9
SIM2_API_PIN = '1caabfb10ddfa87d581df9af8cd3585cf0d7b03ce5407812b39ca8c6912c5bdc'
# mix_sha256(): R3b's table and the expression rows
MIX_SHA = 'abaa047d994becf15c437a60703770c3beac7219098ede090c4d7282cf8992cd'
# the R3a system text's sha256 (runner/r3a_pins.SYSTEM_PINS_R3A holds the same pin)
SYSTEM_SHA = 'c883a49600cd7982f812da8c4cc0f108d84e1b2326c1a0bb907e7f209e27aa94'
# the FakeSource rows (n_test scaled from 100 to 80 per user decision; train 150+30 unchanged)
V2_TEST_ROWS_SHA = '31accd6778fe8062b7fb4069489ccf4d6ed3d35ec6a1f5c8a89499ce9dde0080'
V2_TRAIN_ROWS_SHA = '1eaff26e834023d4cf8751d9ffa829c6568f7e0d4654f328c73616283904442b'
POOL_V2_TEST_ROWS_SHA = '56cb95451f2b3e2c27d68e8a76ed8e0b6bca9da6f6a9d4454552bd8b25dba28a'
POOL_V2_TRAIN_ROWS_SHA = '95380281b4e621f8db12efcdf9711eed6ca705f8c064100485b6dc80f8a16b62'
BUILT = ('measure.camera_pose', 'measure.compare_colour', 'measure.compare_shape', 'measure.face_fit',
         'measure.face_points', 'measure.hair', 'measure.light', 'measure.skin_colour')   # registry.py's 'built' rows
GB = FR.GROOM_BUILDER
TONES = ('T1_light', 'T2_medium', 'T3_tan', 'T4_deep')
TG = FR.target_module()              # runner/r3a_target.py (main d84df20: P26a part 3)
TT = TG.TT                           # runner/r3a_target_table.py
GATE_SHA = hashlib.sha256(b'fake gate table').hexdigest()
REPORT_SHA = hashlib.sha256(b'fake gate report').hexdigest()
REGIONS = FR.redness_regions()       # r3a_target.REDNESS_REGIONS (imported there: TestStartLayout pins the two)
# The ledger's blocks of the splits (families_r3a.SPLITS and FULL_SPLITS): (lo, use_n, spares); each block's use_n is
# all of it. TestPeople.test_blocks_are_the_ledgers checks the code's tables against the ledger itself.
BLOCKS = {'dev50100-dev50159': (50100, 60, 0), 'dev50300-dev50399': (50300, 100, 0),
          'dev50400-dev50759': (50400, 360, 0), 'dev50800-dev51059': (50800, 260, 0),
          'dev51100-dev54699': (51100, 3600, 0)}
# a start's hair: a few style names of scene_server/prim/hair.py (no style table is read), or no hair
FAKE_STYLES = ('short_straight', 'mid_wavy', 'short_curly', 'bob_straight', None)
# release_bundle's light: one value per class of the 6 manifest classes, in find_norm's form
LIGHTS = ('park nature', 'beach mountain', 'studio', 'night', 'home', 'office')
# a block record's (ref name, shot name) pairs, ref order: real shot names are not ref names
SHOTS = (('ref1', 's1'), ('ref2', 's2'), ('ref3', 's3'))


class FakeRefused(Exception):
    pass


def u(pid, name, lo, hi, dp=2):
    h = hashlib.sha256(f'fake|{pid}|{name}'.encode()).digest()
    x = lo + (hi - lo) * int.from_bytes(h[:8], 'big') / 2 ** 64
    return round(x, dp)


def block_of(pid):
    n = int(pid[3:])
    for block, (lo, n_list, n_sp) in BLOCKS.items():
        if lo <= n < lo + n_list + n_sp:
            return block
    raise KeyError(pid)

PEOPLE_CHILD = r'''
import json, os, sys, unittest
root, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, root)                    # the runner fixtures import testneeds from the repository root
sys.path.insert(0, os.path.join(root, 'runner', 'tests'))
import m4_r3a_small_start_test as SS        # PB first: the fake ledger path before split_guard loads
sys.path.pop(0)
PB, T = SS.PB, SS.T
sys.path.insert(0, os.path.join(root, 'design', 'primitives'))
from r2 import families_r3a as FR
R = {}


class Child(SS.Base):
    ORDER = (30605, 30600, 30603, 30601, 30602, 30604, 30606, 30607)      # the manifest's order, not id order

    def test_people(self):
        rf, _run = self.claim()
        L = T.Ledger(PB.DEV, rf, self.ledger)
        recs = [SS.record(f'dev{k}', k) for k in self.ORDER]
        bd = PB.block_folder(os.path.join(self.tmp, 'blk'), recs)
        g = self.gate([SS.row(r, 'FAIL' if r['k'] == 30602 else 'PASS') for r in recs])
        pin = T.target_table(bd, g, L, {f'dev{k}': SS.refs(k) for k in (30600, 30601, 30603, 30605)})
        stopped = PB.block_folder(os.path.join(self.tmp, 'stopped'), recs, marker=True)
        src = FR.P26aSource(gate=g, ledger=L, gates=None, block_dirs={PB.DEV: bd, 'stopped': stopped},
                            tables={PB.DEV: pin})
        blk = {'kind': 'r3a_dev', 'block': PB.DEV, 'lo': 30600, 'hi': 30624}
        R['real'] = T.people('small', bd, 4, g, L)
        R['source'] = src.people('small', PB.DEV, 4)
        R['small4'] = list(FR.people_of(src, 'small', blk, 4))
        R['small6'] = list(FR.people_of(src, 'small', blk, 6))
        tab = src.target_table(PB.DEV)
        R['full_real'] = T.people('full', bd, 3, g, L, table=tab)
        R['full3'] = list(FR.people_of(src, 'full', blk, 3, table=tab))
        for name, call in (('below_n', lambda: src.people('small', PB.DEV, 8)),
                           ('stopped', lambda: src.people('small', 'stopped', 1)),
                           ('no_table', lambda: src.people('full', PB.DEV, 1))):
            try:
                R[name] = ['returned', call()]
            except FR.SourceStop as e:
                R[name] = str(e)


r = unittest.TextTestRunner(stream=open(os.devnull, 'w')).run(
    unittest.defaultTestLoader.loadTestsFromTestCase(Child))
R['ok'], R['errors'] = r.wasSuccessful(), [t[1][-800:] for t in r.errors + r.failures]
with open(out, 'w', encoding='utf-8') as f:
    json.dump(R, f, sort_keys=True)
'''

# P26b's dev draw (read-only): the real records of r3a_dev, whose shot names are not their ref names. Its folders hold
# face states (MetaHuman-derived): the test's copy lives only on D: (CHARGEN_TEST_TMP, else REAL_TMP_D), is deleted
# after the test, and the test skips when D: is absent (it never falls back to ext4).
# the pin patch: the v2 dev block's draw on the committed code; R2GA_REAL_DRAW names another D: draw of that
# block (P26b's pre-commit check of the patch used a not-for-use test draw)
REAL_DRAW = os.environ.get('R2GA_REAL_DRAW') or '/data/chargen_data/agent_tmp/p26b/draw_r3a_dev_v2'
REAL_TMP_D = '/data/chargen_data/agent_tmp/r2ga/test_tmp'
D_ROOT = '/data'
REAL_RELEASE_CHILD = r'''
import hashlib, json, os, shutil, sys, unittest
root, draw, out = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, root)                    # the runner fixtures import testneeds from the repository root
sys.path.insert(0, os.path.join(root, 'runner', 'tests'))
import m4_person_blocks_test as PB          # first: CHARGEN_LEDGER names a temp path before split_guard loads
sys.path.pop(0)
T, M, SG = PB.T, PB.M, PB.SG
TT = T.TT
sys.path.insert(0, os.path.join(root, 'design', 'primitives'))
from r2 import families_r3a as FR
R = {}
DEV = 'dev30625-dev30649'                    # the pin patch (18 Nov): the v2 dev block (dev30600-dev30624 is stopped)


def light_of(rec):                           # release_bundle's light (P26b): the env class in find_norm's form
    return ' '.join(str(rec['env']['class']).lower().replace('_', ' ').split())


def img(pid, ref):                           # a stand-in image sha256 per handed-out ref (no image is read)
    return hashlib.sha256(f'r2ga real-release test|{pid}|{ref}'.encode()).hexdigest()


class Child(PB.Case):
    gate = PB.R3aReleaseLedger.gate          # a G14 table and report written under this test's temp folder

    def test_real_release(self):
        bd = os.path.join(self.tmp, 'blk')
        if not (os.path.realpath(bd).startswith('/data/') and os.stat(self.tmp).st_dev == os.stat('/data').st_dev):
            self.fail('the draw copy must live on D:')              # never copied anywhere else
        shutil.copytree(draw, bd)                         # target_table writes its table into the draw folder
        R['copy_on_d'] = os.stat(bd).st_dev == os.stat('/data').st_dev != os.stat('/').st_dev
        led = os.path.join(self.tmp, 'ledger_copy.json')  # the tree's real ledger, read once and copied
        with open(PB.REAL_LEDGER, encoding='utf-8') as f:
            real = json.load(f)
        real['uses'] = [u for u in real['uses'] if u.get('block') != DEV]     # this test's own claim replaces R3a's
        with open(led, 'w', encoding='utf-8') as f:
            json.dump(real, f)
        L = T.Ledger(DEV, self.runfile(SG.claim(DEV, M.TEST, 'R3a', ledger_path=led)['run']), led)
        pids = [r['person_id'] for r in T.check_draw_dir(bd, 'r2ga test')['people']]
        recs = {p: T.block_record(bd, p)[0] for p in pids}
        released, rows = {}, []
        for p in pids:
            refs = [{'image_id': s['ref'], 'view': s.get('view'), 'size': s.get('size', [768, 1024]),
                     'file': f'{p}/{s["ref"]}.png', 'shot': s['ref'], 'image_sha256': img(p, s['ref'])}
                    for s in recs[p]['shots']]
            row = T.people_row(recs[p], [r['image_sha256'] for r in refs])
            row.update(verdict='PASS', screen=PB.SCREEN, generator_pin='pin', action=None)
            for x in row['shots']:
                x['verdict'] = 'PASS'
            rows.append(row)
            try:
                L.check(p)
            except T.LedgerRefused:
                continue
            released[p] = refs
        g = self.gate(rows)
        pin = T.target_table(bd, g, L, released)
        table = TT.TargetTable(*pin)
        c = dict.fromkeys(('people', 'released', 'shots', 'ref_ne_shot', 'people_ref_ne_shot', 'table_row_ok',
                           'old_rule_differs', 'ref_as_shot_refused'), 0)
        c['people'], c['released'] = len(pids), len(released)
        for p, refs in released.items():
            rel = dict(T.release_target(recs[p], refs, g, L, bd), light=light_of(recs[p]))
            shots = [(s['ref'], s['shot']) for s in recs[p]['shots']]
            ne = sum(a != b for a, b in shots)
            c['shots'] += len(shots)
            c['ref_ne_shot'] += ne
            c['people_ref_ne_shot'] += ne > 0
            FR.table_row(table, rel, p, shots)
            c['table_row_ok'] += 1
            trefs = [t['shot'] for t in table.row_for_refs([r['image_sha256'] for r in rel['refs']])['refs']]
            c['old_rule_differs'] += trefs != [r['shot'] for r in rel['refs']]     # v2's old rule refused these
            try:
                FR.table_row(table, rel, p, [(a, a) for a, _ in shots])
            except FR.BuildError:
                c['ref_as_shot_refused'] += 1
        R['counts'] = c

        def bundle(rec, refs, gate, ledger, block_dir):                     # the release_bundle seam (P26b)
            return dict(T.release_target(rec, refs, gate, ledger, block_dir), light=light_of(rec))
        src = FR.P26aSource(gate=g, ledger=L, gates=None, block_dirs={DEV: bd}, full_block=DEV, released=released,
                            tables={DEV: pin}, release_bundle=bundle)
        src.full_start = lambda pid: {'face': dict(FR.pool_face())}        # T-START's record is not under test here
        eps, rep = FR.generate_full('dev', src, FR.GROOM_BUILDER)
        R['dev_full'] = {'episodes': len(eps), 'refused': rep['people_refused'], 'invalid': rep['people_invalid'],
                         'ref_ne_shot': sum(a != b for e in eps
                                            for a, b in src.ref_shots(e['spec']['meta']['person_id']))}


r = unittest.TextTestRunner(stream=open(os.devnull, 'w')).run(
    unittest.defaultTestLoader.loadTestsFromTestCase(Child))
R['ok'], R['errors'] = r.wasSuccessful(), [t[1][-800:] for t in r.errors + r.failures]
with open(out, 'w', encoding='utf-8') as f:
    json.dump(R, f, sort_keys=True)
'''


IN_STEP_CHILD = r'''
import copy, json, os, sys, unittest
root, pool, out = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, os.path.join(root, 'runner', 'tests'))
import common as RT                          # P24c's fixtures (TMP_BASE under RUNNER_TEST_TMP: this test's folder)
sys.path.pop(0)
sys.path.insert(0, os.path.join(root, 'design', 'primitives', 'r2', 'tests'))
import test_families_r3a as TF               # FakeSource, FakeTable (no test runs on import)
sys.path.pop(0)
FR, RE = TF.FR, RT.RE
R = {}


def bridge(entry, small):
    """TEST ONLY, a stand-in for the bridge from an entry to P24c's spec (P26b's start_adapter; not R2g-a's code,
    ruled 17 Nov): the start rides beside the spec, so start_face (and a small task's start_state) come from it."""
    spec = dict(entry['spec'], start_face=dict(entry['start']['face']))
    if small:
        pid = entry['spec']['meta']['person_id']
        spec['start_state'] = entry['start']['registry_entry'][pid]['path']
    return spec


class Child(RT.TmpCase):
    def test_in_step(self):
        fix = self.r3a(n_refs=2, state=pool)               # P24c's gated inputs, the pooled mean read in place
        cfg = self.cfg(mode='r3a', world='real', template='mh:standin')
        pid, block = RT.R3A_PERSON, RT.R3A_BLOCK
        src = TF.FakeSource()
        # the full entry: R2g-a's full_episode on the fixture's release (its refs, files and gate pins)
        refs = [{k: r[k] for k in ('image_id', 'view', 'size', 'file', 'shot', 'image_sha256')} for r in fix.refs]
        rel = dict(src.full_target(pid), meta=fix.meta(), refs=refs)
        shots = [('ref1', 's1'), ('ref2', 's2')]          # the fixture's block record: s1, s2 for ref1, ref2
        trefs = [{'ref': a, 'shot': b, 'image_sha256': r['image_sha256'], 'view': r['view'], 'size': r['size'],
                  'tier': 'P2', 'camera': src.camera(pid, k)} for k, (r, (a, b)) in enumerate(zip(refs, shots), 1)]
        row = {'person_id': pid, 'face': {'library': 'identity_v21', 'face_id': pid,
                                          'face_state_sha256': fix.face_sha256},
               'recipe_sha256': fix.recipe_sha256, 'state_file': {'path': f'{pid}/state.json',
                                                                  'sha256': fix.face_sha256},
               'character': src.character(pid), 'env': src.env(pid), 'refs': trefs,
               'refs_sha256': TF.refs_key([r['image_sha256'] for r in refs])}
        full = FR.full_episode(rel, src.full_start(pid), TF.FakeTable([row], block), 'r3a_dev_full_000',
                               FR.GROOM_BUILDER, ref_shots=shots)
        spec = bridge(full, False)
        R['full_spec_problems'] = RE.spec_problems(spec)
        got = RE.r3a_prebegin(spec, cfg)
        R['full'] = {'kind': got['kind'], 'images': got['images'] == fix.images, 'shots': got['shots'] == fix.records,
                     'start': got['start'] == FR.pool_face(), 'seed': got['start_rows']['seed'],
                     'spec_seed': spec['start_seed'], 'entry_seed': full['start']['seed'],
                     'episode_id': got['start_rows']['episode_id'] == spec['task_id'],
                     'calls': got['start_rows']['calls'], 'ref_keys': sorted(spec['refs'][0]),
                     'shot_is_id': all(r['shot'] == r['image_id'] for r in spec['refs'])}

        class FixSource(TF.FakeSource):                    # the fixture's person in the dev block
            def shas(self, p):
                return (fix.face_sha256, fix.recipe_sha256) if p == pid else super().shas(p)

            def meta(self, p):
                return fix.meta() if p == pid else super().meta(p)

            def small_start(self, p, gate, ledger, block_dir, ref='ref1'):
                st = super().small_start(p, gate, ledger, block_dir, ref)
                if p == pid:                               # its state file in the fixture's draw folder
                    st['registry_entry'] = {pid: dict(st['registry_entry'][pid], path=fix.person_state)}
                return st
        fsrc = FixSource()
        # P24c's fixture person is dev30600 (common.R3A_PERSON, a stand-in on P26a's v1 data); the pin patch moved
        # split dev to dev30625-dev30649, so this child lists the fixture's block, as the dev split did before it
        for t in (FR.SPLITS, FR.FULL_SPLITS):
            t['dev'] = dict(t['dev'], block=block, lo=30600, hi=30624)
        rows, _rep = FR.generate('dev', fsrc, FR.GROOM_BUILDER)
        small = FR.episode(next(r for r in rows if r['person_id'] == pid), fsrc, FR.GROOM_BUILDER)
        spec = bridge(small, True)
        R['small_spec_problems'] = RE.spec_problems(spec)
        got = RE.r3a_prebegin(spec, cfg)
        R['small'] = {'kind': got['kind'], 'images': got['images'], 'shots': got['shots'],
                      'rows': got['start_rows']['rows'] == fix.person_rows, 'source': got['start_rows']['source'],
                      'start_seed_in_spec': 'start_seed' in small['spec'], 'refs_in_spec': 'refs' in small['spec']}


r = unittest.TextTestRunner(stream=open(os.devnull, 'w')).run(
    unittest.defaultTestLoader.loadTestsFromTestCase(Child))
R['ok'], R['errors'] = r.wasSuccessful(), [t[1][-1500:] for t in r.errors + r.failures]
with open(out, 'w', encoding='utf-8') as f:
    json.dump(R, f, sort_keys=True)
'''
# the start slot's state since the S2 pin: start_of START_PERSON (bb90cafa..., the file T-START wrote for it;
# P26b's, read-only); before the pin P26a's v1 pooled mean (p26a/reach_cache/pool_mean_state.json)
POOL_CACHE = '/data/chargen_data/agent_tmp/p26b/tstart_s2_dev30100/pool_mean_state.json'


def _skin_spec_without_tone(seed, pid):          # its source is what FR.skin_rows reads (one test swaps it in)
    return [('skin.set_texture', {'index': 0}), ('skin.set_redness', {'region': 'cheeks', 'share': 0.1})]


def setup_sha(setup):
    """sha256 of the setup's canonical JSON, computed here (not with the code under test)."""
    return hashlib.sha256(json.dumps(setup, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False).encode()).hexdigest()


class FakeAuthority:
    def __init__(self, pid):
        self.pid = pid


class FakeTableRefused(Exception):
    pass


def refs_key(shas):
    """r3a_target_table.refs_sha256, computed here: sha256 of the canonical JSON list of the image sha256s."""
    return hashlib.sha256(json.dumps([str(h) for h in shas], sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


class FakeTable:
    """A stand-in for P25's TargetTable (runner/r3a_target_table.py), only for rows the real reader would refuse
    before families_r3a's own row checks see them: row_for_refs(image sha256s) -> the row (a deep copy) or
    FakeTableRefused; check_meta(row, meta) refuses a meta whose face_state_sha256 or recipe_sha256 is not the
    row's; block is the table's block (TargetTable.block). Every other test reads a real TargetTable
    (FakeSource.table_pin)."""

    def __init__(self, rows, block):
        self.by_refs = {r['refs_sha256']: r for r in rows}
        self.block, self.lookups = block, []

    def row_for_refs(self, shas):
        self.lookups.append(list(shas))
        row = self.by_refs.get(refs_key(shas))
        if row is None:
            raise FakeTableRefused('no row of this table has these refs')
        return copy.deepcopy(row)

    @staticmethod
    def check_meta(row, meta):
        if meta.get('face_state_sha256') != row['face']['face_state_sha256'] or \
                meta.get('recipe_sha256') != row['recipe_sha256']:
            raise FakeTableRefused('the spec meta is not the table row\'s')


class FakeSource:
    """P26a's contract as R2g-a reads it (parts 3 and 3b, 16-17 Nov): people(kind, block, n, table=None) -> {list,
    spares, spares_short, skipped} (pick());
    small_start(pid, gate, ledger, block_dir, ref='ref1') -> runner/r3a_target.small_start's 13 keys (meta with block,
    main 5bc72a6);
    small_start_authority(start, gates) -> an authority; precheck_adjust(authority, start, adjusts) -> runner/
    r3a_small.precheck_adjust's {ok, call, code, text, sums, notes, rest_key, n_evaluated}; full_target(pid) -> the
    released target (release_bundle: {person_id, licence_tag, meta with block, refs with image sha256s, light});
    full_start(pid) -> the pooled-mean start {face}; target_table(block) -> P25's TargetTable. refused: the exception
    types that
    refuse a person; bind: what the calls take besides the person. r1_people: people whose start env names an HDRI id
    with an R-1 word; guard_code: the code a guard refusal carries; skip_people: people people() skips."""
    refused = (FakeRefused,)

    def __init__(self, refuse_people=(), guard_rate=0.0, r1_people=(), guard_code='geometry', skip_people=()):
        self.refuse_people, self.guard_rate, self.r1_people = set(refuse_people), guard_rate, set(r1_people)
        self.guard_code = guard_code
        self.bind = {'gate': object(), 'ledger': object(), 'gates': object(),
                     'block_dirs': {b: f'/fake/blocks/{b}' for b in BLOCKS}}
        self.start_calls, self.guard_calls, self.table_calls, self.people_calls = [], [], [], []
        self.changed, self.skip_people = set(), set(skip_people)

    def pick(self, kind, block, n, table=None):
        """r3a_target.people (main f1cdbfd, as ruled 17 Nov): the first n admissible people of the block in its
        manifest's order (here id order), the next up to n_spares(n) as spares, spares_short and the skip counts;
        fewer than n admissible: FakeRefused. skip_people: people split_guard refuses (skipped, counted); kind 'full'
        takes only people with a row in the table (r3a_target_table.TargetTable of the block)."""
        lo, use_n, sp = BLOCKS[block]
        if kind == 'small' and table is not None or kind == 'full' and not (
                isinstance(table, TT.TargetTable) and table.obj['block'] == block) or kind not in ('small', 'full'):
            raise AssertionError(f'people({kind}) with the table {table!r}')
        skipped, admissible = {'split_guard': 0, 'gate': 0, 'table': 0}, []
        for p in [f'dev{lo + k}' for k in range(use_n + sp)]:
            if kind == 'full' and p not in table.by_person:
                skipped['table'] += 1
            elif p in self.skip_people:
                skipped['split_guard'] += 1
            else:
                admissible.append(p)
        if len(admissible) < n:
            raise FakeRefused(f'people({kind}): {len(admissible)} admissible people in the block, fewer than n {n}')
        spares = admissible[n:n + TG.n_spares(n)]
        return {'list': admissible[:n], 'spares': spares, 'spares_short': TG.n_spares(n) - len(spares),
                'skipped': skipped}

    def people(self, kind, block, n, table=None):
        """pick() as P26aSource.people hands it on: its refusal is a SourceStop."""
        self.people_calls.append((kind, block, n, table))
        try:
            return self.pick(kind, block, n, table)
        except FakeRefused as e:
            raise FR.SourceStop(f'people({kind}) of {block} refuses (TargetError: {e})') from None

    def character(self, pid):
        """r3a_target.character_rows: the skin calls (one redness row per region), the sclera, then R3b's hair and
        iris rows (r3b_rows: the style or hair.remove, the colour, the three iris rows)."""
        rows = [{'name': 'skin.set_texture', 'args': {'index': int(u(pid, 'index', 0, 152, 0))}},
                {'name': 'skin.set_tone', 'args': {'tone': TONES[int(u(pid, 'tone', 0, 3.99, 0)) % 4]}},
                {'name': 'skin.set_tone_offset', 'args': {'lighter_share': u(pid, 'l', -0.1, 0.1),
                                                          'warmer_share': u(pid, 'w', -0.07, 0.07)}},
                {'name': 'skin.set_oiliness', 'args': {'share': u(pid, 'oil', 0.3, 0.7)}},
                {'name': 'skin.set_detail', 'args': {'strength': u(pid, 'det', 0.8, 1.2)}}]
        rows += [{'name': 'skin.set_redness', 'args': {'region': r, 'share': u(pid, r, 0.1, 0.4)}} for r in REGIONS]
        rows += [{'name': 'eyes.set_sclera_brightness', 'args': {'gain': u(pid, 'gain', 0.85, 1.05)}}]
        style = FAKE_STYLES[int(u(pid, 'style', 0, len(FAKE_STYLES) - 0.01, 0)) % len(FAKE_STYLES)]
        rows += [{'name': 'hair.grow_style', 'args': {'style': style, 'seed': int(u(pid, 'hseed', 0, 9999, 0))}}
                 if style else {'name': 'hair.remove', 'args': {}},
                 {'name': 'hair.set_colour', 'args': {'melanin': u(pid, 'hm', 0.35, 0.99),
                                                      'redness': u(pid, 'hr', 0, 0.6), 'grey_share': 0.0}},
                 {'name': 'eyes.set_iris_melanin', 'args': {'od550': u(pid, 'od', 0.2, 4.0)}},
                 {'name': 'eyes.set_iris_pheomelanin', 'args': {'share': u(pid, 'ph', 0.2, 0.9)}},
                 {'name': 'eyes.set_iris_scatter', 'args': {'strength': u(pid, 'sc', 0.6, 3.0), 'power': 1.0}}]
        if pid in self.changed:
            rows[0]['args']['index'] = (rows[0]['args']['index'] + 1) % 153
        return rows

    def env(self, pid):
        """r3a_target.env_rows of a stand-in env record: clear, an HDRI, and (every other person) a white balance."""
        hid = 'fake_old_hdri' if pid in self.r1_people else f'fake_hdri_{int(u(pid, "h", 0, 9, 0))}'
        rows = [{'name': 'env.clear_lights', 'args': {}},
                {'name': 'env.set_hdri', 'args': {'hdri_id': hid, 'rotation_deg': u(pid, 'rot', 0, 359, 1),
                                                  'strength': 1.0}}]
        if int(pid[3:]) % 2 == 0:
            rows.append({'name': 'camera.set_white_balance', 'args': {'kelvin': u(pid, 'k', 4500, 6500, 0),
                                                                      'tint_offset': 0.0}})
        return rows

    def camera(self, pid, k=1):
        """r3a_target.camera_rows of shot ref<k>: the four camera calls in CAMERA_CALLS order."""
        return [{'name': 'camera.set_view', 'args': {'yaw_deg': u(pid, f'yaw{k}', -20, 20, 1),
                                                     'pitch_deg': u(pid, f'pitch{k}', 0, 6, 1), 'roll_deg': 0.0}},
                {'name': 'camera.set_lens', 'args': {'focal_mm': u(pid, f'focal{k}', 50, 135, 1)}},
                {'name': 'camera.set_aperture', 'args': {'fstop': u(pid, f'f{k}', 2.8, 11, 1), 'dof': True}},
                {'name': 'camera.set_framing', 'args': {'face_frac': u(pid, f'ff{k}', 0.32, 0.4),
                                                        'face_y': 0.45, 'offset_x': 0.0}}]

    def setup(self, pid):
        return self.character(pid) + self.env(pid) + self.camera(pid)

    def shas(self, pid):
        """(face_state_sha256, recipe_sha256) of the person's record."""
        h = hashlib.sha256(f'face|{pid}'.encode()).hexdigest()
        return h, hashlib.sha256(f'recipe|{pid}'.encode()).hexdigest()

    def meta(self, pid):
        fs, rs = self.shas(pid)
        return M.meta(person_id=pid, block=block_of(pid), face_state_sha256=fs, recipe_sha256=rs,
                      adult_table_sha256=GATE_SHA, adult_report_sha256=REPORT_SHA)   # small_start's (main 5bc72a6)

    def small_start(self, pid, gate, ledger, block_dir, ref='ref1'):
        self.start_calls.append((pid, gate, ledger, block_dir, ref))
        if pid in self.refuse_people:
            raise FakeRefused(pid)
        block = block_of(pid)
        setup = self.setup(pid)
        fs, rs = self.shas(pid)
        return {'version': 'r3a_small_start_v1', 'person_id': pid, 'block': block,
                'face': {'library': 'identity_v21', 'id': pid, 'sha256': fs}, 'face_state_sha256': fs,
                'recipe_sha256': rs, 'ref': ref, 'setup': setup, 'setup_sha256': setup_sha(setup),
                'env_note': TG.ENV_NOTE,
                'registry_entry': {pid: {'path': os.path.join(os.path.abspath(block_dir), pid, 'state.json'),
                                         'sha256': fs, 'block': block,
                                         'recipe_sha256': rs}},
                'meta': self.meta(pid), 'licence_tag': M.LICENCE_TAG}

    def small_start_authority(self, start, gates):
        if gates is not self.bind['gates']:
            raise AssertionError('small_start_authority without the bound gates')
        return FakeAuthority(start['person_id'])

    def precheck_adjust(self, auth, start, adjusts):
        pid = start['person_id']
        if auth.pid != pid:
            raise AssertionError('precheck_adjust with another person\'s authority')
        if any(not a['name'].startswith('face.adjust_') for a in adjusts):
            raise AssertionError('precheck_adjust takes face.adjust_<f> calls only (SmallStartError)')
        self.guard_calls.append((pid, copy.deepcopy(adjusts)))
        sums = {}
        for a in adjusts:
            f = a['name']
            bound = FAM.DELTA_BOUND[f[len('face.adjust_'):]]
            sums[f] = max(-bound, min(bound, sums.get(f, 0.0) + a['args']['delta_mm']))
        h = hashlib.sha256((pid + json.dumps(adjusts, sort_keys=True)).encode()).digest()
        if adjusts and h[0] < 256 * self.guard_rate:
            return {'ok': False, 'call': len(adjusts) - 1, 'code': self.guard_code, 'text': 'face: refused (fake)',
                    'sums': {}, 'notes': [], 'rest_key': None, 'n_evaluated': len(adjusts)}
        return {'ok': True, 'call': None, 'code': '', 'text': None, 'sums': sums, 'notes': [],
                'rest_key': hashlib.sha256(h).hexdigest() if adjusts else None, 'n_evaluated': len(adjusts)}

    def image_sha(self, pid, k):
        return hashlib.sha256(f'image|{pid}|ref{k}'.encode()).hexdigest()

    def refs(self, pid):
        """release_target's refs: each names its ref on both sides (image_id, and shot: admit_release binds it to its
        record shot's ref name)."""
        return [{'image_id': f'ref{k}', 'view': 'front' if k == 1 else v, 'size': [768, 1024],
                 'file': f'/x/{pid}/ref{k}.png', 'shot': f'ref{k}', 'image_sha256': self.image_sha(pid, k)}
                for k, v in ((1, 'front'), (2, 'left34'), (3, 'right34'))]

    @staticmethod
    def ref_shots(pid):
        """The record's (ref name, shot name) pairs in ref order: shot names are not ref names."""
        return [list(x) for x in SHOTS]

    def full_target(self, pid):
        if pid in self.refuse_people:
            raise FakeRefused(pid)
        refs = self.refs(pid)
        return {'person_id': pid, 'meta': self.meta(pid), 'licence_tag': M.LICENCE_TAG, 'refs': refs,
                'light': self.light(pid)}

    @staticmethod
    def light(pid):
        """The target's env class (P26b's release_bundle 'light'): the 6 manifest classes in turn."""
        return LIGHTS[int(pid[3:]) % len(LIGHTS)]

    def full_start(self, pid):
        """start_face_ref's pooled mean (ruled 17 Nov: the rows are start_calls' at run time, not the source's)."""
        if pid in self.refuse_people:
            raise FakeRefused(pid)
        return {'face': {'library': 'identity_v21', 'id': 'r3a_pool_mean', 'sha256': FR.pool_face()['sha256']}}

    def table_row(self, pid):
        fs, rs = self.shas(pid)
        refs = self.refs(pid)
        trefs = [{'ref': ref, 'shot': shot, 'image_sha256': r['image_sha256'], 'view': r['view'],     # target_table's
                  'size': r['size'], 'tier': 'P2', 'camera': self.camera(pid, k)}                     # {ref, shot}
                 for k, (r, (ref, shot)) in enumerate(zip(refs, self.ref_shots(pid)), 1)]
        return {'person_id': pid, 'face': {'library': 'identity_v21', 'face_id': pid, 'face_state_sha256': fs},
                'recipe_sha256': rs, 'state_file': {'path': f'{pid}/state.json', 'sha256': fs},
                'character': self.character(pid), 'env': self.env(pid), 'refs': trefs,
                'refs_sha256': refs_key([r['image_sha256'] for r in refs])}

    def table_pin(self, block):
        """(path, sha256) of a real target table of the block, written as r3a_target.target_table writes one (with
        its draw manifest and the state files beside it) into a new folder under the test's temp folder."""
        lo, n, sp = BLOCKS[block]
        pids = [f'dev{lo + k}' for k in range(n + sp)]
        d = tempfile.mkdtemp(prefix='table-')
        mfst = {'block': block, 'people': [{'person_id': p, 'face_state_sha256': self.shas(p)[0],
                                           'recipe_sha256': self.shas(p)[1], 'dir': p} for p in pids]}
        mdata = TT.canon(mfst)
        with open(os.path.join(d, 'manifest.json'), 'wb') as f:
            f.write(mdata)
        for p in pids:
            os.makedirs(os.path.join(d, p))
            with open(os.path.join(d, p, 'state.json'), 'wb') as f:
                f.write(f'face|{p}'.encode())              # its sha256 is shas(p)[0]
        with open(TT.__file__, 'rb') as f:
            code = {'runner/r3a_target_table.py': hashlib.sha256(f.read()).hexdigest()}
        table = {'version': TT.VERSION, 'block': block, 'test': TT.TEST, 'licence_tag': M.LICENCE_TAG,
                 'draw_manifest_sha256': hashlib.sha256(mdata).hexdigest(), 'adult_table_sha256': GATE_SHA,
                 'adult_report_sha256': REPORT_SHA, 'code': code, 'env_note': TG.ENV_NOTE,
                 'rows': [self.table_row(p) for p in pids]}
        data = TT.canon(table)
        path = os.path.join(d, TT.FILE)
        with open(path, 'wb') as f:
            f.write(data)
        return path, hashlib.sha256(data).hexdigest()

    def target_table(self, block):
        self.table_calls.append(block)
        return TT.TargetTable(*self.table_pin(block))


def full_args(src, pid):
    """(released target, full start, target table) of pid, as generate_full takes them from the source."""
    return src.full_target(pid), src.full_start(pid), src.target_table(block_of(pid))


def fake_start(src, pid):
    """The fake's small start of pid, called as families_r3a calls P26a (the binding and ref1)."""
    b = src.bind
    return src.small_start(pid, b['gate'], b['ledger'], b['block_dirs'][block_of(pid)], ref='ref1')


_CACHE = {}


def built(**kw):
    """(test rows, train rows, reports, source) for a FakeSource(**kw), cached per kwargs (read-only use)."""
    key = json.dumps(kw, sort_keys=True, default=sorted)
    if key not in _CACHE:
        src = FakeSource(**kw)
        test, rt = ok(FR.generate, 'test', src, GB)
        train, rr = ok(FR.generate, 'train', src, GB, avoid=test)
        _CACHE[key] = (test, train, {'test': rt, 'train': rr}, src)
    return copy.deepcopy(_CACHE[key][:3]) + (_CACHE[key][3],)


def built_full(split, **kw):
    """(entries, report, source) of generate_full(split) on a FakeSource(**kw), cached (read-only use)."""
    key = json.dumps(['full', split, kw], sort_keys=True, default=sorted)
    if key not in _CACHE:
        src = FakeSource(**kw)
        _CACHE[key] = ok(FR.generate_full, split, src, GB) + (src,)
    return copy.deepcopy(_CACHE[key][:2]) + (_CACHE[key][2],)


def built_dev():
    """(dev small rows, dev full entries, source): the 18 Nov dry run's list on one FakeSource, cached."""
    if 'dev' not in _CACHE:
        src = FakeSource()
        rows, _r = ok(FR.generate, 'dev', src, GB)
        eps, _r = ok(FR.generate_full, 'dev', src, GB)
        _CACHE['dev'] = (rows, eps, src)
    return copy.deepcopy(_CACHE['dev'][:2]) + (_CACHE['dev'][2],)


def outs(items, lost=(), other='refused:fake'):
    """select_kept's outcomes for items: kept, except the ids in lost (outcome `other`)."""
    lost = set(lost)
    return {i: (other if i in lost else 'kept') for i in (FR.item_fields(x)[0] for x in items)}


def ok(fn, *a, **k):
    """fn(*a, **k) where the test needs it to succeed: a refusal (BuildError) fails the test as an assertion."""
    try:
        return fn(*a, **k)
    except FR.BuildError as e:
        raise AssertionError(f'refused: {str(e)[:400]}') from None


@contextlib.contextmanager
def raises(test, exc, pattern='', msg=''):
    """assertRaisesRegex, except that another exception type, or none, fails as an assertion (never a test error)."""
    try:
        yield
    except exc as e:
        if pattern:
            test.assertRegex(str(e), pattern, msg)
        return
    except Exception as e:                                   # noqa: BLE001  any other type is the failure itself
        test.fail(f'{msg}: {type(e).__name__} instead of {exc}: {str(e)[:200]}')
    test.fail(f'{msg}: nothing raised (wanted {exc} {pattern!r})')


def solved(task):
    """oracle_r2.small_cells(task) where the test needs it to succeed: a refusal fails as an assertion."""
    try:
        return O.small_cells(task)
    except ValueError as e:
        raise AssertionError(f'the oracle refused: {str(e)[:400]}') from None


def walk(x):
    if isinstance(x, dict):
        for k, v in x.items():
            yield k
            yield from walk(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from walk(v)
    else:
        yield x


def start_of(row):
    """The row's small start as episode() hands it on (a FakeSource start is a function of the person)."""
    return fake_start(FakeSource(), row['person_id'])


def fcheck(row, spec, log, start=None):
    """family_check with the row's start (episode()['start'])."""
    return FR.family_check(row, spec, log, start_of(row) if start is None else start)


def ideal_log(row, spec):
    """The S73 log of an episode that does exactly what the row asks. Turn -1: the trusted start op's
    start-face row and the person's start rows (logged, never model-visible), then exactly the spec's setup."""
    start = start_of(row)
    log = [{'turn': -1, 'name': FR.START_FACE_OP, 'args': copy.deepcopy(start['face'])}]
    log += [{'turn': -1, 'name': c['name'], 'args': copy.deepcopy(c['args'])} for c in start['setup'] + spec['setup']]
    n_ctx = sum(1 for s in spec['opening'] if 'context' in s)
    if row['planted'] and row['recovery'] != 'fix_traceback':
        log.append({'turn': 0, 'name': row['planted']['call'], 'args': {a: v for a, v in row['planted']['args']}})
    t = n_ctx
    log.append({'turn': t, 'name': 'render', 'args': {'views': ['front'], 'tier': 'P1'}})
    if row['solver'] == 'undo_replace':
        log.append({'turn': t, 'name': 'doc.undo', 'args': {'cells': 1}})
    log.append({'turn': t, 'name': row['edit']['call'], 'args': {a: v for a, v in row['edit']['args']}})
    return log


def model_edit(log):
    return [c for c in log if c['turn'] >= 0 and FR.is_edit(c['name'])][-1]


class TestMix(T.Base):
    def test_mix_is_the_tabled_one_and_pinned(self):
        tr = sum(r[3] for r in FR.R3A_MIX)
        sp = sum(r[4] for r in FR.R3A_MIX)
        te = sum(r[5] for r in FR.R3A_MIX)
        self.assertTrue(FR.XS.ON)                       # expressions on: the mix ends with the expression rows
        self.assertEqual(FR.R3A_MIX[-len(FR.EXPR_MIX):], FR.EXPR_MIX)
        self.assertEqual((tr, sp, te), (222, 44, 89))   # R3b's table (200, 40, 80) and the expression rows (22, 4, 9)
        self.assertEqual(FR.mix_sha256(), MIX_SHA)
        fams = {}
        for fam, rec, _v, n, s, t in FR.R3A_MIX:
            k = FR.family_of(fam, rec)
            fams[k] = [a + b for a, b in zip(fams.get(k, [0, 0, 0]), (n, s, t))]
        self.assertEqual(fams['recovery/undo_replace'], [7, 2, 3])
        self.assertEqual(fams['face_delta'], [7, 1, 3])
        self.assertEqual(len(fams), 22)

    @needs_small_build
    def test_rows_follow_the_mix(self):
        test, train, rep, _src = built()
        self.assertEqual(FR.static_problems(test, 'test'), [])
        self.assertEqual(FR.static_problems(train, 'train'), [])
        self.assertEqual(len(test), 80)
        self.assertEqual(len(train), 180)
        self.assertEqual(sum(r['spare'] for r in train), 30)
        self.assertEqual(sum(1 for r in train if r['variant'] == 'clamp' and not r['spare']), 5)
        self.assertEqual(sum(1 for r in test if r['variant'] == 'clamp'), 2)
        self.assertEqual(rep['train']['mix_sha256'], MIX_SHA)

    @needs_small_build
    def test_a_changed_mix_is_refused(self):
        test, _train, _rep, _src = built()
        self.assertTrue(any('the mix' in p for p in FR.static_problems(test[1:], 'test')))
        rows = copy.deepcopy(test)
        rows[0]['spare'] = True
        self.assertTrue(any('the mix' in p for p in FR.static_problems(rows, 'test')))

    def test_record_names_pass_the_exporter(self):
        sysd = ok(FR.system_r3a)
        pairs = {(r[0], r[1]) for r in FR.R3A_MIX} | {(FR.FULL_FAMILY, None)}
        for fam, rec in sorted(pairs, key=str):
            task = {'form': 'code', 'kind': 'full' if fam == FR.FULL_FAMILY else 'small', 'family': fam,
                    'recovery': rec, 'system': {'file': FR.SYSTEM_FILE, 'sha256': sysd['sha256']}}
            self.assertIsNone(EX.task_problem(task), (fam, rec))
        self.assertEqual(EX.INSTRUCTED_KINDS, (('recovery', 'undo_replace'),))
        self.assertIn(('recovery', 'undo_replace'), pairs)
        self.assertNotIn(('recovery', 'undo_replace_keep'), EX.INSTRUCTED_KINDS)
        self.assertEqual(R.R3A_EVIDENCE, ('instructed',))
        KT = FR.quiet_import('runner.keep_time')                # C13's one stratum definition
        strata = {KT.stratum_of({'task': {'kind': 'full' if f == FR.FULL_FAMILY else 'small', 'family': f,
                                          'recovery': r}}) for f, r in pairs}
        small = ('face_delta', 'skin_edit', 'eyes_edit', 'hair_edit', 'iris_edit', 'env_edit', 'camera_edit',
                 'partial_update', 'recovery', 'multi_edit', 'cannot_do', 'plain_words', 'relative_change',
                 'colour_word', 'style_and_colour', 'mixed_part', 'not_found', 'expr_set', 'expr_change')
        self.assertEqual(strata, {('small', f) for f in small} | {('full', 'full_episode')})
        self.assertEqual(len({FR.family_of(f, r) for f, r in pairs}), 23)          # report names only


class TestDeterminism(T.Base):
    @needs_small_build
    def test_same_source_same_rows(self):
        test, train, _rep, _src = built()
        src = FakeSource()
        t2, _ = ok(FR.generate, 'test', src, GB)
        self.assertEqual(FR.jsonl(t2), FR.jsonl(test))
        tr2, _ = ok(FR.generate, 'train', src, GB, avoid=t2)
        self.assertEqual(FR.jsonl(tr2), FR.jsonl(train))

    def test_seeds_are_sha256_bytes(self):
        h = hashlib.sha256('\x00'.join([FR.SALT, 'test', 'face_delta', '3', '0']).encode()).digest()
        want = random.Random(int.from_bytes(h, 'big')).random()
        self.assertEqual(FR.seed_rng('test', 'face_delta', 3, 0).random(), want)
        src = open(os.path.join(T.R2, 'families_r3a.py'), encoding='utf-8').read()
        self.assertFalse('crc32(' in src or 'zlib' in src, 'families_r3a seeds with crc32')

    @needs_small_build
    def test_a_salt_change_moves_the_draws(self):
        test, _train, _rep, _src = built()
        old = FR.SALT
        try:
            FR.SALT = old + ' (moved)'
            moved, _ = ok(FR.generate, 'test', FakeSource(), GB)
        finally:
            FR.SALT = old
        same = sum(1 for a, b in zip(test, moved) if FR.prompt_key(a) == FR.prompt_key(b))
        self.assertLess(same, 10)
        self.assertNotEqual([r['person_id'] for r in test], [r['person_id'] for r in moved])
        self.assertEqual(FR.static_problems(moved, 'test'), [])

    @needs_small_build
    def test_train_needs_the_test_prompts(self):
        """S1 of the v2 final check: train takes the whole test list (its rows, or {sha256, keys}) and
        refuses unless it holds SMALL_N['test'] distinct keys: None, empty, partial, repeating, a bare key set."""
        test, train, rep, _src = built()
        keys = [FR.prompt_key(r) for r in test]
        sha = hashlib.sha256(FR.jsonl(test).encode()).hexdigest()
        self.assertEqual(FR.SMALL_N['test'], 80)
        self.assertEqual(len(set(keys)), 80)
        bad = [(None, 'needs the test prompts'), ([], '0 distinct test prompt keys in 0'),
               (set(), 'needs the test prompts'), (set(keys), 'needs the test prompts'),
               (frozenset(keys), 'needs the test prompts'), (test[:79], '79 distinct test prompt keys in 79'),
               (test + test[:1], '80 distinct test prompt keys in 81'),
               (test[:79] + test[:1], '79 distinct test prompt keys in 80'),
               ([dict(test[0], split='train')] + test[1:], 'not a test row'),
               ([{k: v for k, v in test[0].items() if k != 'history'}] + test[1:], 'without its history'),
               ({'sha256': sha, 'keys': keys[:79]}, '79 distinct test prompt keys in 79'),
               ({'sha256': sha, 'keys': []}, '0 distinct test prompt keys in 0'),
               ({'sha256': sha, 'keys': keys[:79] + keys[:1]}, '79 distinct test prompt keys in 80'),
               ({'sha256': 'x' * 64, 'keys': keys}, 'avoid is the test rows or'),
               ({'sha256': sha, 'keys': set(keys)}, 'avoid is the test rows or'),
               ({'sha256': sha, 'keys': keys, 'n': 80}, 'avoid is the test rows or'),
               ({'keys': keys}, 'avoid is the test rows or')]
        for avoid, why in bad:
            with raises(self, FR.BuildError, re.escape(why), msg=str(why)):
                FR.generate('train', FakeSource(), GB, avoid=avoid)
            with raises(self, FR.BuildError, re.escape(why), msg=str(why)):
                FR.test_keys(avoid)
        for avoid in (test, tuple(test), {'sha256': sha, 'keys': keys}, {'sha256': sha, 'keys': tuple(keys)}):
            self.assertEqual(FR.test_keys(avoid), (set(keys), sha))
        self.assertEqual(rep['train']['avoid'], {'test_sha256': sha, 'keys': 80})
        self.assertIsNone(rep['test']['avoid'])
        again, rr = ok(FR.generate, 'train', FakeSource(), GB, avoid={'sha256': sha, 'keys': keys})
        self.assertEqual(FR.jsonl(again), FR.jsonl(train))
        self.assertEqual(rr['avoid'], {'test_sha256': sha, 'keys': 80})
        for split in ('test', 'dev'):
            with raises(self, FR.BuildError, 'avoid is for the train split only'):
                FR.generate(split, FakeSource(), GB, avoid=test)

    @needs_small_build
    def test_test_prompts_never_repeat(self):
        """S1: a test draw whose prompt key equals an earlier test row's is redrawn and counted, so a
        whole test list holds SMALL_N['test'] distinct keys. On the current SALT none repeats, so the rows are v2's
        byte for byte; under another salt ('probe 24' gives one repeat under n_test=80) the redraw is counted."""
        test, train, rep, _src = built()
        self.assertEqual(M.SAMPLER, 'r3a_pool_v2')
        self.assertEqual(hashlib.sha256(FR.jsonl(test).encode()).hexdigest(), POOL_V2_TEST_ROWS_SHA)
        self.assertEqual(hashlib.sha256(FR.jsonl(train).encode()).hexdigest(), POOL_V2_TRAIN_ROWS_SHA)
        with unittest.mock.patch.object(M, 'SAMPLER', 'r3a_pool_v1'):     # the pin patch moved meta.sampler only
            src = FakeSource()
            t1, _r = ok(FR.generate, 'test', src, GB)
            r1, _r = ok(FR.generate, 'train', src, GB, avoid=t1)
        self.assertEqual(hashlib.sha256(FR.jsonl(t1).encode()).hexdigest(), V2_TEST_ROWS_SHA)
        self.assertEqual(hashlib.sha256(FR.jsonl(r1).encode()).hexdigest(), V2_TRAIN_ROWS_SHA)
        self.assertEqual(sum(f['repeat_redrawn'] for f in rep['test']['per_family'].values()), 0)
        self.assertEqual(sum(f['repeat_redrawn'] for f in rep['train']['per_family'].values()), 0)
        old = FR.SALT
        try:
            FR.SALT = old + ' probe 24'
            moved, mrep = ok(FR.generate, 'test', FakeSource(), GB)
        finally:
            FR.SALT = old
        self.assertEqual(len({FR.prompt_key(r) for r in moved}), len(moved))
        self.assertEqual(len(moved), FR.SMALL_N['test'])
        self.assertEqual(sum(f['repeat_redrawn'] for f in mrep['per_family'].values()), 1)
        self.assertEqual(FR.static_problems(moved, 'test'), [])
        twin = dict(test[1], history=test[0]['history'], instruction=test[0]['instruction'])
        probs = FR.static_problems([test[0], twin] + test[2:], 'test')
        self.assertIn("a repeated test prompt key (the test list is the train build's avoid set)", probs)
        self.assertNotIn("a repeated test prompt key (the test list is the train build's avoid set)",
                         FR.static_problems([dict(train[1], history=train[0]['history'],
                                                  instruction=train[0]['instruction'])] + train[:1] + train[2:],
                                            'train'))

    @needs_small_build
    def test_no_train_prompt_equals_a_test_prompt(self):
        test, train, _rep, _src = built()
        self.assertEqual({FR.prompt_key(r) for r in test} & {FR.prompt_key(r) for r in train}, set())

    @needs_small_build
    def test_an_overlap_is_redrawn_and_counted(self):
        test, train, rep, _src = built()
        victim = train[0]
        other = [r for r in test if r['family'] != victim['family']][-1]      # a key of another family makes room
        keys = [FR.prompt_key(r) for r in test if r is not other] + [FR.prompt_key(victim)]
        again, rr = ok(FR.generate, 'train', FakeSource(), GB, avoid={'sha256': 'a' * 64, 'keys': keys})
        key = FR.fam_key(victim['family'], victim['recovery'], victim['variant'])
        self.assertEqual(rr['per_family'][key]['overlap_redrawn'],
                         rep['train']['per_family'][key]['overlap_redrawn'] + 1)
        self.assertEqual(again[0]['attempt'], victim['attempt'] + 1)
        self.assertNotEqual(FR.prompt_key(again[0]), FR.prompt_key(victim))


class TestGroomBuilder(T.Base):
    @needs_small_build
    def test_missing_or_other_value_is_refused(self):
        src = FakeSource()
        for gb in (None, 'stable_v2', '', 'STABLE_V1'):
            with raises(self, FR.BuildError, 'groom_builder'):
                FR.generate('test', src, gb)
        test, _train, _rep, src = built()
        with raises(self, FR.BuildError, 'groom_builder'):
            FR.episode(test[0], src)
        with raises(self, FR.BuildError, 'groom_builder'):
            FR.full_episode(*full_args(src, 'dev30300'), 't', ref_shots=SHOTS)
        with raises(self, FR.BuildError, 'groom_builder'):
            FR.generate_full('test', src, 'other')

    @needs_full_build
    def test_it_rides_beside_the_spec(self):
        test, _train, rep, src = built()
        ep = ok(FR.episode, test[0], src, GB)
        self.assertEqual(ep['runner'], {'groom_builder': 'stable_v1'})
        self.assertEqual(rep['test']['runner'], {'groom_builder': 'stable_v1'})
        self.assertNotIn('groom_builder', json.dumps(ep['spec']))
        self.assertIsNone(R.spec_meta_problem(ep['spec']['meta']))
        full = ok(FR.full_episode, *full_args(src, 'dev30300'), 'r3a_test_full_000', GB, ref_shots=SHOTS)
        self.assertEqual(full['runner'], {'groom_builder': 'stable_v1'})


class TestPeople(T.Base):
    @needs_file('photoreal/block_ledger.json', 'the person-block ledger')
    def test_blocks_are_the_ledgers(self):
        with open(LEDGER, encoding='utf-8') as f:
            blocks = json.load(f)['blocks']
        by = {b['block']: b for b in blocks}
        for d in list(FR.SPLITS.values()) + list(FR.FULL_SPLITS.values()):
            b = by[d['block']]
            self.assertEqual((b['kind'], b['lo'], b['hi'], b['use_n']), (d['kind'], d['lo'], d['hi'], d['use_n']))
            self.assertEqual(b['assigned_to'], 'R3a')
        self.assertIn('small', by[FR.SPLITS['test']['block']]['note'])
        self.assertIn('full', by[FR.FULL_SPLITS['test']['block']]['note'])
        self.assertEqual(FR.FULL_SPLITS['train']['n'], 3000)
        self.assertEqual(FR.FULL_SPLITS['eval']['n'], 41)
        self.assertEqual(FR.FULL_SPLITS['test']['n'], 100)

    @needs_small_build
    def test_one_small_task_per_person_inside_the_block(self):
        test, train, _rep, _src = built()
        for rows, lo, hi in ((test, 30400, 30509), (train, 30000, 30199)):
            pids = [r['person_id'] for r in rows]
            self.assertEqual(len(set(pids)), len(pids))
            self.assertTrue(all(lo <= FR.dev_number(p) <= hi for p in pids))

    @needs_small_build
    def test_a_refused_person_is_replaced_by_the_next_spare(self):
        test, _train, _rep, _src = built()
        victim = test[5]['person_id']
        rows, rep = ok(FR.generate, 'test', FakeSource(refuse_people={victim}), GB)
        self.assertEqual(rep['people_refused'], 1)
        self.assertEqual(rows[5]['person_id'], 'dev30480')
        self.assertNotIn(victim, [r['person_id'] for r in rows])
        with raises(self, FR.BuildError, 'spare'):
            FR.generate('test', FakeSource(refuse_people={f'dev{30400 + k}' for k in range(110)}), GB)

    def test_a_person_outside_the_block_is_refused(self):
        src = FakeSource()
        src.people = lambda kind, block, n, table=None: {'list': [f'dev{50399 + k}' for k in range(89)],
                                                          'spares': [], 'spares_short': 18}
        with raises(self, FR.BuildError, 'outside the block'):
            FR.generate('test', src, GB)
        src.people = lambda kind, block, n, table=None: {'list': [f'dev{50400 + k}' for k in range(88)],
                                                          'spares': [], 'spares_short': 18}
        with raises(self, FR.BuildError, '88 listed and 0 spares'):
            FR.generate('test', src, GB)

    def test_people_of_checks_the_counts(self):
        """people(kind, block, n, table) as ruled 17 Nov: n listed, at most n_spares(n) spares, spares_short the
        difference, distinct; the rest of its answer counts only (it goes into the report)."""
        blk, src = FR.SPLITS['test'], FakeSource()
        good = src.people('small', blk['block'], 100)
        self.assertEqual((len(good['list']), len(good['spares']), good['spares_short']), (100, 20, 0))
        self.assertEqual(ok(FR.people_of, src, 'small', blk, 100),
                         (good['list'], good['spares'], {'spares_short': 0, 'skipped': good['skipped']}))
        ids = [f'dev{50400 + k}' for k in range(110)]
        for got, why in (({'list': ids[:100], 'spares': ids[100:]}, 'returns'),
                         ({'list': ids[:100], 'spares': ids[100:], 'spares_short': 9}, 'short 9'),
                         ({'list': ids[:100], 'spares': ids[100:], 'spares_short': True}, 'short True'),
                         ({'list': ids[:90], 'spares': ids[90:], 'spares_short': 0}, '90 listed'),
                         ({'list': ids[:100], 'spares': ids[99:110], 'spares_short': 9}, 'a repeat'),
                         ({'list': ids[:100], 'spares': ids[100:], 'spares_short': 10, 'first': 'dev50401'},
                          'more than counts'),
                         ({'list': ids[:100], 'spares': ids[100:], 'spares_short': 10, 'skipped': {'gate': -1}},
                          'more than counts'),
                         ({'list': ids[:100], 'spares': ids[100:], 'spares_short': 10, 'skipped': {'gate': True}},
                          'more than counts')):
            src.people = lambda kind, block, n, table=None, g=got: copy.deepcopy(g)
            with raises(self, FR.BuildError, why, msg=why):
                FR.people_of(src, 'small', blk, 100)
        src.people = lambda kind, block, n, table=None: {'list': ids[:6], 'spares': ids[6:8], 'spares_short': 0}
        self.assertEqual(ok(FR.people_of, src, 'small', blk, 6)[:2], (ids[:6], ids[6:8]))
        for sp, short in ((ids[6:7], 0), (ids[6:9], 0), (ids[6:9], -1)):
            src.people = lambda kind, block, n, table=None, a=sp, b=short: {'list': ids[:6], 'spares': a,
                                                                              'spares_short': b}
            with raises(self, FR.BuildError, f'short {short}', msg=str((len(sp), short))):
                FR.people_of(src, 'small', blk, 6)

    @needs_full_build
    def test_the_people_calls(self):
        """n is the mix's: small train 150, small test 80 (n_test), full FULL_SPLITS n with the block's table; the
        report records people()'s counts."""
        self.assertEqual(FR.SMALL_N, {'train': 150, 'test': 80, 'dev': 10})
        src = FakeSource()
        _rows, rep = ok(FR.generate, 'test', src, GB)
        self.assertEqual(src.people_calls, [('small', 'dev30400-dev30509', 80, None)])
        self.assertEqual(rep['people'], {'n': 80, 'listed': 80, 'spares': 16, 'spares_short': 0,
                                         'skipped': {'split_guard': 0, 'gate': 0, 'table': 0}})
        self.assertIsNone(rep['spare_rows'])
        _test, _train, reps, _src = built()
        self.assertEqual(reps['train']['people'], {'n': 150, 'listed': 150, 'spares': 30, 'spares_short': 0,
                                                   'skipped': {'split_guard': 0, 'gate': 0, 'table': 0}})
        self.assertEqual(reps['train']['spare_rows'], {FR.fam_key(f, r, v): sp for f, r, v, _n, sp, _t in FR.R3A_MIX})
        for split, block, n in (('train', 'dev30000-dev30199', 120), ('eval', 'dev30200-dev30259', 41),
                                ('test', 'dev30300-dev30329', 25), ('dev', 'dev30625-dev30649', 4)):
            src = FakeSource()
            eps, rep = ok(FR.generate_full, split, src, GB)
            (kind, b, m, table), = src.people_calls
            self.assertEqual((kind, b, m, len(eps)), ('full', block, n, n))
            self.assertIsInstance(table, TT.TargetTable)
            self.assertEqual(table.obj['block'], block)
            self.assertEqual(rep['people'], {'n': n, 'listed': n, 'spares': (n + 4) // 5, 'spares_short': 0,
                                             'skipped': {'split_guard': 0, 'gate': 0, 'table': 0}})

    def test_below_n_admissible_stops_the_build(self):
        with raises(self, FR.SourceStop, 'fewer than n 89'):               # 360 people, 272 skipped: 88 left
            FR.generate('test', FakeSource(skip_people={f'dev{50400 + k}' for k in range(272)}), GB)

    @needs_small_build
    def test_exactly_n_admissible_builds_without_spares(self):
        rows, rep = ok(FR.generate, 'test', FakeSource(skip_people={f'dev{50400 + k}' for k in range(271)}), GB)
        self.assertEqual(rep['people'], {'n': 89, 'listed': 89, 'spares': 0, 'spares_short': 18,
                                         'skipped': {'split_guard': 271, 'gate': 0, 'table': 0}})
        self.assertEqual(sorted(r['person_id'] for r in rows), [f'dev{50671 + k}' for k in range(89)])
        with raises(self, FR.BuildError, 'out of spare people'):
            FR.generate('test', FakeSource(skip_people={f'dev{50400 + k}' for k in range(271)},
                                           refuse_people={'dev50711'}), GB)

    @needs_small_build
    def test_a_refused_train_person_drops_the_row(self):
        """Ruled 17 Nov: train has no spare people (people()'s spares fill the spare rows); a person refused after
        people() drops that row, and select_kept takes the family's next spare row."""
        test, train, reps, _src = built()
        victim = train[3]
        k = FR.fam_key(victim['family'], victim['recovery'], victim['variant'])
        self.assertFalse(victim['spare'])
        src = FakeSource(refuse_people={victim['person_id']})
        rows, rep = ok(FR.generate, 'train', src, GB, avoid=test)
        self.assertEqual(len(rows), 179)
        self.assertEqual(rep['dropped'], {k: [victim['index']]})
        self.assertEqual((rep['people_refused'], rep['per_family'][k]['dropped']), (1, 1))
        self.assertEqual(sum(f['dropped'] for f in rep['per_family'].values()), 1)
        self.assertEqual(rows, [r for r in train if r['id'] != victim['id']])
        self.assertEqual(FR.static_problems(rows, 'train', {}, rep['dropped'], 30), [])
        self.assertTrue(any(p.startswith(f'the mix: {k} has') for p in FR.static_problems(rows, 'train')))
        kept, krep = ok(FR.select_kept, rows, outs(rows))
        n = next(r[3] for r in FR.R3A_MIX if FR.fam_key(r[0], r[1], r[2]) == k)
        self.assertEqual((krep['small'][k]['kept'], krep['small'][k]['spares_used'], krep['small'][k]['stopped']),
                         (n, 1, False))
        self.assertEqual(len(kept), 150)
        self.assertIn('only train rows are dropped (a refused test or dev person is replaced by a spare)',
                      FR.static_problems(test, 'test', {}, {k: [0]}))
        self.assertEqual(reps['train']['dropped'], {})

    @needs_small_build
    def test_short_spares_cut_the_spare_rows(self):
        """Ruled 17 Nov: spares are 'up to' n_spares(n); the train split's spare rows shrink in proportion
        (spare_rows), the list still fills the 150 listed rows, and a family that runs out stops in select_kept."""
        test, _train, _reps, _src = built()
        skip = {f'dev{30000 + 7 * k}' for k in range(25)}
        src = FakeSource(skip_people=skip)
        rows, rep = ok(FR.generate, 'train', src, GB, avoid=test)
        self.assertEqual(rep['people'], {'n': 150, 'listed': 150, 'spares': 25, 'spares_short': 5,
                                         'skipped': {'split_guard': 25, 'gate': 0, 'table': 0}})
        self.assertEqual(rep['spare_rows'], FR.spare_rows(25))
        self.assertEqual(len(rows), 175)
        self.assertEqual(sum(r['spare'] for r in rows), 25)
        self.assertFalse(skip & {r['person_id'] for r in rows})
        self.assertEqual(FR.static_problems(rows, 'train', {}, {}, 25), [])
        self.assertTrue(FR.static_problems(rows, 'train'))
        listed = {r['person_id'] for r in rows if not r['spare']}
        self.assertEqual(listed, set(src.pick('small', 'dev30000-dev30199', 150)['list']))

    def test_spare_rows(self):
        mix = {FR.fam_key(f, r, v): sp for f, r, v, _n, sp, _t in FR.R3A_MIX}
        total = sum(mix.values())
        self.assertEqual(total, 44)
        self.assertEqual(FR.spare_rows(total), mix)
        self.assertEqual(set(FR.spare_rows(0).values()), {0})
        # 25 of the 44: one row each for the one-spare kinds in mix order until the shares of the larger kinds lead
        self.assertEqual(FR.spare_rows(25), {
            'face_delta': 1, 'skin_edit': 1, 'eyes_edit': 1, 'hair_edit': 1, 'iris_edit': 1, 'env_edit': 1,
            'camera_edit': 1, 'partial_update': 1, 'recovery/undo_replace/plain': 1, 'recovery/undo_replace/clamp': 1,
            'recovery/undo_replace_keep': 0, 'recovery/fix_traceback': 0, 'multi_edit': 1, 'recovery/fix_lookup': 0,
            'cannot_do': 1, 'plain_words': 3, 'relative_change': 2, 'colour_word': 2, 'style_and_colour': 1,
            'mixed_part': 2, 'not_found': 1, 'expr_set': 1, 'expr_change': 1})
        for m in range(total + 1):
            got = FR.spare_rows(m)
            self.assertEqual(sum(got.values()), m)
            self.assertTrue(all(0 <= got[k] <= mix[k] for k in mix))
            self.assertTrue(all(abs(got[k] - mix[k] * m / total) < 1 for k in mix))
            if m:
                self.assertTrue(all(got[k] >= v for k, v in FR.spare_rows(m - 1).items()))
        for bad in (total + 1, -1, True, 2.0, '3'):
            with raises(self, FR.BuildError, 'spare people for 44 spare rows', msg=repr(bad)):
                FR.spare_rows(bad)

    @needs_small_build
    def test_guard_refusals_are_redrawn_and_counted_per_family(self):
        rows, rep = ok(FR.generate, 'test', FakeSource(guard_rate=0.3), GB)
        pf = rep['per_family']
        face = ('face_delta', 'recovery/undo_replace/plain', 'recovery/undo_replace/clamp',
                'recovery/fix_traceback', 'recovery/undo_replace_keep')
        self.assertGreater(sum(pf[k]['guard_refused'] for k in face), 5)
        for k in ('skin_edit', 'eyes_edit', 'env_edit', 'camera_edit', 'partial_update'):
            self.assertEqual(pf[k]['guard_refused'], 0)
        src = FakeSource(guard_rate=0.3)
        for r in rows:
            start, auth = ok(FR.get_start, src, r['person_id'], FR.SPLITS['test']['block'])
            d = FR.draw_row(r['family'], r['recovery'], r['variant'], r['index'], FR.state_of(start['setup']),
                            FR.seed_rng('test', FR.fam_key(r['family'], r['recovery'], r['variant']), r['index'],
                                        r['attempt']), 'test')
            self.assertEqual(d['edit'], r['edit'])
            self.assertIsNone(FR.guard(src, auth, start, d['states']))
            if r['attempt']:
                prev = FR.draw_row(r['family'], r['recovery'], r['variant'], r['index'], FR.state_of(start['setup']),
                                   FR.seed_rng('test', FR.fam_key(r['family'], r['recovery'], r['variant']),
                                               r['index'], r['attempt'] - 1), 'test')
                self.assertEqual(FR.guard(src, auth, start, prev['states']), 'geometry')
        self.assertEqual(FR.static_problems(rows, 'test'), [])

    @needs_small_build
    def test_guard_retry_advances_past_a_blocked_face_control(self):
        src = FakeSource()
        real = src.precheck_adjust

        def block_eye_height(auth, start, adjusts):
            if any(a['name'] == 'face.adjust_eye_height' for a in adjusts):
                return {'ok': False, 'call': 0, 'code': 'flips', 'text': 'face: blocked eye_height',
                        'sums': {}, 'notes': [], 'rest_key': None, 'n_evaluated': 1}
            return real(auth, start, adjusts)

        src.precheck_adjust = block_eye_height
        rows, rep = ok(FR.generate, 'test', src, GB)
        self.assertEqual(rep['stopped'], {})
        self.assertEqual(len(rows), FR.SMALL_N['test'])
        self.assertFalse(any(r['edit']['call'] == 'face.adjust_eye_height' for r in rows))
        self.assertGreater(sum(f['guard_refused'] for f in rep['per_family'].values()), 0)

    @needs_small_build
    def test_the_guard_sees_every_face_state(self):
        src = FakeSource()
        rows, _ = ok(FR.generate, 'test', src, GB)
        seen = {canon_calls(c) for _p, c in src.guard_calls}
        for r in rows:
            if r['solver'] == 'undo_replace' and r['edit']['call'].startswith('face.'):
                self.assertIn(canon_calls([{'name': r['planted']['call'], 'args': dict(r['planted']['args'])}]), seen)
                self.assertIn(canon_calls([{'name': r['edit']['call'], 'args': dict(r['edit']['args'])}]), seen)
            if r['family'] == 'face_delta' or r['recovery'] == 'fix_traceback':
                self.assertIn(canon_calls([{'name': r['edit']['call'], 'args': dict(r['edit']['args'])}]), seen)
            if r['solver'] == 'keep':              # review N3: both keep states, the planted delta kept in the second
                p = [{'name': r['planted']['call'], 'args': dict(r['planted']['args'])}]
                e = [{'name': r['edit']['call'], 'args': dict(r['edit']['args'])}]
                pf, ef = p[0]['name'].startswith('face.'), e[0]['name'].startswith('face.')
                if pf:
                    self.assertIn(canon_calls(p), seen, r['id'])
                if ef:
                    self.assertIn(canon_calls(p + e if pf else e), seen, r['id'])
        self.assertTrue(any(r['solver'] == 'keep' and r['planted']['call'].startswith('face.') and
                            r['edit']['call'].startswith('face.') for r in rows))

    @needs_small_build
    def test_the_guard_gets_precheck_adjusts_form(self):
        src = FakeSource()
        ok(FR.generate, 'test', src, GB)
        faced = [a for _p, a in src.guard_calls if a]
        self.assertGreater(len(faced), 40)
        for adjusts in faced:
            for a in adjusts:
                self.assertEqual(set(a), {'name', 'args'})
                self.assertTrue(a['name'].startswith('face.adjust_'))
                self.assertEqual(set(a['args']), {'delta_mm'})
        self.assertEqual(sum(1 for _p, a in src.guard_calls if not a), 0)     # part 3's authority admits the face
        with raises(self, FR.BuildError, 'deltas only'):
            FR.guard(src, FakeAuthority('dev30400'), fake_start(src, 'dev30400'),
                     [[('skin.set_tone', {'tone': 'T1_light'})]])

    @needs_small_build
    def test_a_precheck_reply_of_another_shape_stops(self):
        good = {'ok': True, 'call': None, 'code': '', 'text': None, 'sums': {}, 'notes': [], 'rest_key': None,
                'n_evaluated': 1}
        no = dict(good, ok=False, call=0, code='geometry', text='refused')
        bads = [False, None, 'ok', dict(good, ok=1), dict(good, code='geometry'), dict(good, ok=False),
                dict(good, text=''), dict(good, call=0), dict(no, call=None), dict(no, text=None), dict(no, call=9),
                dict(no, call=True), dict(no, code='nonsense'), dict(good, sums=[]), dict(good, notes=None),
                dict(good, rest_key='x'), dict(good, n_evaluated=-1), dict(good, n_evaluated=1.0),
                dict(good, extra=1), {k: v for k, v in good.items() if k != 'sums'}]
        for bad in bads:
            src = FakeSource()
            src.precheck_adjust = lambda auth, start, adjusts, bad=bad: copy.deepcopy(bad)
            with raises(self, FR.BuildError, 'precheck_adjust', msg=str(bad)):
                FR.generate('test', src, GB)
        for code in FR.STOP_CODES:                 # a broken plan or evaluation stops the build: never a redraw
            src = FakeSource(guard_rate=0.3, guard_code=code)
            with raises(self, FR.BuildError, f'stops the build: {code}', msg=code):
                FR.generate('test', src, GB)
        for code in FR.REDRAW_CODES + ('v1_lid+edge', 'flips'):
            rows, rep = ok(FR.generate, 'test', FakeSource(guard_rate=0.3, guard_code=code), GB)
            self.assertGreater(sum(f['guard_refused'] for f in rep['per_family'].values()), 0, code)
        src = FakeSource()
        src.precheck_adjust = lambda auth, start, adjusts: dict(good)
        ok(FR.generate, 'test', src, GB)

    @needs_small_build
    def test_an_invalid_start_is_a_refused_person(self):
        """Review M1: a start check_start refuses (here the v1 layout: 3 redness rows) refuses that person only; it is
        counted per family with its reason, and the next spare takes its place."""
        test, _train, _rep, _src = built()
        victim = test[7]['person_id']
        src = FakeSource()
        real = src.small_start

        def three_redness(pid, *a, **k):
            st = real(pid, *a, **k)
            if pid == victim:
                st['setup'] = [c for c in st['setup'] if c['args'].get('region') not in ('forehead', 'ears')]
                st['setup_sha256'] = setup_sha(st['setup'])
            return st
        src.small_start = three_redness
        rows, rep = ok(FR.generate, 'test', src, GB)
        self.assertEqual(rep['people_refused'], 1)
        self.assertEqual(rows[7]['person_id'], 'dev30480')
        self.assertNotIn(victim, [r['person_id'] for r in rows])
        fam = FR.fam_key(test[7]['family'], test[7]['recovery'], test[7]['variant'])
        self.assertEqual(rep['per_family'][fam]['start_invalid'], 1)
        self.assertEqual(sum(f['start_invalid'] for f in rep['per_family'].values()), 1)
        self.assertEqual(list(rep['start_invalid_reasons'].values()), [1])
        self.assertIn('skin rows', list(rep['start_invalid_reasons'])[0])
        self.assertNotIn(victim, json.dumps(rep['start_invalid_reasons']))
        src = FakeSource()
        src.small_start = lambda pid, *a, **k: dict(real(pid, *a, **k), version='v0')
        with raises(self, FR.BuildError, 'out of spare people'):
            FR.generate('test', src, GB)

    @needs_small_build
    def test_start_r1_refusals_are_counted_per_family(self):
        test, _train, _rep, _src = built()
        victims = {test[3]['person_id'], test[40]['person_id']}
        rows, rep = ok(FR.generate, 'test', FakeSource(r1_people=victims), GB)
        self.assertEqual(rep['people_refused'], 2)
        self.assertEqual(sum(f['start_r1_refused'] for f in rep['per_family'].values()), 2)
        for i in (3, 40):
            fam = FR.fam_key(test[i]['family'], test[i]['recovery'], test[i]['variant'])
            self.assertGreaterEqual(rep['per_family'][fam]['start_r1_refused'], 1)
        self.assertFalse(victims & {r['person_id'] for r in rows})

    @needs_small_build
    def test_max_attempts_stops_a_family_only(self):
        """S4: a row with no draw in MAX_ATTEMPTS stops its family (recorded with its count); the others go on."""
        rows, rep = ok(FR.generate, 'test', FakeSource(guard_rate=1.0), GB)
        face = ('face_delta', 'recovery/undo_replace/clamp', 'recovery/fix_traceback')
        for k in face:
            self.assertIn(k, rep['stopped'])
            self.assertEqual(rep['stopped'][k]['rows'], 0)
            self.assertEqual(rep['per_family'][k]['attempts'], FR.MAX_ATTEMPTS)
        got = collections.Counter(FR.fam_key(r['family'], r['recovery'], r['variant']) for r in rows)
        for fam, rec, variant, _n, _sp, n_test in FR.R3A_MIX:
            k = FR.fam_key(fam, rec, variant)
            if k not in rep['stopped']:
                self.assertEqual(got[k], n_test, k)
        for k in ('skin_edit', 'eyes_edit', 'env_edit', 'camera_edit', 'partial_update'):
            self.assertNotIn(k, rep['stopped'])
        self.assertEqual(FR.static_problems(rows, 'test', {k: v['rows'] for k, v in rep['stopped'].items()}), [])
        self.assertTrue(FR.static_problems(rows, 'test'))

    @needs_small_build
    def test_small_start_gets_the_binding_and_ref1(self):
        src = FakeSource()
        ok(FR.generate, 'test', src, GB)
        b = src.bind
        self.assertEqual(len(src.start_calls), 80)
        for pid, gate, ledger, block_dir, ref in src.start_calls:
            self.assertIs(gate, b['gate'])
            self.assertIs(ledger, b['ledger'])
            self.assertEqual(block_dir, b['block_dirs'][FR.SPLITS['test']['block']])
            self.assertEqual(ref, 'ref1')
        for bind in (None, {}, dict(b, block_dirs=None), {k: v for k, v in b.items() if k != 'gates'},
                     dict(b, extra=1)):
            src = FakeSource()
            src.bind = bind
            with raises(self, FR.BuildError, 'bind'):
                FR.generate('test', src, GB)
        src = FakeSource()
        src.bind = dict(b, block_dirs={})
        with raises(self, FR.BuildError, 'no folder'):
            FR.generate('test', src, GB)

    def test_the_start_contract(self):
        src = FakeSource()
        good = fake_start(src, 'dev50400')
        blk = FR.SPLITS['test']['block']
        ok(FR.check_start, copy.deepcopy(good), 'dev50400', blk)

        def with_setup(rows):
            return dict(copy.deepcopy(good), setup=rows, setup_sha256=setup_sha(rows))

        st = good['setup']
        cam = [c for c in st if c['name'].startswith('camera.')]
        rest = [c for c in st if not c['name'].startswith('camera.')]
        face_row = {'name': 'doc.load_face', 'args': {'face_id': 'dev50400', 'library': 'identity_v21'}}
        cases = {
            'extra key': dict(good, extra=1),
            'no registry entry': {k: v for k, v in good.items() if k != 'registry_entry'},
            'no face': {k: v for k, v in good.items() if k != 'face'},
            'other person': dict(good, person_id='dev50401'),
            'other block': dict(good, block='dev51100-dev54699'),
            'face library': dict(good, face=dict(good['face'], library='identity_v22')),
            'no version': {k: v for k, v in good.items() if k != 'version'},
            'another version': dict(good, version='r3a_small_start_v0'),
            'another ref': dict(good, ref='ref2'),
            'no env note': dict(good, env_note=''),
            'recipe sha': dict(good, recipe_sha256='x'),
            'face id': dict(good, face=dict(good['face'], id='dev50401')),
            'face sha': dict(good, face=dict(good['face'], sha256='abc')),
            'face extra': dict(good, face=dict(good['face'], k=0)),
            'face state sha': dict(good, face_state_sha256='x' * 64),
            'a face row first': with_setup([face_row] + st),
            'a face row last': with_setup(st + [{'name': 'face.adjust_nose_length', 'args': {'delta_mm': 1.0}}]),
            'the start op as a row': with_setup([{'name': FR.START_FACE_OP, 'args': {}}] + st),
            'no tone': with_setup([c for c in st if c['name'] != 'skin.set_tone']),
            'no texture': with_setup([c for c in st if c['name'] != 'skin.set_texture']),
            'four redness rows': with_setup([c for c in st if c['args'].get('region') != 'chin']),
            'the v1 layout (3 redness rows)': with_setup([c for c in st if c['args'].get('region') not in
                                                          ('forehead', 'ears')]),
            'regions out of order': with_setup([dict(c, args=dict(c['args'], region={'nose': 'chin', 'chin': 'nose'}
                                                                   .get(c['args'].get('region'),
                                                                        c['args'].get('region'))))
                                                if c['name'] == 'skin.set_redness' else c for c in st]),
            'a repeated region': with_setup([dict(c, args=dict(c['args'], region='nose'))
                                             if c['args'].get('region') == 'chin' else c for c in st]),
            'camera before env': with_setup(rest[:-1] + cam + rest[-1:]),
            'no sclera': with_setup([c for c in st if c['name'] != 'eyes.set_sclera_brightness']),
            'three camera rows': with_setup(st[:-1]),
            'an ear delta': with_setup(st + [{'name': 'face.adjust_ear_length', 'args': {'delta_mm': 1.0}}]),
            'a hair row': with_setup(st + [{'name': 'hair.grow_style', 'args': {'style': 'x'}}]),
            'start_from': with_setup(st + [{'name': 'face.start_from', 'args': {}}]),
            'an R-1 value': with_setup([dict(c, args={'tone': 'old'}) if c['name'] == 'skin.set_tone' else c
                                        for c in st]),
            'an R-1 word in an env id': with_setup([dict(c, args=dict(c['args'], hdri_id='fake-old-1'))
                                                    if c['name'] == 'env.set_hdri' else c for c in st]),
            'a stale setup sha': dict(good, setup=[dict(c, args=dict(c['args'], index=0))
                                                   if c['name'] == 'skin.set_texture' else c for c in st]),
            'registry of another person': dict(good, registry_entry={'dev50401': good['registry_entry']['dev50400']}),
            'registry of another block': dict(good, registry_entry={'dev50400': dict(
                good['registry_entry']['dev50400'], block='dev51100-dev54699')}),
            'registry without a path': dict(good, registry_entry={'dev50400': {
                k: v for k, v in good['registry_entry']['dev50400'].items() if k != 'path'}}),
            'meta run': dict(good, meta=dict(good['meta'], run='r2')),
            'meta person': dict(good, meta=dict(good['meta'], person_id='x')),
            'meta face state': dict(good, meta=dict(good['meta'], face_state_sha256='0' * 64)),
            'meta recipe': dict(good, meta=dict(good['meta'], recipe_sha256='0' * 64)),
            'meta of another block': dict(good, meta=dict(good['meta'], block='dev51100-dev54699')),
            'meta without a block': dict(good, meta={k: v for k, v in good['meta'].items() if k != 'block'}),
            'registry recipe': dict(good, registry_entry={'dev50400': dict(good['registry_entry']['dev50400'],
                                                                           recipe_sha256='0' * 64)}),
            'registry face sha': dict(good, registry_entry={'dev50400': dict(good['registry_entry']['dev50400'],
                                                                             sha256='0' * 64)}),
            'licence tag': dict(good, licence_tag='test'),
        }
        if good['setup'][0]['args']['index'] == 0:
            del cases['a stale setup sha']
        for why, bad in cases.items():
            with raises(self, FR.BuildError, msg=why):
                FR.check_start(copy.deepcopy(bad), 'dev50400', blk)
        self.assertEqual(FR.start_layout_problems(st), [])
        self.assertTrue(any('not a setup row' in p for p in FR.start_layout_problems([face_row] + st)))

    @needs_small_build
    def test_a_changed_start_is_refused_at_episode_time(self):
        test, _train, _rep, _src = built()
        src = FakeSource()
        src.changed.add(test[0]['person_id'])
        with raises(self, FR.BuildError, 'changed'):
            FR.episode(test[0], src, GB)


def canon_calls(calls):
    return json.dumps(calls, sort_keys=True)


class TestScope(T.Base):
    @needs_small_build
    def test_no_s11_op_in_any_solution_o23(self):
        test, train, _rep, _src = built()
        self.assertEqual(len(FR.FEATURES), 23)
        self.assertEqual(set(FR.FEATURES), set(FR.SERVED_FACE))
        for f in ('ear_length', 'ear_protrusion', 'ear_height', 'ear_depth', 'occiput_projection', 'crown_height'):
            self.assertNotIn(f, FR.FEATURES)
        self.assertIn('face.mix_region', FR.S11_REFUSED)
        for r in test + train:
            for c in [r['edit']] + r['start_rows'] + ([r['planted']] if r['planted'] else []):
                self.assertNotIn(c['call'], FR.S11_REFUSED)
                self.assertIsNone(FR.r3a_op_problem(c['call'], dict(c['args'])))
            cells, _ = solved(FR.oracle_task(r))
            for s11 in FR.S11_REFUSED:
                self.assertNotIn(s11 + '(', ''.join(cells))
        rows = copy.deepcopy(test)
        rows[0]['edit'] = {'call': 'face.adjust_ear_length', 'args': [['delta_mm', 1.0]]}
        self.assertTrue(any('S11' in p for p in FR.row_problems(rows[0])))
        # gap 2: R3a's own wrapper refuses S11 and the unserved controls; the shared op_problem is unchanged
        for f in ('ear_length', 'ear_protrusion', 'occiput_projection', 'crown_height'):
            self.assertEqual(FR.r3a_op_problem(f'face.adjust_{f}', {'delta_mm': 1.0}),
                             f'face.adjust_{f}: S11-refused (O23)')
            self.assertIsNone(O.op_problem(f'face.adjust_{f}', {'delta_mm': 1.0}))
        self.assertEqual(set(FR.UNSERVED_FACE), {'face_length', 'lip_fullness', 'eye_size', 'eye_height_in_head',
                                                 'eye_depth', 'eye_spread', 'eyeball_size'})
        for f in FR.UNSERVED_FACE:
            self.assertEqual(FR.r3a_op_problem(f'face.adjust_{f}', {'delta_mm': 1.0}),
                             f'face.adjust_{f}: not served on the R3a server (it builds 23 face controls)')
            self.assertIsNone(O.op_problem(f'face.adjust_{f}', {'delta_mm': 1.0}))
        for f in FR.SERVED_FACE:
            self.assertIsNone(FR.r3a_op_problem(f'face.adjust_{f}', {'delta_mm': 1.0}))
        self.assertEqual(FR.r3a_op_problem('eyes.set_iris_melanin', {}), O.op_problem('eyes.set_iris_melanin', {}))

    @needs_small_build
    def test_every_kind_is_drawn(self):
        test, train, _rep, _src = built()
        used = {}
        for r in test + train:
            if r['family'] in FR.FAMILY_KINDS:
                call = r['edit']['call']
                if r['family'] == 'face_delta':
                    used.setdefault(r['family'], set()).add((call, 'delta_mm'))
                    continue
                kind = r['template'].split('/')[1]           # '<family>/<call>.<arg>/<template>'
                self.assertTrue(kind.startswith(call + '.'), r['id'])
                used.setdefault(r['family'], set()).add((call, kind[len(call) + 1:]))
        for fam, kinds in FR.FAMILY_KINDS.items():
            self.assertEqual(used[fam], set(kinds), fam)
        ops = {c for r in test + train for c in [r['edit']['call']]}
        for op in O.SKIN_OPS + O.EYES_OPS + O.CAMERA_OPS + ('env.set_hdri', 'env.add_light', 'env.set_grey_world'):
            self.assertIn(op, ops)

    @needs_small_build
    def test_no_fit_start_from_or_mix_anywhere(self):
        test, train, _rep, src = built()
        eps = [ok(FR.episode, r, src, GB) for r in test[:30] + train[:30]]
        specs = [{k: v for k, v in e['spec'].items() if k != 'system'} for e in eps]
        text = json.dumps([test, train, specs, [e['oracle'] for e in eps]])
        for w in ('fit_measured', 'start_from', 'mix_region', 'fit_args', 'reset_region', 'iris'):
            self.assertFalse(w in text, w)

    @needs_small_build
    def test_o22_curl_class_does_not_apply(self):
        test, train, _rep, _src = built()
        text = json.dumps([test, train])
        self.assertNotIn('curl', text)
        self.assertFalse(any(r['edit']['call'].startswith(('hair.', 'brows.', 'beard.', 'lashes.'))
                             for r in test + train))

    @needs_full_build
    def test_every_start_sets_its_skin_explicitly(self):
        test, train, _rep, src = built()
        for r in test[:40] + train[:40]:
            start = ok(FR.episode, r, src, GB)['start']           # the trusted op's rows, beside the spec
            names = [c['name'] for c in start['setup']]
            n = len(FR.skin_rows())
            self.assertEqual(n, 10)
            self.assertEqual(tuple(names[:n]), FR.skin_rows())
            self.assertEqual(tuple(c['args']['region'] for c in start['setup'][:n] if c['name'] == 'skin.set_redness'),
                             ('cheeks', 'nose', 'chin', 'forehead', 'ears'))
        full = ok(FR.full_episode, *full_args(src, 'dev30300'), 'r3a_test_full_000', GB, ref_shots=SHOTS)['spec']
        self.assertEqual(full['setup'], [])                  # start_calls draws the skin from start_seed at run time
        self.assertEqual(full['start_seed'], FR.start_seed('r3a_test_full_000'))

    def test_skin_rows_need_texture_and_tone(self):
        """AW13: skin_rows refuses an r3a_target.skin_spec that does not write set_texture and set_tone."""
        real = TG.skin_spec
        TG.skin_spec = _skin_spec_without_tone
        try:
            with raises(self, FR.BuildError, 'not the skin calls'):
                FR.skin_rows()
        finally:
            TG.skin_spec = real
        self.assertEqual(FR.skin_rows()[:2], ('skin.set_texture', 'skin.set_tone'))

    @needs_small_build
    def test_features_only_as_values(self):
        test, train, _rep, src = built()
        keys = set(k for k in walk([test, train]) if isinstance(k, str))
        for k in FR.NESTED_KEYS:
            self.assertNotIn(k, [x for x in walk_keys([test, train])])
        vals = json.dumps([test, train])
        self.assertIn('face.adjust_face_width_cheekbones', vals)
        self.assertIn('"face_frac"', vals)
        for r in test[:20]:
            ep = ok(FR.episode, r, src, GB)
            self.assertEqual([k for k in walk_keys([ep['task'], ep['spec']['meta']]) if k in FR.NESTED_KEYS], [])
        self.assertTrue(keys)
        bad = copy.deepcopy(test[0])
        bad['extra'] = {'face_y': 0.4}
        self.assertTrue(any('nested' in p for p in FR.row_problems(bad)))

    @needs_small_build
    def test_r1_words_are_absent_and_caught(self):
        test, train, _rep, src = built()
        for r in test + train:
            for t in [r['instruction'], r['template'], r['id']] + [h['cell'] for h in r['history']]:
                self.assertEqual(FR.r1_hits(t), [], t)
        for t in ('age young', 'an old face', 'the preset', 'middle', 'ages',
                  'patchy_young', 'old_x', 'older-skin', 'fake-old-1', 'Presets9', 'OLD'):
            self.assertTrue(FR.r1_hits(t), t)                # M2 / N1: tokens split on [^A-Za-z]+, case-folded
        for t in ('image', 'average', 'hold', 'T2_medium', 'stage', 'ref1', 'distance_m', 'f-number', 'F-number',
                  'mm', 'model', 'boldness', 'manner', 'agent'):
            self.assertEqual(FR.r1_hits(t), [], t)
        bad = copy.deepcopy(test[0])
        bad['instruction'] += ' Make the face look old.'
        self.assertTrue(any('R-1' in p for p in FR.row_problems(bad)))
        ep = ok(FR.episode, test[0], src, GB)
        sp = copy.deepcopy(ep['spec'])
        sp['opening'] = [{'user': 'Build the person: an older face.'}]
        with raises(self, FR.BuildError, 'R-1'):
            FR.finish_spec(sp)


def walk_keys(x):
    if isinstance(x, dict):
        for k, v in x.items():
            yield k
            yield from walk_keys(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from walk_keys(v)


class TestValues(T.Base):
    @needs_small_build
    def test_numbers_are_stated(self):
        test, train, _rep, _src = built()
        for r in test + train:
            for a, v in r['edit']['args']:
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    where = [h['cell'] for h in r['history']] if r['recovery'] == 'fix_traceback' else \
                        [r['instruction']]
                    self.assertTrue(any(O.stated(v, t) for t in where), (r['id'], a, v))
            if r['recovery'] == 'fix_traceback':
                self.assertFalse(any(O.stated(v, r['instruction']) for _a, v in r['edit']['args']))
        bad = copy.deepcopy([r for r in test if r['family'] == 'face_delta'][0])
        v = round(bad['edit']['args'][0][1] + 0.1, 1)
        bad['edit']['args'][0][1] = v
        probs = FR.row_problems(bad)
        self.assertIn(f'{bad["id"]}: delta_mm={v} is not stated', probs)
        self.assertTrue(any('the oracle refuses it' in p for p in probs))
        tone = copy.deepcopy([r for r in test + train if r['edit']['call'] == 'skin.set_tone'][0])
        other = [t for t in FR.api_range('skin.set_tone', 'tone') if t not in tone['instruction']][0]
        tone['edit']['args'] = [['tone', other]]
        self.assertIn(f'{tone["id"]}: tone={other!r} is not stated', FR.row_problems(tone))
        fix = copy.deepcopy([r for r in test if r['recovery'] == 'fix_traceback'][0])
        self.assertEqual(FR.row_problems(fix), [])
        fix['instruction'] += f' Use {fix["edit"]["args"][0][1]} mm.'     # the review's fix_text_check_off
        self.assertIn(f'{fix["id"]}: fix_traceback states its value in the instruction', FR.row_problems(fix))
        fix = copy.deepcopy([r for r in test if r['recovery'] == 'fix_traceback'][0])
        fix['history'] = [{'cell': FR.cell_of(fix['edit']['call'], fix['edit']['args'])}]
        self.assertIn(f'{fix["id"]}: the failed cell is the correct call', FR.row_problems(fix))

    def test_bands_lie_inside_the_api_ranges(self):
        for (call, arg), (lo, hi, dp, step) in FR.NUM.items():
            r = FR.api_range(call, arg)
            self.assertTrue(r[0] <= lo < hi <= r[1], (call, arg))
            self.assertIn(dp, (0, 1, 2))
        self.assertTrue(all(abs(v) <= 25 for v in FR.NUM[('camera.set_view', 'yaw_deg')][:2]))

    @needs_small_build
    def test_drawn_values_are_in_range(self):
        test, train, _rep, _src = built()
        for r in test + train:
            for c in [r['edit']] + r['start_rows'] + ([r['planted']] if r['planted'] else []):
                self.assertEqual(FR.value_problems(c['call'], c['args']), [], r['id'])
                if c['call'] == 'camera.set_view':
                    self.assertTrue(all(abs(v) <= 25 for a, v in c['args'] if a == 'yaw_deg'))

    @needs_small_build
    def test_the_clamp_variant_clamps_without_the_undo(self):
        test, train, _rep, _src = built()
        clamp = [r for r in test + train if r['variant'] == 'clamp']
        self.assertEqual(len(clamp), 8)
        for r in clamp:
            w, v = r['planted']['args'][0][1], r['edit']['args'][0][1]
            b = FAM.DELTA_BOUND[r['edit']['call'][len('face.adjust_'):]]
            self.assertGreater(abs(w) + abs(v), b)
            self.assertEqual(w > 0, v > 0)
            self.assertLessEqual(max(abs(w), abs(v)), b)

    @needs_small_build
    def test_the_too_much_text_only_when_the_replacement_is_smaller(self):
        """N2: the clamp variant's 'too much' template only when |replacement| < |planted|."""
        test, train, _rep, _src = built()
        clamp = [r for r in test + train if r['variant'] == 'clamp']
        n_much = 0
        for r in clamp:
            w, v = r['planted']['args'][0][1], r['edit']['args'][0][1]
            if 'too much' in r['instruction']:
                n_much += 1
                self.assertLess(abs(v), abs(w), r['id'])
        self.assertTrue(any(abs(r['edit']['args'][0][1]) >= abs(r['planted']['args'][0][1]) for r in clamp))
        rows = []
        for i in range(200):                # the rule over many draws, not only this mix's 9 rows
            d = FR.draw_row('recovery', 'undo_replace', 'clamp', i, {}, FR.seed_rng('n2', i), 'test')
            w, v = d['planted']['args'][0][1], d['edit']['args'][0][1]
            rows.append(('too much' in d['instruction'], abs(v) < abs(w)))
        self.assertTrue(any(a for a, _b in rows) and any(not b for _a, b in rows))
        self.assertFalse(any(a and not b for a, b in rows))

    @needs_small_build
    def test_plain_undo_replace_goes_the_other_way(self):
        test, train, _rep, _src = built()
        for r in test + train:
            if r['variant'] == 'plain' and r['edit']['call'].startswith('face.'):
                self.assertNotEqual(r['planted']['args'][0][1] > 0, r['edit']['args'][0][1] > 0)
            if r['solver'] == 'undo_replace':
                self.assertNotEqual(r['planted']['args'], r['edit']['args'])

    @needs_small_build
    def test_fix_traceback_cells_fail_and_name_the_feature(self):
        test, train, _rep, _src = built()
        fix = [r for r in test + train if r['recovery'] == 'fix_traceback']
        self.assertEqual(len(fix), 18)
        for r in fix:
            cell = r['history'][0]['cell']
            self.assertNotEqual(cell, FR.cell_of(r['edit']['call'], r['edit']['args']))
            m = re.fullmatch(r'cg\.face\.adjust_(\w+)\((\w+)=(-?\d+\.\d)\)', cell)
            self.assertIsNotNone(m, cell)
            if m.group(2) == 'delta_mm':
                self.assertNotIn(m.group(1), FAM.DELTA_BOUND)
            else:
                self.assertEqual('face.adjust_' + m.group(1), r['edit']['call'])
                self.assertIn(m.group(2), FR.FIX_KWARGS)


class TestSpecs(T.Base):
    @needs_small_build
    def test_small_specs_pass_the_runner(self):
        test, train, _rep, src = built()
        sysd = ok(FR.system_r3a)
        for r in test + train[:60]:
            ep = ok(FR.episode, r, src, GB)
            spec = ep['spec']
            self.assertEqual(E.spec_problems(spec), [])
            self.assertLessEqual(set(spec), E.SPEC_KEYS)
            self.assertEqual(spec['system'], sysd)
            self.assertEqual((spec['kind'], spec['family'], spec['task_id']), ('small', r['family'], r['id']))
            self.assertEqual(ep['task']['family'], r['family'])
            self.assertEqual(ep['task']['recovery'], r['recovery'])
            got = R.task_of(spec, ep['task'], {FR.SYSTEM_FILE: sysd['sha256']})
            self.assertIsNone(EX.task_problem(got))
            released = fake_start(src, r['person_id'])
            self.assertEqual(spec['setup'], [{'name': c['call'], 'args': dict(c['args'])} for c in r['start_rows']])
            self.assertEqual(ep['start'], released)            # the trusted op's start, beside the spec
            self.assertNotIn('start_seed', spec)
            self.assertFalse(any(c['name'].startswith(('face.', 'doc.')) or c['name'] == FR.START_FACE_OP
                                 for c in spec['setup']))
            self.assertNotIn('refs', spec)
            self.assertNotIn('"image"', json.dumps(spec['opening']))
            self.assertNotIn('template', spec)
            users = [s['user'] for s in spec['opening'] if 'user' in s]
            self.assertEqual(users[-1], r['instruction'])
            if r['history']:
                self.assertEqual(spec['opening'][0], {'user': PL.RECOVERY_OPENING})
                self.assertEqual(spec['opening'][1], {'context': PL.render_calls(
                    [{'name': 'python', 'args': {'code': r['history'][0]['cell']}}])})
            else:
                self.assertEqual(spec['opening'], [{'user': r['instruction']}])

    @needs_small_build
    def test_an_unknown_spec_key_is_refused(self):
        test, _train, _rep, src = built()
        spec = ok(FR.episode, test[0], src, GB)['spec']
        for k in ('person', 'groom_builder', 'library', 'version'):
            with raises(self, FR.BuildError, 'SPEC_KEYS'):
                FR.finish_spec(dict(copy.deepcopy(spec), **{k: 'x'}))
        with raises(self, FR.BuildError):
            FR.finish_spec(dict(copy.deepcopy(spec), meta=dict(spec['meta'], age=30)))

    @needs_small_build
    def test_a_small_task_hands_out_no_image(self):
        test, _train, _rep, src = built()
        spec = ok(FR.episode, test[0], src, GB)['spec']
        ref = {'image_id': 'ref1', 'view': 'front', 'size': [768, 1024], 'file': '/x/ref1.png'}
        for bad in (dict(copy.deepcopy(spec), refs=[ref]),
                    dict(copy.deepcopy(spec), opening=[{'user': [{'type': 'text', 'text': test[0]['instruction']},
                                                                 {'type': 'image', 'ref': 'ref1'}]}])):
            with raises(self, FR.BuildError, 'no image'):
                FR.finish_spec(bad)

    @needs_small_build
    def test_r1_words_in_a_spec_are_refused(self):
        test, _train, _rep, src = built()
        rows = [r for r in test if r['history']]
        spec = ok(FR.episode, test[0], src, GB)['spec']
        hist = ok(FR.episode, rows[0], src, GB)['spec']
        self.assertEqual(FR.finish_spec(copy.deepcopy(spec)), spec)
        for word in ('older', 'a young person', 'Preset', 'aged'):
            bad = copy.deepcopy(spec)
            bad['opening'][-1] = {'user': f'{bad["opening"][-1]["user"]} Make it {word}.'}
            with raises(self, FR.BuildError, 'R-1 words in the spec'):
                FR.finish_spec(bad)
            bad = copy.deepcopy(hist)
            ks = [i for i, st in enumerate(bad['opening']) if 'context' in st]
            self.assertTrue(ks, 'a recovery spec runs its planted cell as a context step')
            k = ks[0]
            code = rows[0]['history'][0]['cell'] + f'  # {word}'
            bad['opening'][k] = {'context': PL.render_calls([{'name': 'python', 'args': {'code': code}}])}
            with raises(self, FR.BuildError, 'R-1 words in the spec'):
                FR.finish_spec(bad)

    @needs_full_build
    def test_r3a_never_reaches_sim2(self):
        test, train, _rep, src = built()
        objs = [ok(FR.episode, r, src, GB)['spec'] for r in test[:10]] + test[:10] + train[:10] + \
            [ok(FR.full_episode, *full_args(src, 'dev30300'), 'r3a_test_full_000', GB, ref_shots=SHOTS)['spec']]
        for o in objs:
            with raises(self, (ValueError, RuntimeError)):
                D.sim2_task_check(o, 'r3a test')
        with open(os.path.join(T.R2, 'families_r3a.py'), encoding='utf-8') as f:
            tree = ast.parse(f.read())
        called = {n.func.id if isinstance(n.func, ast.Name) else getattr(n.func, 'attr', None)
                  for n in ast.walk(tree) if isinstance(n, ast.Call)}
        imported = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
        for name in ('E7World', 'Sim2', 'task_world', 'episode_world', 'dry_world', 'full_example', 'sim2_post_e7',
                     'sim2_task_check'):
            self.assertNotIn(name, called)
        self.assertFalse(imported & {'drive', 'make_example', 'sim2'}, imported)

    @needs_full_build
    def test_full_episode_spec(self):
        src = FakeSource()
        ep = ok(FR.full_episode, *full_args(src, 'dev30300'), 'r3a_test_full_000', GB, ref_shots=SHOTS)
        spec = ep['spec']
        self.assertEqual(E.spec_problems(spec), [])
        self.assertEqual((spec['kind'], spec['family'], spec['max_turns'], spec['budget']),
                         ('full', 'full_episode', O.TURN_CAP_FULL, O.BUDGET))
        self.assertEqual([r['image_id'] for r in spec['refs']], ['ref1', 'ref2', 'ref3'])
        released = src.full_target('dev30300')['refs']             # ruling (b), 17 Nov (P24c f1): image_sha256, shot
        self.assertEqual(spec['refs'], [{'image_id': r['image_id'], 'view': r['view'], 'size': r['size'],
                                         'file': r['file'], 'image_sha256': r['image_sha256'], 'shot': r['image_id']}
                                        for r in released])
        self.assertTrue(all(isinstance(r['shot'], str) and r['shot'] == r['image_id'] for r in spec['refs']))
        content = spec['opening'][0]['user']
        self.assertEqual(content[1:], [{'type': 'image', 'ref': f'ref{k}'} for k in (1, 2, 3)])
        text = content[0]['text']
        self.assertEqual(text, 'Build the person in the reference photos as a photoreal head, then submit. The '
                               'reference photos are the images after this text, and the same images are in cg.refs: '
                               'ref1 (front), ref2, ref3. All of them are lit the same way (park nature light). '
                               'Budget: 24 renders.')
        self.assertEqual(O.light_query(content), 'park nature')
        self.assertEqual(FR.r1_hits(text), [])
        self.assertNotIn('/task/', text)
        self.assertEqual(ep['task'], {'family': 'full_episode', 'recovery': None})
        self.assertIsNone(ep['oracle'])
        for k in ('face_state_sha256', 'recipe_sha256'):          # P25's check_meta reads both from the spec meta
            self.assertEqual(spec['meta'][k], src.meta('dev30300')[k])
        self.assertEqual(spec['setup'], [])
        seed = int.from_bytes(hashlib.sha256('\x00'.join([FR.SALT, 'start_seed', 'r3a_test_full_000']).encode())
                              .digest()[:8], 'big')                # computed here, not with the code under test
        self.assertEqual(spec['start_seed'], seed)
        self.assertEqual(ep['start'], {'face': FR.pool_face(), 'seed': seed})
        self.assertNotIn('doc.load_face', json.dumps(spec))
        self.assertNotIn(FR.START_FACE_OP, json.dumps(spec))
        good = src.full_target('dev30301')
        for bad in (dict(good, refs=good['refs'][:1]), dict(good, refs=good['refs'] + [dict(good['refs'][0])]),
                    dict(good, refs=[good['refs'][1], good['refs'][0], good['refs'][2]]),
                    dict(good, refs=[dict(good['refs'][0], view='left34')] + good['refs'][1:]),
                    dict(good, light='park_nature'), dict(good, refs=[dict(good['refs'][0], extra=1)]),
                    dict(good, refs=[dict(good['refs'][0], image_sha256='x')] + good['refs'][1:]),
                    {k: v for k, v in good.items() if k != 'licence_tag'}, dict(good, person_id='dev30302')):
            with raises(self, FR.BuildError, msg=str(bad)[:80]):
                FR.full_episode(copy.deepcopy(bad), src.full_start('dev30301'), src.target_table(block_of('dev30301')),
                                't', GB, ref_shots=SHOTS)

    @needs_full_build
    def test_full_people_one_each_with_spares(self):
        eps, rep = ok(FR.generate_full, 'test', FakeSource(refuse_people={'dev30301'}), GB)
        pids = [e['spec']['meta']['person_id'] for e in eps]
        self.assertEqual(len(eps), 25)
        self.assertEqual(len(set(pids)), 25)
        self.assertNotIn('dev30301', pids)
        self.assertEqual(pids[-1], 'dev30325')
        self.assertEqual((rep['people_refused'], rep['people_invalid']), (1, 0))
        self.assertNotIn('start_r1_refused', rep)
        self.assertEqual(rep['start_seeds'], {e['spec']['task_id']: e['spec']['start_seed'] for e in eps})
        self.assertEqual(list(rep['start_seeds']), [f'r3a_test_full_{k:03d}' for k in range(25)])
        self.assertEqual(len(set(rep['start_seeds'].values())), 25)
        tr, rep = ok(FR.generate_full, 'train', FakeSource(refuse_people={'dev30000'}), GB)
        tp = [e['spec']['meta']['person_id'] for e in tr]
        self.assertEqual(len(tp), 120)                     # P26b, 17 Nov: 100 primaries, then 20 spares in order
        self.assertEqual(tp[-1], 'dev30120')
        self.assertEqual(len(set(tp)), 120)
        self.assertEqual([(e['split'], e['index'], e['spare']) for e in tr],
                         [('train', k, k >= 100) for k in range(120)])
        self.assertEqual([e['spec']['task_id'] for e in tr], [f'r3a_train_full_{k:03d}' for k in range(120)])
        self.assertTrue(all(set(e) == set(FR.FULL_ENTRY_KEYS) for e in tr + eps))
        self.assertEqual((rep['primary'], rep['spare_episodes'], rep['episodes']), (100, 20, 120))
        self.assertEqual([(e['index'], e['spare']) for e in eps], [(k, False) for k in range(25)])


class TestFullContract(T.Base):
    """P26a part 3 (v2) for full episodes, on the fake: the release, the pooled-mean start (S2) and the table lookup."""

    def test_the_start_is_the_pooled_mean_from_r3a_faces(self):
        with open(os.path.join(ROOT, 'runner', 'r3a_faces.py'), encoding='utf-8') as f:
            src_text = f.read()
        # the start slot's state: R3b's plain mean of the free library heads
        self.assertIn("T_START_POOL_SHA = '3cb9c79ca4facadca2c23391f4548abe8ea3dd4b0285bde3d7f6ef89fe0a729d'", src_text)
        self.assertIn("POOL_MEAN_FACE = 'r3a_pool_mean'", src_text)
        self.assertEqual(FR.pool_face(), {'library': 'identity_v21', 'id': 'r3a_pool_mean',
                                          'sha256': '3cb9c79ca4facadca2c23391f4548abe8ea3dd4b0285bde3d7f6ef89fe0a729d'})
        self.assertEqual(FR.target_module().T_START_POOL_SHA, FR.pool_face()['sha256'])
        src = FakeSource()
        rel, start, table = full_args(src, 'dev50800')
        for face in (dict(start['face'], sha256='0' * 64), dict(start['face'], id='dev50800'),
                     dict(start['face'], library='identity_v22'), {'library': 'identity_v21', 'id': 'r3a_pool_mean'},
                     dict(start['face'], sha256=src.shas('dev50800')[0])):
            with raises(self, FR.BuildError, 'pooled mean', msg=str(face)):
                FR.full_episode(rel, dict(start, face=face), table, 't', GB, ref_shots=SHOTS)

    def test_a_full_start_has_no_rows(self):
        """Ruled 17 Nov: a full start is exactly {face}, the pooled mean; its rows are start_calls' at run time, so a
        source that hands rows (a face row, a skin row) is refused."""
        src = FakeSource()
        rel, start, table = full_args(src, 'dev50800')
        self.assertEqual(start, {'face': FR.pool_face()})
        for setup in ([], [{'name': 'skin.set_texture', 'args': {'index': 40}}],
                      [{'name': 'doc.load_face', 'args': {'face_id': 'dev50800', 'library': 'identity_v21'}}]):
            with raises(self, FR.BuildError, r"a full start is exactly \('face',\)", msg=str(setup)):
                FR.full_episode(rel, dict(start, setup=setup), table, 't', GB, ref_shots=SHOTS)
        with raises(self, FR.BuildError, 'a full start is exactly'):
            FR.full_episode(rel, {}, table, 't', GB, ref_shots=SHOTS)

    def test_start_seed(self):
        """start_seed(task_id): the first 8 bytes of sha256(SALT, 'start_seed', task_id), big-endian, in 0 .. 2^64 - 1
        (scene_server prim/skin's range); a different task_id or salt gives another seed."""
        for tid in ('r3a_test_full_000', 'r3a_train_full_099', 'x'):
            h = hashlib.sha256(f'{FR.SALT}\x00start_seed\x00{tid}'.encode()).digest()
            self.assertEqual(FR.start_seed(tid), int.from_bytes(h[:8], 'big'))
            self.assertTrue(0 <= FR.start_seed(tid) < 2 ** 64)
        self.assertNotEqual(FR.start_seed('r3a_test_full_000'), FR.start_seed('r3a_test_full_001'))
        for bad in ('', None, 3):
            with raises(self, FR.BuildError, 'task_id', msg=repr(bad)):
                FR.start_seed(bad)

    @needs_full_build
    def test_finish_spec_and_start_seed(self):
        """start_seed is in the runner's SPEC_KEYS since P24c (main 716156e): finish_spec checks it
        (full only, an int in 0 .. 2^64 - 1) and hands the runner's spec_problems the whole spec, which applies the
        same rule (the temporary strip is gone)."""
        src = FakeSource()
        spec = ok(FR.full_episode, *full_args(src, 'dev30300'), 'r3a_test_full_000', GB, ref_shots=SHOTS)['spec']
        for bad, why in ((2 ** 64, 'start_seed, an int'), (-1, 'start_seed, an int'), (True, 'start_seed, an int'),
                         (1.0, 'start_seed, an int'), (None, 'start_seed, an int')):
            with raises(self, FR.BuildError, why, msg=repr(bad)):
                FR.finish_spec(dict(spec, start_seed=bad))
        with raises(self, FR.BuildError, 'a full spec carries start_seed'):
            FR.finish_spec({k: v for k, v in spec.items() if k != 'start_seed'})
        test, _train, _rep, bsrc = built()
        small = ok(FR.episode, test[0], bsrc, GB)['spec']
        with raises(self, FR.BuildError, 'only a full spec carries start_seed'):
            FR.finish_spec(dict(small, start_seed=1))
        with raises(self, FR.BuildError, "spec keys \\['seed'\\]"):
            FR.finish_spec(dict(spec, seed=1))
        self.assertFalse(hasattr(FR, 'R3A_SPEC_KEYS'))         # P24c landed (main 716156e): the strip is gone
        self.assertIn('start_seed', E.SPEC_KEYS)
        self.assertEqual(E.spec_problems(spec), [])
        self.assertEqual(E.spec_problems(dict(spec, start_seed=2 ** 64)), ['start_seed is an int in 0..2^64-1'])
        self.assertEqual(len(E.spec_problems(dict(small, start_seed=1))), 1)
        self.assertIn("start_seed is a full task's only", E.spec_problems(dict(small, start_seed=1))[0])
        seen, real = [], E.spec_problems                         # the runner's check sees the whole spec
        E.spec_problems = lambda s: seen.append(copy.deepcopy(s)) or real(s)
        try:
            self.assertEqual(FR.finish_spec(copy.deepcopy(spec)), spec)
        finally:
            E.spec_problems = real
        self.assertEqual(seen, [spec])

    def test_ref1_is_the_front_view(self):
        """check_release alone (the table's own view check aside): ref1 is the front view, the refs ref1..refN."""
        rel = FakeSource().full_target('dev50800')
        ok(FR.check_release, copy.deepcopy(rel), 'dev50800')
        for bad in ([dict(rel['refs'][0], view='left34')] + rel['refs'][1:],
                    [rel['refs'][0], dict(rel['refs'][1], image_id='ref3'), rel['refs'][2]]):
            with raises(self, FR.BuildError, 'ref1', msg=str(bad)[:60]):
                FR.check_release(dict(copy.deepcopy(rel), refs=copy.deepcopy(bad)), 'dev50800')

    def test_the_start_never_carries_the_target(self):
        src = FakeSource()
        rel, start, table = full_args(src, 'dev50800')
        own = src.character('dev50800')
        with raises(self, FR.BuildError, 'a full start is exactly'):     # a full start holds no rows at all
            FR.full_episode(rel, dict(start, setup=own), table, 't', GB, ref_shots=SHOTS)

    @needs_full_build
    def test_the_table_lookup(self):
        src = FakeSource()
        rel, start, table = full_args(src, 'dev30300')
        ok(FR.full_episode, rel, start, table, 't', GB, ref_shots=SHOTS)
        self.assertIsInstance(table, TT.TargetTable)
        self.assertEqual(FR.table_row(table, rel, 'dev30300', SHOTS)['refs_sha256'],
                         TT.refs_sha256([r['image_sha256'] for r in rel['refs']]))
        other = src.full_target('dev30301')
        cases = {
            'refs of nobody': dict(rel, refs=[dict(r, image_sha256='0' * 64) for r in rel['refs']]),
            'refs in another order': dict(rel, refs=[rel['refs'][0], rel['refs'][2], rel['refs'][1]]),
            'another person\'s refs': dict(rel, refs=[dict(r, file=o['file']) for r, o in zip(rel['refs'],
                                                                                         other['refs'])]),
            'another face sha': dict(rel, meta=dict(rel['meta'], face_state_sha256='1' * 64)),
            'another recipe sha': dict(rel, meta=dict(rel['meta'], recipe_sha256='2' * 64)),
            'meta of another block': dict(rel, meta=dict(rel['meta'], block='dev30400-dev30509')),
            'meta without a block': dict(rel, meta={k: v for k, v in rel['meta'].items() if k != 'block'}),
        }
        cases['another person\'s refs']['refs'] = [dict(r, image_sha256=o['image_sha256'])
                                                    for r, o in zip(rel['refs'], other['refs'])]
        for why, bad in cases.items():
            with raises(self, FR.BuildError, msg=why):
                FR.full_episode(copy.deepcopy(bad), start, table, 't', GB, ref_shots=SHOTS)
        row = table.row_for_refs([r['image_sha256'] for r in rel['refs']])
        for why, mut in (('a ref view', lambda r: r['refs'][1].update(view='front')),
                         ('a ref shot', lambda r: r['refs'][0].update(shot='s9')),
                         ('another face id', lambda r: r['face'].update(face_id='dev30301')),
                         ('a face row in the character', lambda r: r['character'].append(
                             {'name': 'face.set_delta', 'args': {}}))):
            bad = copy.deepcopy(row)
            mut(bad)
            t2 = FakeTable([bad], block_of('dev30300'))
            t2.check_meta = lambda r, m: None
            with raises(self, FR.BuildError, msg=why):
                FR.full_episode(copy.deepcopy(rel), start, t2, 't', GB, ref_shots=SHOTS)
        ok(FR.full_episode, rel, start, FakeTable([row], block_of('dev30300')), 't', GB, ref_shots=SHOTS)
        bare = dict(rel, meta={k: v for k, v in rel['meta'].items() if k != 'block'})
        for r, blk in ((rel, None), (rel, ''), (rel, 'dev30400-dev30509'), (bare, None)):   # main 5bc72a6: meta.block
            with raises(self, FR.BuildError, 'meta.block', msg=repr(blk)):                 # is the table's block
                FR.full_episode(copy.deepcopy(r), start, FakeTable([row], blk), 't', GB, ref_shots=SHOTS)

    def test_the_table_shot_is_the_records(self):
        """P26b: a released ref names its ref on both sides (image_id and shot, as admit_release binds it),
        while target_table writes {ref: the ref name, shot: the record's shot name}. table_row matches the table's ref
        to the released image_id and shot, and the table's shot to the shot the record maps that ref to (ref_shots),
        never to the released shot."""
        src = FakeSource()
        rel, start, table = full_args(src, 'dev50800')
        self.assertTrue(all(r['image_id'] == r['shot'] == ref and ref != shot
                            for r, (ref, shot) in zip(rel['refs'], SHOTS)))
        row = ok(FR.table_row, table, rel, 'dev50800', SHOTS)
        self.assertEqual([(t['ref'], t['shot']) for t in row['refs']], [tuple(x) for x in SHOTS])
        ok(FR.table_row, table, rel, 'dev50800', [list(x) for x in SHOTS])
        old = dict(rel, refs=[dict(r, shot=sh) for r, (_ref, sh) in zip(rel['refs'], SHOTS)])
        swapped = [SHOTS[1], SHOTS[0], SHOTS[2]]
        for why, (r, shots) in {
                'the released shot is the shot name': (old, SHOTS),
                'the record maps the refs to other shots': (rel, [(a, b) for (a, _), (_, b) in zip(SHOTS, swapped)]),
                'the record names other refs': (rel, [('ref2', 's1'), ('ref1', 's2'), ('ref3', 's3')]),
                'one pair short': (rel, SHOTS[:2]),
                'a pair of one': (rel, [('ref1',)] + list(SHOTS[1:])),
                'a string for a pair': (rel, ['r1', SHOTS[1], SHOTS[2]]),
                'an empty shot name': (rel, [('ref1', '')] + list(SHOTS[1:])),
                'no pairs': (rel, None)}.items():
            with raises(self, FR.BuildError, msg=why):
                FR.table_row(table, copy.deepcopy(r), 'dev50800', shots)
        same = copy.deepcopy(table.row_for_refs([r['image_sha256'] for r in rel['refs']]))
        for t in same['refs']:
            t['shot'] = t['ref']                                       # a table whose shots are the ref names
        with raises(self, FR.BuildError, 'the table row\'s refs are not the released refs'):
            FR.table_row(FakeTable([same], block_of('dev50800')), rel, 'dev50800', SHOTS)
        ok(FR.table_row, FakeTable([same], block_of('dev50800')), rel, 'dev50800', [(x, x) for x, _ in SHOTS])

    @needs_full_build
    def test_full_refusals_are_counted_and_spares_used(self):
        src = FakeSource()
        real = src.full_start
        src.full_start = lambda pid: dict(real(pid), setup=[{'name': 'doc.load_face', 'args': {'face_id': pid}}]) \
            if pid == 'dev30302' else real(pid)
        eps, rep = ok(FR.generate_full, 'test', src, GB)
        self.assertEqual((rep['people_refused'], rep['people_invalid']), (1, 1))
        self.assertNotIn('dev30302', [e['spec']['meta']['person_id'] for e in eps])
        self.assertEqual(len(rep['invalid_reasons']), 1)
        self.assertNotIn('dev30302', json.dumps(rep['invalid_reasons']))
        src = FakeSource()
        src.full_start = lambda pid: dict(real(pid), face=dict(FR.pool_face(), sha256='0' * 64)) \
            if pid == 'dev30303' else real(pid)
        eps, rep = ok(FR.generate_full, 'test', src, GB)
        self.assertEqual((rep['people_refused'], rep['people_invalid']), (1, 1))
        self.assertIn('pooled mean', list(rep['invalid_reasons'])[0])
        self.assertEqual(src.table_calls, ['dev30300-dev30329'])


class TestSystemText(T.Base):
    def test_the_file_is_the_generated_text(self):
        sysd = ok(FR.system_r3a)
        with open(FR.SYSTEM_PATH, 'rb') as f:
            b = f.read()
        self.assertEqual(sysd['sha256'], hashlib.sha256(b).hexdigest())
        self.assertEqual(b.decode('utf-8'), FR.system_text_r3a())
        self.assertFalse(b.endswith(b'\n'))

    def test_only_the_listed_edits(self):
        base, s = PL.SYSTEM['code'], ok(FR.system_r3a)['text']
        rebuilt = base
        for old, new in FR.SYSTEM_EDITS:
            self.assertEqual(rebuilt.count(old), 1)
            rebuilt = rebuilt.replace(old, new)
        for a, b in FR.SYSTEM_CUTS:
            self.assertEqual((rebuilt.count(a), rebuilt.count(b)), (1, 1))
            self.assertLess(rebuilt.index(a), rebuilt.index(b))
            rebuilt = rebuilt[:rebuilt.index(a)] + rebuilt[rebuilt.index(b):]
        for anchor, text in FR.SYSTEM_INSERTS:
            self.assertEqual(rebuilt.count(anchor), 1)
            rebuilt = rebuilt[:rebuilt.index(anchor)] + text + rebuilt[rebuilt.index(anchor):]
        # every later stage is switched on in this tree: expressions, Round A, Round B, the face fit, the hair read
        self.assertTrue(FR.XS.ON and FR.ROUND_A_TEXT and FR.ROUND_B_TEXT and FR.FIT_TEXT and FR.HAIR_READ)
        for stage in (FR.SYSTEM_EXPR, FR.SYSTEM_ROUND_A, FR.SYSTEM_ROUND_B, FR.SYSTEM_FIT, FR.SYSTEM_HAIR):
            for old, new in stage:
                self.assertEqual(rebuilt.count(old), 1)
                rebuilt = rebuilt.replace(old, new)
        self.assertEqual(rebuilt, s)
        self.assertEqual(s[s.index('\n\n<tools>\n'):], base[base.index('\n\n<tools>\n'):])
        for w in ('start_from', 'fit_measured', 'fit_args', 'age and wrinkle'):
            self.assertFalse(w in s, w)
        self.assertIsNone(re.search(r'\bage=', s))
        for a in FAM.ARGS['face.fit_measured']:
            if a.startswith('iris'):
                self.assertFalse(a in s, a)
        self.assertIn('kinds: hair_style hdri skin.', s)
        self.assertNotIn(' preset ', s)
        self.assertIn('(153 indices of the 2K library)', s)
        self.assertIn('target_mm se_mm current_mm form', s)

    def test_the_text_is_what_the_r3a_server_serves(self):
        """The principle (coordinator) and review S1: every op the text advertises is one R3a serves."""
        s = ok(FR.system_r3a)['text']
        head = s[:s.index('\n\n<tools>\n')]
        # R3b serves the hair calls, the three iris rows, measure.hair and the face read-outs; expressions are on
        for w in ('cg.brows', 'cg.lashes', 'cg.beard', 'cg.makeup', 'cg.top', 'set_iris_ring', 'set_iris_texture',
                  'limbal_ring', 'mix_region', 'measure.iris_colour', 'measure.brows', 'close:',
                  'compare_edit', 'measure.expression', 'skin_detail', 'measure.segment',
                  'iris_pattern', 'makeup_colour', 'top_colour', 'iris_for', '(age thinning)', 'patchy_',
                  'ratio_dL',
                  'start_from', 'fit_measured', 'set_pupil', 'zoom'):
            self.assertNotIn(w, head, w)
        ops = re.findall(r'cg\.((?:face|eyes|skin|env|camera|measure|doc|hair|expr)\.\w+)\(', head)
        self.assertEqual(len(ops), 54)
        for op in ops:
            if op == 'face.adjust':
                continue
            if op.startswith('measure.'):
                self.assertIn(op, FR.served_measures())         # M1: registry status 'built'
                self.assertNotIn(op, FR.refused_measures())
                self.assertIn(op, FR.API_MEASURES)
            elif op.startswith('doc.'):
                self.assertIn(op, O.STATE_OPS)
            else:
                self.assertIsNone(FR.r3a_op_problem(op, {}), op)
        face = s[s.index('\nFACE ('):s.index('\nEYES (')]
        named = set(re.findall(r'\b([a-z]+(?:_[a-z]+)+) \d', face))
        self.assertEqual(named, set(FR.SERVED_FACE))
        self.assertEqual(re.findall(r'kinds: ([a-z_ ]+)\.', head), ['hair_style hdri skin'])
        for k in ('hair_style', 'hdri', 'skin'):
            self.assertIn(k, FR.FIND_KINDS_SERVED)
            self.assertIsNone(FR.read_problem('find', {'kind': k, 'query': ''}))
        self.assertIn('Shipped: studio_light, shot. Source: help(shot);', head)
        self.assertEqual(sorted({op for op in ops if op.startswith('measure.')}), list(BUILT))
        self.assertEqual(FR.served_measures(), BUILT)
        self.assertEqual(FR.refused_measures(), ('measure.brows', 'measure.compare_edit', 'measure.expression',
                                                 'measure.iris_colour', 'measure.segment', 'measure.skin_detail'))
        self.assertEqual(FR.H.offered_measures({'system text': s}, None, FR.API_MEASURES),
                         {m: ['system text'] for m in BUILT})
        self.assertIn('# Flush on one region (cheeks, nose, chin, forehead, ears)\n', head)          # N3

    def test_the_system_text_pin(self):
        """N2 of the v2 final check: the system text's sha256, the file's and the generator's, until
        runner/r3a_pins.SYSTEM_PINS_R3A is set (then that pin too)."""
        with open(FR.SYSTEM_PATH, 'rb') as f:
            self.assertEqual(hashlib.sha256(f.read()).hexdigest(), SYSTEM_SHA)
        self.assertEqual(hashlib.sha256(FR.system_text_r3a().encode('utf-8')).hexdigest(), SYSTEM_SHA)
        self.assertEqual(ok(FR.system_r3a)['sha256'], SYSTEM_SHA)
        with open(os.path.join(ROOT, 'runner', 'r3a_pins.py'), encoding='utf-8') as f:
            pins = [n.value for n in ast.parse(f.read()).body if isinstance(n, ast.Assign)
                    and [getattr(x, 'id', None) for x in n.targets] == ['SYSTEM_PINS_R3A']]
        self.assertEqual(len(pins), 1)
        pin = ast.literal_eval(pins[0])
        if pin is not None:
            self.assertEqual(pin.get(FR.SYSTEM_FILE), SYSTEM_SHA)

    def test_an_unserved_measure_refuses_the_text(self):
        """M1's guard in the build: system_r3a() refuses a text that offers a measure the registry does not mark
        'built' (by its call or its bare name)."""
        old_edits, old_cuts, old_path = FR.SYSTEM_EDITS, FR.SYSTEM_CUTS, FR.SYSTEM_PATH
        path = os.path.join(self.tmp, 'system_r3a_m1.txt')
        try:
            for edits, cuts, m in ((old_edits[:1] + old_edits[2:], old_cuts, 'measure.compare_edit'),
                                   (old_edits, old_cuts[:-2] + old_cuts[-1:], 'measure.compare_edit'),
                                   (old_edits, old_cuts[:-1], 'measure.expression')):
                FR.SYSTEM_EDITS, FR.SYSTEM_CUTS = edits, cuts
                with open(path, 'w', encoding='utf-8') as f:
                    f.write(FR.system_text_r3a())
                FR.SYSTEM_PATH = path
                with raises(self, FR.BuildError, 'does not serve: .*' + re.escape(m), msg=m):
                    FR.system_r3a()
        finally:
            FR.SYSTEM_EDITS, FR.SYSTEM_CUTS, FR.SYSTEM_PATH = old_edits, old_cuts, old_path
        ok(FR.system_r3a)

    def test_r1_tokens_refuse_the_text(self):
        """M2: system_r3a() runs the token R-1 scan over the whole text; any hit refuses the build."""
        self.assertEqual(FR.r1_hits(ok(FR.system_r3a)['text']), [])
        self.assertTrue(FR.r1_hits(PL.SYSTEM['code']))
        old_edits, old_path = FR.SYSTEM_EDITS, FR.SYSTEM_PATH
        path = os.path.join(self.tmp, 'system_r3a_r1.txt')
        try:
            for word in ('older skin', 'patchy_young', 'elderly', 'Presets'):
                FR.SYSTEM_EDITS = old_edits + (('SKIN\n', f'SKIN ({word})\n'),)
                text = FR.system_text_r3a()
                with open(path, 'w', encoding='utf-8') as f:
                    f.write(text)
                FR.SYSTEM_PATH = path
                with raises(self, FR.BuildError, 'R-1 tokens', msg=word):
                    FR.system_r3a()
        finally:
            FR.SYSTEM_EDITS, FR.SYSTEM_PATH = old_edits, old_path
        ok(FR.system_r3a)

    def test_each_edit_needs_exactly_one_match(self):
        base = PL.SYSTEM['code']
        old = FR.SYSTEM_EDITS[0][0]
        with raises(self, ValueError, 'found 0 times'):
            FR.system_text_r3a(base.replace(old, 'X'))
        with raises(self, ValueError, 'found 2 times'):
            FR.system_text_r3a(base + old)

    def test_a_stale_file_is_refused(self):
        old = FR.SYSTEM_EDITS
        try:
            FR.SYSTEM_EDITS = old[:-1]
            with raises(self, FR.BuildError, 'system_text_r3a'):
                FR.system_r3a()
        finally:
            FR.SYSTEM_EDITS = old

    def test_api_cheat_sheet_and_sim2_pin_unchanged(self):
        for rel, want in (('api.json', API_SHA), ('cheatsheet.txt', CHEAT_SHA)):
            self.assertEqual(T.sha256_file(os.path.join(T.PRIM, rel)), want, rel)
        self.assertEqual(PL.ME.SIM2_API_PIN, SIM2_API_PIN)


class TestNoZoom(T.Base):
    """session.zoom is out of R3a (coordinator 17 Nov, from P9's X1-real design: the real server's zoom returns a
    synthetic grey stand-in; P24c refuses it in library_view 'r3a'). The system text never names it (the help tree's
    test is test_help_r3a's), family_check refuses it, and nothing R3a builds calls it: the small oracle's cells of
    every train, test and dev row, the rows themselves (edit, start rows, planted cell), every full plan (one per light
    class) and every full entry of each split."""

    ZOOM = re.compile('zoom', re.I)

    def test_the_system_text_never_names_zoom(self):
        self.assertIsNone(self.ZOOM.search(ok(FR.system_r3a)['text']))
        self.assertIn('cg.zoom(image, part)', PL.SYSTEM['code'])            # the edit removes it, not the base
        self.assertEqual(FR.R3A_OUT_READS, ('zoom',))
        self.assertIn('zoom: out of R3a', FR.read_problem('zoom', {'image': 'r1', 'part': 'eyes'}) or '')
        self.assertIn('zoom', O.SESSION_OPS)           # oracle_r2's shared table still lists it; R3a's check refuses it

    @needs_full_build
    def test_nothing_r3a_builds_calls_zoom(self):
        test, train, _rep, _src = built()
        dev, dev_full, _dsrc = built_dev()
        n = 0
        for r in test + train + dev:
            cells, _info = solved(FR.oracle_task(r))
            self.assertIsNone(self.ZOOM.search(json.dumps([r, cells], default=str)), r['id'])
            n += 1
        self.assertEqual(n, len(test) + len(train) + len(dev))
        self.assertEqual(len(dev), FR.SMALL_N['dev'])
        for light in LIGHTS:
            steps = O.full_plan(light)
            self.assertEqual(len(steps), 9)
            self.assertIsNone(self.ZOOM.search(json.dumps([O.format_step(st) for st in steps])), light)
        for split in FR.FULL_SPLITS:
            eps = dev_full if split == 'dev' else built_full(split)[0]
            self.assertEqual(len(eps), FR.FULL_SPLITS[split]['n'] + FR.FULL_SPLITS[split]['spare_n'])
            self.assertIsNone(self.ZOOM.search(json.dumps(eps, default=str)), split)


class TestOracle(T.Base):
    @needs_small_build
    def test_the_oracle_solves_every_row(self):
        test, train, _rep, _src = built()
        for r in test + train:
            cells, info = solved(FR.oracle_task(r))
            edit = FR.cell_of(r['edit']['call'], r['edit']['args'])
            if r['solver'] == 'undo_replace':
                self.assertEqual(cells, ['cg.doc.undo(cells=1)\n' + edit])
                self.assertEqual(info['undo_kind'], 'instructed')
            else:
                self.assertEqual(cells, [edit])
                self.assertIsNone(info['undo_kind'])

    @needs_small_build
    def test_fix_traceback_states_its_value_only_in_the_history(self):
        test, _train, _rep, _src = built()
        r = [x for x in test if x['recovery'] == 'fix_traceback'][0]
        t = FR.oracle_task(r)
        solved(t)
        with raises(self, ValueError, 'not stated'):
            O.small_cells({k: v for k, v in t.items() if k != 'history'})
        with raises(self, ValueError, 'not stated'):
            O.small_cells(dict(t, family='undo_replace'))


class TestFamilyCheck(T.Base):
    def pairs(self, n=None):
        test, train, _rep, src = built()
        rows = test + train[:40]
        return [(r, ok(FR.episode, r, src, GB)['spec']) for r in rows[:n]]

    @needs_small_build
    def test_ideal_logs_pass(self):
        for r, spec in self.pairs():
            self.assertEqual(fcheck(r, spec, ideal_log(r, spec)), [], r['id'])

    @needs_small_build
    def test_a_wrong_value_fails(self):
        for r, spec in self.pairs():
            log = ideal_log(r, spec)
            c = model_edit(log)
            a = [a for a, v in r['edit']['args'] if isinstance(v, (int, float)) and not isinstance(v, bool)]
            if a:
                c['args'][a[-1]] = c['args'][a[-1]] + (0.3 if a[-1] != 'index' else 1)
            elif 'tone' in c['args']:
                c['args']['tone'] = [t for t in TONES if t != c['args']['tone']][0]
            else:
                c['args']['dof'] = not c['args']['dof']
            self.assertTrue(any('not the stated' in p for p in fcheck(r, spec, log)), r['id'])

    @needs_small_build
    def test_the_check_reads_the_log_not_the_row(self):
        r, spec = [p for p in self.pairs() if p[0]['family'] == 'face_delta'][0]
        log = ideal_log(r, spec)
        self.assertEqual(fcheck(r, spec, log), [])
        model_edit(log)['args']['delta_mm'] = -model_edit(log)['args']['delta_mm']
        self.assertNotEqual(fcheck(r, spec, log), [])

    @needs_small_build
    def test_an_extra_or_missing_edit_fails(self):
        for r, spec in self.pairs(30):
            log = ideal_log(r, spec)
            log.append({'turn': log[-1]['turn'] + 1, 'name': 'eyes.set_sclera_brightness', 'args': {'gain': 0.9}})
            self.assertTrue(any('edits in the model' in p for p in fcheck(r, spec, log)), r['id'])
            log = [c for c in ideal_log(r, spec) if c is not model_edit(ideal_log(r, spec))]
            log = [c for c in log if not (c['turn'] >= 0 and FR.is_edit(c['name']) and c['turn'] >= sum(
                1 for s in spec['opening'] if 'context' in s))]
            self.assertTrue(any('0 edits' in p for p in fcheck(r, spec, log)), r['id'])

    @needs_small_build
    def test_undo_rules(self):
        for r, spec in self.pairs():
            log = ideal_log(r, spec)
            n_ctx = sum(1 for s in spec['opening'] if 'context' in s)
            if r['solver'] == 'undo_replace':
                no_undo = [c for c in log if c['name'] != 'doc.undo']
                self.assertTrue(any('doc.undo calls, not 1' in p for p in fcheck(r, spec, no_undo)))
                self.assertTrue(any('still in the document' in p for p in fcheck(r, spec, no_undo)))
                two = log + [{'turn': n_ctx + 1, 'name': 'doc.undo', 'args': {}}]
                self.assertTrue(any('not 1' in p for p in fcheck(r, spec, two)))
                cells2 = copy.deepcopy(log)
                [c for c in cells2 if c['name'] == 'doc.undo'][0]['args'] = {'cells': 2}
                self.assertTrue(any('cells=1' in p or 'to undo' in p for p in fcheck(r, spec, cells2)))
                late = [c for c in log if c['name'] != 'doc.undo'] + [{'turn': n_ctx, 'name': 'doc.undo',
                                                                     'args': {'cells': 1}}]
                self.assertTrue(any('after the edit' in p for p in fcheck(r, spec, late)))
                later = [dict(c, turn=n_ctx + 1) if c['turn'] == n_ctx else c for c in log]
                self.assertTrue(any('first turn' in p for p in fcheck(r, spec, later)))
            else:
                undo = log + [{'turn': n_ctx + 1, 'name': 'doc.undo', 'args': {}}]
                self.assertTrue(any('without an instructed undo' in p for p in fcheck(r, spec, undo)))
                restore = log + [{'turn': n_ctx + 1, 'name': 'doc.restore', 'args': {'name': 'a'}}]
                self.assertIn(f'turn {n_ctx + 1}: doc.restore', fcheck(r, spec, restore))

    @needs_small_build
    def test_keep_and_planted_history(self):
        n = 0
        for r, spec in self.pairs():
            log = ideal_log(r, spec)
            if r['solver'] == 'keep':
                n += 1
                gone = [c for c in log if not (0 <= c['turn'] < 1)]
                probs = fcheck(r, spec, gone)
                self.assertTrue(any('planted history' in p for p in probs))
                self.assertTrue(any('kept edit' in p for p in probs))
            if r['recovery'] == 'fix_traceback':
                n += 1
                bad = log + [{'turn': 0, 'name': r['edit']['call'], 'args': {a: v for a, v in r['edit']['args']}}]
                self.assertTrue(any('planted failing cell' in p for p in fcheck(r, spec, bad)))
        self.assertGreater(n, 5)

    @needs_small_build
    def test_partial_update_merges_the_slot(self):
        for r, spec in self.pairs():
            if r['family'] != 'partial_update':
                continue
            log = ideal_log(r, spec)
            c = model_edit(log)
            row = dict(r['start_rows'][0]['args'])
            full = dict(row, **c['args'])
            restated = copy.deepcopy(log)
            model_edit(restated)['args'] = full
            self.assertEqual(fcheck(r, spec, restated), [], r['id'])
            other = [a for a in row if a not in c['args']][0]
            changed = copy.deepcopy(log)
            v = full[other]
            model_edit(changed)['args'] = dict(full, **{other: (not v) if isinstance(v, bool) else
                                                        v + 0.5 * (1 if v < 0 else -1)})
            self.assertTrue(any('not the stated' in p for p in fcheck(r, spec, changed)), r['id'])

    @needs_small_build
    def test_clamps_are_caught(self):
        test, _train, _rep, src = built()
        r = [x for x in test if x['variant'] == 'clamp'][0]
        spec = ok(FR.episode, r, src, GB)['spec']
        log = [c for c in ideal_log(r, spec) if c['name'] != 'doc.undo']
        self.assertTrue(any('clamped' in p for p in fcheck(r, spec, log)))
        r2 = [x for x in test if x['family'] == 'camera_edit' and x['edit']['call'] == 'camera.set_ev_offset']
        r2 = r2[0] if r2 else [x for x in test if x['family'] == 'eyes_edit'][0]
        spec2 = ok(FR.episode, r2, src, GB)['spec']
        log2 = ideal_log(r2, spec2)
        a = [k for k in model_edit(log2)['args']][0]
        model_edit(log2)['args'][a] = 99.0
        self.assertTrue(any('clamped to its range' in p for p in fcheck(r2, spec2, log2)))

    @needs_small_build
    def test_turn_minus_one_is_the_start_then_the_setup(self):
        """Ruled 17 Nov: the trusted start op's rows are logged at turn -1 (records only): the start-face row, the
        person's start rows, then exactly spec['setup']; the start is the one the row was drawn on."""
        r, spec = [p for p in self.pairs() if p[1]['setup']][0]            # partial_update: one family row
        log, start = ideal_log(r, spec), start_of(r)
        n = 1 + len(start['setup'])
        self.assertEqual((log[0]['name'], log[n]['name']), (FR.START_FACE_OP, spec['setup'][0]['name']))
        self.assertEqual(fcheck(r, spec, log), [])
        face = log[0]
        changed = copy.deepcopy(log)
        changed[1]['args'] = {'index': (changed[1]['args']['index'] + 1) % 153}
        extra = dict(log[n], args=dict(log[n]['args'], extra=1))
        for bad, why in ((log[1:], f'turn -1 does not open with the {FR.START_FACE_OP} row'),
                         (log[1:n] + [face] + log[n:], 'does not open with'),
                         ([face] + log, 'start rows the server ran'),
                         (log[:1] + log[2:], 'start rows the server ran'),
                         (changed, 'start rows the server ran'),
                         (log[:n] + log[n + 1:], "the setup the server ran is not the spec's"),
                         (log[:n] + [extra] + log[n + 1:], "the setup the server ran is not the spec's")):
            self.assertTrue(any(why in p for p in fcheck(r, spec, bad)), why)
        other = copy.deepcopy(start)
        other['setup'][0]['args']['index'] = (other['setup'][0]['args']['index'] + 1) % 153
        self.assertEqual(fcheck(r, spec, log, other), ['the start is not the one the row was drawn on'])
        self.assertEqual(fcheck(r, spec, log, 'x'), ['the start is not the one the row was drawn on'])

    def test_replay_undoes_only_cells_that_changed_the_character(self):
        a = {'turn': 0, 'name': 'face.adjust_nose_length', 'args': {'delta_mm': 1.0}}
        b = {'turn': 2, 'name': 'face.adjust_jaw_width', 'args': {'delta_mm': 1.0}}
        log = [{'turn': -1, 'name': 'skin.set_tone', 'args': {'tone': 'T1_light'}}, a,
               {'turn': 1, 'name': 'render', 'args': {}}, {'turn': 1, 'name': 'measure.camera_pose', 'args': {}}, b,
               {'turn': 3, 'name': 'doc.undo', 'args': {'cells': 2}}]
        live, probs = FR.replay(log)
        self.assertEqual((live, probs), ([], []))
        live, probs = FR.replay(log[:-1] + [{'turn': 3, 'name': 'doc.undo', 'args': {}}])
        self.assertEqual(live, [(0, [a])])
        live, probs = FR.replay(log[:-1] + [{'turn': 3, 'name': 'doc.undo', 'args': {'cells': 3}}])
        self.assertTrue(probs)

    @needs_small_build
    def test_setup_scope_and_shape(self):
        r, spec = self.pairs(1)[0]
        log = ideal_log(r, spec)
        bad = copy.deepcopy(log)
        bad[1]['args'] = {'index': (bad[1]['args'].get('index', 0) + 1) % 153}
        self.assertTrue(any('start rows' in p for p in fcheck(r, spec, bad)))
        fine = log + [{'turn': log[-1]['turn'], 'name': 'measure.camera_pose', 'args': {}},
                      {'turn': log[-1]['turn'], 'name': 'find', 'args': {'kind': 'hdri', 'query': 'park'}}]
        self.assertEqual(fcheck(r, spec, fine), [])
        t = log[-1]['turn']
        for extra, why in (({'name': 'find', 'args': {'kind': 'preset', 'query': 'x'}}, 'R-1'),
                           ({'name': 'measure.hair', 'args': {}}, "registry status 'refused_r3a', not built"),
                           ({'name': 'measure.compare_edit', 'args': {}}, "registry status 'pending', not built"),
                           ({'name': 'measure.expression', 'args': {}}, "registry status 'pending', not built"),
                           ({'name': 'face.adjust_ear_length', 'args': {'delta_mm': 1.0}}, 'S11-refused'),
                           ({'name': 'face.adjust_eye_depth', 'args': {'delta_mm': 1.0}}, 'not served'),
                           ({'name': 'eyes.set_iris_melanin', 'args': {'od550': 1.0}}, 'no iris row'),
                           ({'name': 'zap', 'args': {}}, 'not an R3a call'),
                           ({'name': 'find', 'args': {'kind': 'nothing'}}, 'not a find kind')):
            probs = fcheck(r, spec, log + [dict(extra, turn=t)])
            self.assertTrue(any(why in p for p in probs), (extra, probs))
            if FR.changes_state(extra['name']):     # (ii): a state change outside the row's scope is a second edit
                self.assertIn('2 edits in the model\'s turns, not 1', probs)
        self.assertEqual(fcheck(r, spec, [{'turn': '0', 'name': 'x', 'args': {}}]),
                         ['the S73 log is not a list of {turn, name, args}'])
        self.assertEqual(fcheck(r, dict(spec, task_id='other'), log), ['not this row\'s small spec'])

    @needs_small_build
    def test_served_reads_are_never_problems(self):
        """S1: find on a served kind, a built measure (M1), doc reads: never problems (help() is local)."""
        r, spec = self.pairs(1)[0]
        log = ideal_log(r, spec)
        t = log[-1]['turn']
        reads = [{'name': 'find', 'args': {'kind': 'skin', 'query': 'low wrinkles'}},
                 {'name': 'find', 'args': {'kind': 'hdri', 'query': 'park'}},
                 {'name': 'find', 'args': {'kind': 'iris_pattern', 'query': ''}},
                 {'name': 'measure.skin_colour', 'args': {'image': 'r1', 'region': 'cheeks'}},
                 {'name': 'measure.compare_colour', 'args': {'ref': 'ref1', 'render': 'r1', 'region': 'cheeks'}},
                 {'name': 'measure.compare_shape', 'args': {'refs': ['ref1'], 'renders': ['r1']}},
                 {'name': 'measure.light', 'args': {'image': 'r1'}},
                 {'name': 'doc.get', 'args': {'call': 'skin.set_tone'}},
                 {'name': 'doc.show', 'args': {'domain': 'all'}},
                 {'name': 'doc.checkpoint', 'args': {'name': 'a'}}, {'name': 'budget', 'args': {}}]
        for c in reads:
            self.assertEqual(fcheck(r, spec, log + [dict(c, turn=t)]), [], c)
            self.assertEqual(fcheck(r, spec, log[:-1] + [dict(c, turn=t)] + log[-1:]), [], c)
            self.assertFalse(FR.changes_state(c['name']), c)
        zoom = {'name': 'zoom', 'args': {'image': 'r1', 'part': 'eyes'}, 'turn': t}   # out of R3a
        self.assertTrue(any('zoom: out of R3a' in p for p in fcheck(r, spec, log + [zoom])))
        self.assertFalse(FR.changes_state('zoom'))
        for m in FR.API_MEASURES:
            self.assertEqual(FR.read_problem(m, {}) is not None, m not in BUILT, m)

    @needs_small_build
    def test_multi_feature_adjust_counts_one_edit_per_feature(self):
        """Gap 1: cg.face.adjust(**d) is client sugar (proto/chargen/face.py): one face.adjust_<f> call per item, so
        the log, the server's clamps and MAX_FACE_OPS see each as that primitive."""
        with open(os.path.join(FR.ROOT, 'design', 'primitives', 'proto', 'chargen', 'face.py'), encoding='utf-8') as f:
            tree = ast.parse(f.read())
        fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'adjust'][0]
        self.assertEqual(fn.args.kwarg.arg, 'deltas_mm')
        loop = [n for n in fn.body if isinstance(n, ast.For)][0]
        self.assertEqual(ast.unparse(loop.body[0]), "_call('face.adjust_' + feature, delta_mm=d)")
        r, spec = [p for p in self.pairs() if p[0]['family'] == 'face_delta'][0]
        log = ideal_log(r, spec)
        other = [f for f in FR.FEATURES if f'face.adjust_{f}' != r['edit']['call']][0]
        two = log + [{'turn': log[-1]['turn'], 'name': f'face.adjust_{other}', 'args': {'delta_mm': 1.0}}]
        self.assertIn('2 edits in the model\'s turns, not 1', fcheck(r, spec, two))

    def test_effective_call_matches(self):
        """N4: the effective call (served defaults filled in; a light's name not compared) is what matches."""
        edit = {'call': 'env.add_light', 'args': [['kind', 'softbox'], ['power_w', 120.0], ['azimuth_deg', 30.0],
                                                    ['elevation_deg', 20.0]]}
        base = {a: v for a, v in edit['args']}
        for got in (base, dict(base, name='key'), dict(base, distance_m=1.5), dict(base, colour_k='white'),
                    dict(base, size_m=0.5, reference_k='scene')):
            self.assertTrue(FR.call_matches({'name': 'env.add_light', 'args': got}, edit, {}), got)
        for got in (dict(base, distance_m=2.0), dict(base, power_w=121.0), {k: v for k, v in base.items()
                                                                             if k != 'power_w'}):
            self.assertFalse(FR.call_matches({'name': 'env.add_light', 'args': got}, edit, {}), got)
        wb = {'call': 'camera.set_white_balance', 'args': [['kelvin', 5600.0]]}
        self.assertTrue(FR.call_matches({'name': 'camera.set_white_balance', 'args': {'kelvin': 5600.0,
                                                                                      'tint_offset': 0.0}}, wb, {}))
        self.assertFalse(FR.call_matches({'name': 'camera.set_white_balance', 'args': {'kelvin': 5600.0,
                                                                                       'tint_offset': 2.0}}, wb, {}))
        before = {'camera.set_white_balance': {'tint_offset': 2.0}}
        self.assertTrue(FR.call_matches({'name': 'camera.set_white_balance', 'args': {'kelvin': 5600.0}}, wb,
                                        before))
        face = {'call': 'face.adjust_nose_width', 'args': [['delta_mm', 1.5]]}
        self.assertTrue(FR.call_matches({'name': 'face.adjust_nose_width', 'args': {'delta_mm': 1.5}}, face, {}))
        self.assertFalse(FR.call_matches({'name': 'face.adjust_nose_width', 'args': {'delta_mm': 1.5, 'x': 1}},
                                         face, {}))

    def test_replay_counts_cells(self):
        """N5: doc.undo(cells=n) counts cells as the server does: two cells in one turn are two entries; an undo
        inside a cell also drops that cell's earlier edits."""
        a = {'turn': 0, 'cell': 'c0', 'name': 'face.adjust_nose_length', 'args': {'delta_mm': 1.0}}
        b = {'turn': 1, 'cell': 'c1', 'name': 'face.adjust_jaw_width', 'args': {'delta_mm': 1.0}}
        c = {'turn': 1, 'cell': 'c2', 'name': 'skin.set_tone', 'args': {'tone': 'T2_medium'}}
        undo = {'turn': 1, 'cell': 'c3', 'name': 'doc.undo', 'args': {'cells': 1}}
        self.assertEqual(FR.replay([a, b, c, undo]), ([(0, [a]), (1, [b])], []))
        self.assertEqual(FR.replay([a, b, c, dict(undo, args={'cells': 2})]), ([(0, [a])], []))
        same_cell = [a, b, dict(c, cell='c1'), dict(undo, cell='c1')]        # undo inside c1, after its edits
        self.assertEqual(FR.replay(same_cell), ([], []))
        after = [a, dict(undo, turn=1, cell='c1'), dict(b, cell='c1')]        # undo, then an edit in the same cell
        self.assertEqual(FR.replay(after), ([(1, [dict(b, cell='c1')])], []))
        no_cells = [{k: v for k, v in x.items() if k != 'cell'} for x in (a, b, c, undo)]
        self.assertEqual(FR.replay(no_cells), ([], []))                       # one cell per turn without labels


class TestStartLayout(T.Base):
    """Review M1: the small start's skin rows are r3a_target's, pinned against its own skin_spec and eyes_spec."""

    def stub_deps(self):
        TG = FR.target_module()
        ranges = {'oiliness': FAM.ARGS['skin.set_oiliness']['share']['range'],
                  'detail': FAM.ARGS['skin.set_detail']['strength']['range'],
                  'redness': FAM.ARGS['skin.set_redness']['share']['range'],
                  'sclera_gain': FAM.ARGS['eyes.set_sclera_brightness']['gain']['range']}
        SK = type('SK', (), {'tones_active': staticmethod(lambda: TG.TONES),
                             'skin_draw': staticmethod(lambda seed, key: (7, 'T2_medium')),
                             'RANGES': ranges, 'start_record': staticmethod(lambda seed, key: {}),
                             'ARGS': {n: tuple(FAM.ARGS[n]) for n in FAM.ARGS if n.startswith('skin.')}})
        EY = type('EY', (), {'RANGES': ranges})
        return {'skin': SK, 'eyes': EY}

    def test_rows_are_r3a_targets(self):
        TG = FR.target_module()
        deps = self.stub_deps()
        old = TG.dep
        TG.dep = lambda name: deps[name]
        try:
            skin = TG.skin_spec(12345, 'dev30400')
            eyes = TG.eyes_spec(12345, 'dev30400')
        finally:
            TG.dep = old
        calls = [n for n, _kw in skin['calls']] + [n for n, _kw in eyes['calls']]
        self.assertEqual(tuple(calls), FR.skin_rows() + FR.SCLERA_ROWS)
        self.assertEqual(tuple(kw['region'] for n, kw in skin['calls'] if n == 'skin.set_redness'),
                         tuple(TG.REDNESS_REGIONS))
        self.assertEqual(FR.redness_regions(), ('cheeks', 'nose', 'chin', 'forehead', 'ears'))
        self.assertEqual(REGIONS, tuple(TG.REDNESS_REGIONS))
        fake = FakeSource().character('dev50400')
        names, head = tuple(c['name'] for c in fake), FR.skin_rows() + FR.SCLERA_ROWS
        self.assertEqual(names[:len(head)], head)                  # then R3b's hair and iris rows
        self.assertEqual(len(names), len(head) + len(FR.LOOKS_ROWS))
        self.assertTrue(all(n in alts for n, alts in zip(names[len(head):], FR.LOOKS_ROWS)), names[len(head):])
        self.assertEqual(tuple(c['args']['region'] for c in fake if c['name'] == 'skin.set_redness'),
                         tuple(TG.REDNESS_REGIONS))
        self.assertEqual(FR.start_layout_problems(fake_start(FakeSource(), 'dev50400')['setup']), [])

    def test_the_target_import_leaves_the_environment(self):
        code = ('import os, sys; sys.path.insert(0, %r); from r2 import families_r3a as FR; FR.target_module(); '
                'print(sorted(k for k in FR.BLAS_VARS if k in os.environ))') % os.path.dirname(T.R2)
        import subprocess
        env = {k: v for k, v in os.environ.items() if k not in FR.BLAS_VARS}
        out = subprocess.run([sys.executable, '-I', '-B', '-c', code], capture_output=True, text=True, env=env,
                             timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr[-400:])
        self.assertEqual(out.stdout.strip().splitlines()[-1], '[]')


class TestSelectKept(T.Base):
    """S4's spare rule in code, the single owner of the keep rules: select_kept(items, outcomes) on the
    small rows and the full entries of one split."""

    @needs_small_build
    def test_spares_in_order_and_a_family_stops_alone(self):
        _test, train, _rep, _src = built()
        rows, rep = ok(FR.select_kept, train, outs(train))
        for fam, rec, variant, n, sp, _nt in FR.R3A_MIX:
            k = FR.fam_key(fam, rec, variant)
            self.assertEqual((rep['small'][k]['kept'], rep['small'][k]['spares_used'], rep['small'][k]['stopped']),
                             (n, 0, False), k)
        self.assertIsNone(rep['full'])
        self.assertFalse(any(r['spare'] for r in rows))
        fd = [r for r in train if r['family'] == 'face_delta']
        rows, rep = ok(FR.select_kept, train, outs(train, {fd[2]['id'], fd[5]['id']}))
        got = [r['index'] for r in rows if r['family'] == 'face_delta']
        self.assertEqual(got, [i for i in range(32) if i not in (2, 5)])       # spares 30, 31: in order
        self.assertEqual((rep['small']['face_delta']['kept'], rep['small']['face_delta']['spares_used'],
                          rep['small']['face_delta']['not_kept']), (30, 2, 2))
        rows, rep = ok(FR.select_kept, train, outs(train, {r['id'] for r in fd[:7]}))   # 7 lost, 6 spares: it stops
        self.assertEqual((rep['small']['face_delta']['kept'], rep['small']['face_delta']['stopped']), (29, True))
        for k, v in rep['small'].items():
            if k != 'face_delta':
                self.assertFalse(v['stopped'], k)
        self.assertEqual(sum(1 for r in rows if r['family'] != 'face_delta'), 150 - 30)
        rows, rep = ok(FR.select_kept, _test, outs(_test))
        self.assertEqual((len(rows), rep['kept']), (80, {'small': 80, 'full': 0}))
        with raises(self, FR.BuildError, 'one split'):
            FR.select_kept(train + _test, outs(train + _test))

    @needs_small_build
    def test_the_outcome_values(self):
        """kept counts; not_run, stopped, void, refused:<reason> and pre_run:<reason> are accepted and never kept;
        anything else, or outcomes that are not exactly the items', is refused."""
        _test, train, _rep, _src = built()
        fd = [r for r in train if r['family'] == 'face_delta']
        values = ('not_run', 'stopped', 'void', 'refused:guard', 'pre_run:box lost')
        out = outs(train)
        for r, v in zip(fd, values):
            out[r['id']] = v
        rows, rep = ok(FR.select_kept, train, out)
        self.assertEqual(rep['small']['face_delta']['outcomes'],
                         {'kept': 31, 'not_run': 1, 'pre_run': 1, 'refused': 1, 'stopped': 1, 'void': 1})
        self.assertEqual((rep['small']['face_delta']['kept'], rep['small']['face_delta']['stopped']), (30, False))
        self.assertEqual(rep['small']['skin_edit']['outcomes'], {'kept': 24})
        for v in ('Kept', 'kept ', 'ok', 'refused:', 'refused: ', 'pre_run', None, 1, True):
            with raises(self, FR.BuildError, 'not an outcome', msg=repr(v)):
                FR.select_kept(train, dict(outs(train), **{fd[0]['id']: v}))
        with raises(self, FR.BuildError, 'exactly the items'):
            FR.select_kept(train, {k: v for k, v in outs(train).items() if k != fd[0]['id']})
        with raises(self, FR.BuildError, 'exactly the items'):
            FR.select_kept(train, dict(outs(train), extra='kept'))
        with raises(self, FR.BuildError, 'exactly the items'):
            FR.select_kept(train, sorted(outs(train)))
        self.assertEqual([FR.outcome_kind(v) for v in values + ('kept',)],
                         ['not_run', 'stopped', 'void', 'refused', 'pre_run', 'kept'])

    @needs_full_build
    def test_the_full_rule(self):
        """The first FULL_SPLITS n kept full entries in index order: the primaries, then the spares in order."""
        eps, _rep, _src = built_full('train')
        ids = [e['spec']['task_id'] for e in eps]
        kept, rep = ok(FR.select_kept, eps, dict(outs(eps), **{i: 'not_run' for i in ids[100:]}))
        self.assertEqual([e['index'] for e in kept], list(range(100)))
        self.assertEqual((rep['full']['want'], rep['full']['kept'], rep['full']['spares_used'],
                          rep['full']['stopped']), (100, 100, 0, False))
        self.assertEqual((rep['small'], rep['kept']), ({}, {'small': 0, 'full': 100}))
        kept, rep = ok(FR.select_kept, eps, outs(eps, {ids[3], ids[50]}, 'void'))
        self.assertEqual([e['index'] for e in kept], [k for k in range(102) if k not in (3, 50)])
        self.assertEqual((rep['full']['kept'], rep['full']['spares_used'], rep['full']['not_kept']), (100, 2, 2))
        kept, rep = ok(FR.select_kept, list(reversed(eps)), outs(eps, {ids[3], ids[50]}, 'void'))   # index order, not
        self.assertEqual(sorted(e['index'] for e in kept), [k for k in range(102) if k not in (3, 50)])   # the list's
        kept, rep = ok(FR.select_kept, list(reversed(eps)), outs(eps, ids[5:26]))       # 21 lost, 20 spares: short
        self.assertEqual((len(kept), rep['full']['kept'], rep['full']['stopped']), (99, 99, True))
        self.assertEqual([e['index'] for e in kept], list(reversed([k for k in range(120) if not 5 <= k < 26])))
        bad = copy.deepcopy(eps)
        bad[100]['spare'] = False
        with raises(self, FR.BuildError, 'spare mark'):
            FR.select_kept(bad, outs(bad))
        bad = copy.deepcopy(eps)
        bad[7]['spec']['meta']['person_id'] = bad[8]['spec']['meta']['person_id']
        with raises(self, FR.BuildError, 'a person in two full items'):
            FR.select_kept(bad, outs(bad))
        bad = copy.deepcopy(eps)
        bad[9]['index'] = 8
        with raises(self, FR.BuildError, 'repeated indexes'):
            FR.select_kept(bad, outs(bad))
        with raises(self, FR.BuildError, 'small row .generate. or a full entry'):
            FR.select_kept(eps[:3] + [{k: v for k, v in eps[3].items() if k != 'spare'}], outs(eps[:3]))
        ev, _r, _s = built_full('test')
        kept, rep = ok(FR.select_kept, ev, outs(ev))
        self.assertEqual((len(kept), rep['full']['want']), (25, 25))

    @needs_full_build
    def test_the_250(self):
        """The train list: 150 small (by the mix) + 100 full re-derived in one call, counted apart; a person is in at
        most one small and one full item."""
        _test, train, _rep, _src = built()
        eps, _r, _s = built_full('train')
        items = train + eps
        kept, rep = ok(FR.select_kept, items, outs(items))
        self.assertEqual((len(kept), rep['kept']), (250, {'small': 150, 'full': 100}))
        self.assertEqual(kept, [x for x in items if x in kept])                      # items' order
        small = {r['person_id'] for r in train}
        full = {e['spec']['meta']['person_id'] for e in eps}
        self.assertEqual((len(small), len(full)), (180, 120))
        self.assertTrue(small & full)                         # 200 people for 300 slots: the kinds share people
        bad = copy.deepcopy(train)
        bad[1]['person_id'] = bad[0]['person_id']
        with raises(self, FR.BuildError, 'a person in two small items'):
            FR.select_kept(bad + eps, outs(bad + eps))


class TestDevSplit(T.Base):
    """Split 'dev' on r3a_dev (dev50100-dev50159, use_n 60): one small row per mix key (23) and 4 full episodes;
    its people fit the block, and the draw fails closed when short."""

    @needs_full_build
    def test_the_dev_list(self):
        rows, eps, src = built_dev()
        self.assertEqual(FR.static_problems(rows, 'dev'), [])
        self.assertEqual(sorted(FR.fam_key(r['family'], r['recovery'], r['variant']) for r in rows),
                         sorted(FR.fam_key(f, r, v) for f, r, v, _n, _s, _t in FR.R3A_MIX))
        self.assertFalse(any(r['spare'] for r in rows))
        self.assertTrue(all(r['id'].startswith('r3a_dev_') and r['split'] == 'dev' for r in rows))
        self.assertEqual([(e['split'], e['index'], e['spare'], e['spec']['task_id']) for e in eps],
                         [('dev', k, False, f'r3a_dev_full_{k:03d}') for k in range(4)])
        pids = [r['person_id'] for r in rows] + [e['spec']['meta']['person_id'] for e in eps]
        self.assertTrue(all(30625 <= FR.dev_number(p) <= 30649 for p in pids))
        self.assertEqual([c[:3] for c in src.people_calls],
                         [('small', 'dev30625-dev30649', 10), ('full', 'dev30625-dev30649', 4)])
        kept, rep = ok(FR.select_kept, rows + eps, outs(rows + eps))
        self.assertEqual((len(kept), rep['kept']), (14, {'small': 10, 'full': 4}))
        lost = [rows[0]['id'], rows[1]['id'], eps[0]['spec']['task_id']]
        kept, rep = ok(FR.select_kept, rows + eps, outs(rows + eps, lost))
        self.assertEqual(rep['kept'], {'small': 8, 'full': 3})                # the dry run needs at least 10 kept
        for r in rows[:3]:
            ep = ok(FR.episode, r, src, GB)
            self.assertEqual(ep['spec']['task_id'], r['id'])

    @needs_full_build
    def test_a_refused_dev_person_is_replaced_by_a_spare(self):
        rows, _eps, _src = built_dev()
        victim = rows[0]['person_id']
        got, rep = ok(FR.generate, 'dev', FakeSource(refuse_people={victim}), GB)
        self.assertEqual((len(got), rep['people_refused']), (10, 1))
        self.assertNotIn(victim, [r['person_id'] for r in got])
        self.assertEqual(FR.static_problems(got, 'dev'), [])

    def test_the_people_fit_the_block(self):
        """use_n 60 covers 23 small + 4 full + their spares (33); a list that does not fit (each value below is
        one over) stops both builds before any people() call."""
        self.assertEqual(FR.people_cover_problems(), [])
        cap = TG.n_spares
        self.assertEqual(FR.SMALL_N['dev'], len(FR.R3A_MIX))
        self.assertEqual(FR.SMALL_N['dev'] + cap(FR.SMALL_N['dev']) + 4 + cap(4), 33)
        for table, split, key, value in ((FR.FULL_SPLITS, 'dev', 'n', 27), (FR.FULL_SPLITS, 'train', 'spare_n', 601),
                                         (FR.SPLITS, 'dev', 'use_n', 32), (FR.FULL_SPLITS, 'eval', 'n', 101),
                                         (FR.SPLITS, 'train', 'use_n', 265)):
            old = table[split][key]
            try:
                table[split][key] = value
                self.assertTrue(FR.people_cover_problems(), (split, key))
                src = FakeSource()
                with raises(self, FR.BuildError, 'use_n', msg=str((split, key))):
                    FR.generate('dev', src, GB)
                with raises(self, FR.BuildError, 'use_n', msg=str((split, key))):
                    FR.generate_full('dev', src, GB)
                self.assertEqual(src.people_calls, [])
            finally:
                table[split][key] = old
        self.assertEqual(FR.people_cover_problems(), [])

    def test_short_people_stop_the_dev_draw(self):
        with raises(self, FR.SourceStop, 'fewer than n 23'):              # 60 people, 38 skipped: 22 left
            FR.generate('dev', FakeSource(skip_people={f'dev{50100 + k}' for k in range(38)}), GB)
        with raises(self, FR.SourceStop, 'fewer than n 4'):
            FR.generate_full('dev', FakeSource(skip_people={f'dev{50100 + k}' for k in range(57)}), GB)

    @needs_full_build
    def test_refused_people_use_up_the_dev_spares(self):
        with raises(self, FR.BuildError, 'out of spare people'):         # 6 refused listed people, 5 spares
            FR.generate('dev', FakeSource(refuse_people={f'dev{50100 + k}' for k in range(6)}), GB)
        with raises(self, FR.BuildError, 'out of spare people'):         # 2 refused, 1 spare
            FR.generate_full('dev', FakeSource(refuse_people={f'dev{50100 + k}' for k in range(2)}), GB)


class TestFullLight(T.Base):
    """Item 5: the full task names the target's light class as "(<light> light)" from release_bundle's
    'light' (find_norm's form); oracle_r2's frozen OraclePolicy builds its plan from it, and no full task text names
    an HDRI id. (A small env_edit text names its start's HDRI id by design: the edit keeps it.)"""

    def setUp(self):
        super().setUp()
        TB = O.TB
        self.saved = (copy.deepcopy(TB.SOURCES), dict(TB.CONSTANTS), dict(TB.PROVENANCE), dict(TB.LOADED),
                      TB.STANDIN, dict(TB.CHOICES), dict(TB.CHOICE_SOURCE))

    def tearDown(self):
        TB = O.TB
        src, const, prov, loaded, standin, choices, choice_src = self.saved
        for d, v in ((TB.SOURCES, src), (TB.CONSTANTS, const), (TB.PROVENANCE, prov), (TB.LOADED, loaded),
                     (TB.CHOICES, choices), (TB.CHOICE_SOURCE, choice_src)):
            d.clear()
            d.update(v)
        TB.STANDIN = standin
        super().tearDown()

    def frozen_tables(self):
        """Pinned K, noise and conventions results (test_oracle_tools.TestPinnedTables' pattern): frozen mode serves."""
        TB = O.TB

        def pin(key, constants=None, payload=None):
            run = {'provenance_changes': []} if key in TB.RUN_KEYS else {}
            body = payload if payload is not None else dict({'constants': constants}, **run)
            path, sha = CB.write_result(self.tmp, f'{key}.json', body)
            TB.SOURCES[key] = {'path': path, 'sha256': sha}
        for key in ('k', 'noise'):
            pin(key, {n: TB.CONSTANTS[n] * 1.5 for n in TB.PROVIDES[key]})
        pin('conventions', payload={'passed': True, 'provenance_changes': [], 'choices': {'sclera_step': 'linear'},
                                    'constants': {n: TB.CONSTANTS[n] * 1.5 for n in TB.PROVIDES['conventions']}})
        TB.STANDIN = False
        self.assertEqual(TB.problems(frozen=True), [])

    @needs_full_build
    def test_every_full_task_in_the_train_and_dev_lists(self):
        eps, _r, src = built_full('train')
        _rows, dev, dsrc = built_dev()
        O.TB.STANDIN = True
        with self.assertRaisesRegex(RuntimeError, 'STANDIN'):                  # the stand-in tables never serve
            O.OraclePolicy(eps[0]['spec']['opening'][0]['user'], frozen=True)
        self.frozen_tables()
        checked = {}                 # a task's content is its text and images only: equal contents, one construction
        for e, sr in [(e, src) for e in eps] + [(e, dsrc) for e in dev]:
            content = e['spec']['opening'][0]['user']
            light = sr.light(e['spec']['meta']['person_id'])
            self.assertEqual(O.light_query(content), light)
            self.assertIn(f'({light} light)', content[0]['text'])
            key = json.dumps(content, sort_keys=True)
            if key not in checked:
                pol = O.OraclePolicy(copy.deepcopy(content), frozen=True)
                self.assertEqual((pol.query, pol.frozen), (light, True))
                checked[key] = light
            self.assertEqual(checked[key], light)
        self.assertEqual((len(eps), len(dev), set(checked.values())), (120, 4, set(LIGHTS)))

    @needs_full_build
    def test_no_hdri_id_in_any_full_task_text(self):
        eps, _r, src = built_full('train')
        _rows, dev, _dsrc = built_dev()
        ids = {'fake_old_hdri'}
        for lo, n in ((30000, 200), (30625, 25)):
            for k in range(n):
                ids |= {c['args']['hdri_id'] for c in src.env(f'dev{lo + k}') if c['name'] == 'env.set_hdri'}
        self.assertGreater(len(ids), 5)
        for e in eps + dev:
            text = e['spec']['opening'][0]['user'][0]['text']
            for h in ids:
                self.assertNotIn(O.norm(h), O.norm(text))
                self.assertNotIn(h, text)

    @needs_full_build
    def test_the_light_is_checked(self):
        """release_bundle's light: find_norm's form (lower-case words, one space between, at most 6), no R-1 word,
        never the target's own HDRI id; missing, it stops the person (fail closed)."""
        src = FakeSource()
        rel, start, table = full_args(src, 'dev30301')
        ok(FR.full_episode, rel, start, table, 't', GB, ref_shots=SHOTS)
        hid = next(c['args']['hdri_id'] for c in src.env('dev30301') if c['name'] == 'env.set_hdri')
        for light in ('park_nature', 'Park nature', 'park  nature', ' park nature', 'park nature ', '', None, 3,
                      'park nature!', 'old town', 'a b c d e f g', ['park nature']):
            with raises(self, FR.BuildError, 'light', msg=repr(light)):
                FR.full_episode(dict(copy.deepcopy(rel), light=light), start, table, 't', GB, ref_shots=SHOTS)
        with raises(self, FR.BuildError, 'HDRI id'):
            FR.full_episode(dict(copy.deepcopy(rel), light=O.norm(hid)), start, table, 't', GB, ref_shots=SHOTS)
        with raises(self, FR.BuildError, 'exactly'):
            FR.full_episode({k: v for k, v in copy.deepcopy(rel).items() if k != 'light'}, start, table, 't', GB,
                            ref_shots=SHOTS)
        for light in LIGHTS + ('a b c d e f',):
            ep = ok(FR.full_episode, dict(copy.deepcopy(rel), light=light), start, table, 't', GB, ref_shots=SHOTS)
            self.assertEqual(O.light_query(ep['spec']['opening'][0]['user']), light)


class TestKelvin(T.Base):
    @needs_small_build
    def test_kelvin_draws_are_served_stated_and_solved(self):
        test, train, _rep, _src = built()
        k = [r for r in test + train if r['template'].split('/')[1] in ('env.add_light.colour_k',
                                                                        'camera.set_white_balance.kelvin')]
        self.assertEqual({r['template'].split('/')[1] for r in k},
                         {'env.add_light.colour_k', 'camera.set_white_balance.kelvin'})
        for r in k:
            v = dict(r['edit']['args'])['colour_k' if r['edit']['call'] == 'env.add_light' else 'kelvin']
            self.assertTrue(O.stated(v, r['instruction']), r['id'])
            self.assertIn(' K', r['instruction'])
            self.assertIsNone(FR.r3a_op_problem(r['edit']['call'], dict(r['edit']['args'])))
            solved(FR.oracle_task(r))
            lo, hi = FR.NUM[(r['edit']['call'], 'colour_k' if r['edit']['call'] == 'env.add_light' else 'kelvin')][:2]
            self.assertTrue(lo <= v <= hi)


class TestDocstring(T.Base):
    def test_setup_argument_keys_belong_to_p24c(self):
        doc = FR.__doc__
        self.assertIn('trusted runner rows', doc)
        self.assertIn("checked by P24c's setup schema, not here", doc)


class TestRealApis(T.Base):
    """main d84df20 (P26a part 3): the setup hash, the start's keys and the target table are P26a's own."""

    def test_setup_sha_is_r3a_targets(self):
        setup = [{'name': 'env.set_hdri', 'args': {'hdri_id': 'caf\u00e9_x', 'rotation_deg': 10.5, 'strength': 1.0}},
                 {'name': 'skin.set_tone', 'args': {'tone': 'T2_medium'}}]
        self.assertEqual(TG.setup_sha256(setup), setup_sha(setup))
        self.assertEqual(FR.setup_sha(setup), setup_sha(setup))
        for bad in (float('nan'), float('inf')):
            with raises(self, FR.BuildError, 'canonical JSON'):
                FR.setup_sha([{'name': 'skin.set_detail', 'args': {'strength': bad}}])
        src = FakeSource()
        st = fake_start(src, 'dev50400')
        st['setup'][3]['args']['share'] = float('nan')
        with raises(self, FR.BuildError):
            FR.check_start(st, 'dev50400', block_of('dev50400'))

    def test_start_keys_are_small_starts(self):
        tree = ast.parse(open(TG.__file__, encoding='utf-8').read())
        fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'small_start'][0]
        out = [n.value for n in ast.walk(fn) if isinstance(n, ast.Assign) and
               [getattr(t, 'id', None) for t in n.targets] == ['out']][0]
        self.assertEqual(sorted(k.value for k in out.keys), sorted(FR.START_KEYS))
        self.assertEqual(TG.SMALL_START_VERSION, FR.START_VERSION)
        self.assertEqual(sorted(fake_start(FakeSource(), 'dev50400')), sorted(FR.START_KEYS))
        self.assertEqual(FR.START_REF, 'ref1')

    def test_the_fake_table_is_a_real_table(self):
        src = FakeSource()
        t = src.target_table('dev50800-dev51059')
        self.assertIsInstance(t, TT.TargetTable)
        rel = src.full_target('dev50801')
        row = t.row_for_refs([r['image_sha256'] for r in rel['refs']])
        self.assertEqual(row['person_id'], 'dev50801')
        t.check_meta(row, rel['meta'])
        with self.assertRaises(TT.TargetTableRefused):
            t.check_meta(row, dict(rel['meta'], recipe_sha256='0' * 64))
        path, sha = src.table_pin('dev50800-dev51059')
        with self.assertRaises(TT.TargetTableRefused):
            TT.TargetTable(path, '0' * 64)


class StubT:
    """r3a_target's names P26aSource calls, delegating to a FakeSource, with r3a_target's own exception types."""

    def __init__(self, fake):
        self.fake, self.calls, self.stop, self.stop_block = fake, [], set(), None
        for k in ('TargetError', 'BlockStopped', 'LedgerRefused', 'GATE', 'TT', 'F'):
            setattr(self, k, getattr(TG, k))

    def people(self, kind, block_dir, n, gate, ledger, table=None):
        self.calls.append(('people', kind, block_dir, n, gate, ledger, table))
        block = {d: b for b, d in self.fake.bind['block_dirs'].items()}[block_dir]
        if block == self.stop_block:
            raise self.BlockStopped(f'people({kind}): the block folder holds the stop marker')
        try:
            return self.fake.pick(kind, block, n, table)
        except FakeRefused as e:
            raise self.TargetError(str(e)) from None

    def small_start(self, pid, gate, ledger, block_dir, ref='ref1'):
        self.calls.append(('small_start', pid, gate, ledger, block_dir, ref))
        if pid in self.stop:
            raise self.BlockStopped(f'{pid}: its block folder holds the stop marker')
        try:
            return self.fake.small_start(pid, gate, ledger, block_dir, ref=ref)
        except FakeRefused as e:
            raise self.LedgerRefused(f'split_guard refuses {e}') from None

    def block_record(self, d, pid):
        self.calls.append(('block_record', d, pid))
        if pid in self.stop:
            raise self.BlockStopped(f'{pid}: stopped')
        return {'person_id': pid, 'shots': [{'ref': r, 'shot': s} for r, s in self.fake.ref_shots(pid)]}, {'dir': pid}

    def release_bundle(self, rec, refs, gate, ledger, block_dir):
        """r3a_light.release_bundle's stand-in (the source's test seam): release_target's bundle plus light."""
        self.calls.append(('release_bundle', rec['person_id'], refs, gate, ledger, block_dir))
        try:
            return self.fake.full_target(rec['person_id'])
        except FakeRefused as e:
            raise self.TargetError(str(e)) from None

    def release_target(self, rec, refs, gate, ledger, d):
        """r3a_target.release_target's stand-in: the bundle without light (release_bundle adds it; never called)."""
        self.calls.append(('release_target', rec['person_id'], refs, gate, ledger, d))
        try:
            return {k: v for k, v in self.fake.full_target(rec['person_id']).items() if k != 'light'}
        except FakeRefused as e:
            raise self.TargetError(str(e)) from None

    def start_face_ref(self, pool_rec, gate, ledger, pid, d):
        self.calls.append(('start_face_ref', pool_rec, gate, ledger, pid, d))
        return FR.pool_face()


class StubS:
    def __init__(self, fake):
        self.fake, self.bad = fake, set()
        self.SmallStartError = FR.small_module().SmallStartError

    def small_start_authority(self, start, gates):
        if start['person_id'] in self.bad:
            raise self.SmallStartError('the start\'s registry entry is not its face at its sha256')
        return self.fake.small_start_authority(start, gates)

    def precheck_adjust(self, auth, start, adjusts):
        return self.fake.precheck_adjust(auth, start, adjusts)


class TestP26aSource(T.Base):
    """P26aSource on stubs of r3a_target and r3a_small that hand the fake's results through (no D: data needed): the
    calls and their arguments, the refusals, and a stopped block."""

    FULL = 'dev50800-dev51059'

    def source(self, fake=None, **kw):
        fake = fake or FakeSource()
        args = dict(gate=fake.bind['gate'], ledger=fake.bind['ledger'], gates=fake.bind['gates'],
                    block_dirs=fake.bind['block_dirs'], full_block=self.FULL, pool_rec={'pool': 'T-START'},
                    released={f'dev{50800 + k}': fake.refs(f'dev{50800 + k}') for k in range(260)},
                    tables={self.FULL: fake.table_pin(self.FULL)})
        stub = StubT(fake)
        args['release_bundle'] = stub.release_bundle                 # the marked seam until P26b's r3a_light lands
        args.update(kw)
        src = FR.P26aSource(**args)
        src.T, src.S = stub, StubS(fake)
        return src, fake

    @needs_small_build
    def test_small_tasks_through_the_source(self):
        src, fake = self.source()
        self.assertEqual(src.refused, (TG.TargetError, TG.GATE.GateRefused))
        self.assertTrue(issubclass(TG.LedgerRefused, TG.TargetError) and issubclass(TG.BlockStopped, TG.TargetError))
        rows, rep = ok(FR.generate, 'test', src, GB)
        want, wrep = ok(FR.generate, 'test', FakeSource(), GB)
        self.assertEqual(rows, want)
        self.assertEqual(rep, wrep)
        b = fake.bind
        self.assertEqual(src.T.calls[0], ('people', 'small', b['block_dirs']['dev30400-dev30509'], 80, b['gate'],
                                          b['ledger'], None))
        self.assertEqual(src.T.calls[1][2:], (b['gate'], b['ledger'], b['block_dirs']['dev30400-dev30509'], 'ref1'))

    def test_people_through_the_source(self):
        """P26aSource.people(kind, block, n, table) is r3a_target.people(kind, block_dir, n, gate, ledger, table) on
        the block's folder; any refusal of it (TargetError, BlockStopped, GateRefused) or no folder stops the build."""
        self.assertEqual(list(inspect.signature(TG.people).parameters),
                         ['kind', 'block_dir', 'n', 'gate', 'ledger', 'table'])
        self.assertIsNone(inspect.signature(TG.people).parameters['table'].default)
        src, fake = self.source()
        tab = fake.target_table('dev50300-dev50399')
        got = src.people('full', 'dev50300-dev50399', 50, table=tab)
        self.assertEqual(got, fake.pick('full', 'dev50300-dev50399', 50, tab))
        self.assertIs(src.T.calls[-1][-1], tab)
        self.assertEqual(src.T.calls[-1][:-1], ('people', 'full', fake.bind['block_dirs']['dev50300-dev50399'], 50,
                                                fake.bind['gate'], fake.bind['ledger']))
        src, _ = self.source(FakeSource(skip_people={'dev50400'}))
        with raises(self, FR.SourceStop, r'people\(small\) of dev50400-dev50759 refuses \(TargetError: '):
            src.people('small', 'dev50400-dev50759', 360)
        src, _ = self.source()
        src.T.stop_block = 'dev50400-dev50759'
        with raises(self, FR.SourceStop, r'refuses \(BlockStopped: '):
            FR.generate('test', src, GB)
        src, _ = self.source()
        with raises(self, FR.SourceStop, 'no block folder'):
            src.people('small', 'dev39999-dev39999', 1)

        def gate_refuses(*a, **k):
            raise TG.GATE.GateRefused('people needs the sha-pinned R3a G14 table and report')
        src.T.people = gate_refuses
        with raises(self, FR.SourceStop, 'GateRefused'):
            FR.generate('test', src, GB)

    @needs_small_build
    def test_refusals_and_a_stopped_block(self):
        fake = FakeSource(refuse_people={'dev30401'})
        src, _ = self.source(fake)
        src.S.bad = {'dev30402'}
        try:
            rows, rep = FR.generate('test', src, GB)
        except Exception as e:                    # noqa: BLE001  one refused start never stops the split (M1)
            self.fail(f'generate stopped: {type(e).__name__}: {str(e)[:200]}')
        self.assertNotIn('dev30401', {r['person_id'] for r in rows})
        self.assertNotIn('dev30402', {r['person_id'] for r in rows})
        self.assertEqual(rep['people_refused'], 2)
        self.assertEqual(sum(v['start_invalid'] for v in rep['per_family'].values()), 1)
        src, _ = self.source()
        src.T.stop = {'dev30405'}
        order = [r['person_id'] for r in ok(FR.generate, 'test', FakeSource(), GB)[0]]
        with raises(self, FR.SourceStop, 'the block is stopped'):
            FR.generate('test', src, GB)
        self.assertIn('dev30405', order)

    @needs_full_build
    def test_full_episodes_through_the_source(self):
        src, fake = self.source()
        eps, rep = ok(FR.generate_full, 'test', src, GB)
        want, wrep = ok(FR.generate_full, 'test', FakeSource(), GB)
        self.assertEqual([e['spec'] for e in eps], [e['spec'] for e in want])
        self.assertEqual(rep, wrep)
        d = fake.bind['block_dirs'][self.FULL]
        rel = [c for c in src.T.calls if c[0] == 'release_bundle'][0]
        self.assertEqual(rel, ('release_bundle', 'dev30300', fake.refs('dev30300'), fake.bind['gate'],
                               fake.bind['ledger'], d))
        self.assertNotIn('release_target', [c[0] for c in src.T.calls])            # the bundle is release_bundle's
        self.assertEqual(src.ref_shots('dev30300'), [tuple(x) for x in SHOTS])     # the record full_target read
        with raises(self, FR.SourceStop, 'before full_target'):
            src.ref_shots('dev30329')
        self.assertEqual([O.light_query(e['spec']['opening'][0]['user']) for e in eps[:6]],
                         [fake.light(e['spec']['meta']['person_id']) for e in eps[:6]])   # the bundle's light
        self.assertEqual(len({O.light_query(e['spec']['opening'][0]['user']) for e in eps}), 6)
        sfr = [c for c in src.T.calls if c[0] == 'start_face_ref'][0]
        self.assertEqual(sfr, ('start_face_ref', {'pool': 'T-START'}, fake.bind['gate'], fake.bind['ledger'],
                               'dev30300', d))
        self.assertEqual(eps[0]['start']['face'], FR.pool_face())
        # Separate pool gate in gates dict (as r3a_dataset_prep passes): full_start passes gates[POOL_MEAN], not gate
        pool_gate = object()
        src2, fake2 = self.source(gates={TG.GATE.PERSON: fake.bind['gate'], TG.GATE.POOL_MEAN: pool_gate})
        src2.full_start('dev30300')
        sfr2 = [c for c in src2.T.calls if c[0] == 'start_face_ref'][0]
        self.assertIs(sfr2[2], pool_gate)
        self.assertIsNot(sfr2[2], fake2.bind['gate'])

    @needs_full_build
    def test_full_refusals_and_stops(self):
        released = {f'dev{30300 + k}': FakeSource().refs(f'dev{30300 + k}') for k in range(30) if k != 2}
        src, _ = self.source(released=released)
        eps, rep = ok(FR.generate_full, 'test', src, GB)
        self.assertNotIn('dev30302', [e['spec']['meta']['person_id'] for e in eps])
        self.assertEqual((rep['people_refused'], rep['people_invalid']), (1, 0))
        for kw, why in (({'pool_rec': None}, 'pooled-mean record'),
                        ({'tables': {}}, 'no target table pin'),
                        ({'full_block': 'dev39999-dev39999'}, 'names no block')):
            src, _ = self.source(**kw)
            with raises(self, FR.SourceStop, why, msg=str(kw)[:40]):
                FR.generate_full('test', src, GB)
        src, fake = self.source()
        path, _sha = src.tables[self.FULL]
        src.tables = {self.FULL: (path, '0' * 64)}
        with raises(self, FR.SourceStop, 'does not open'):
            FR.generate_full('test', src, GB)
        src, _ = self.source()
        src.T.stop = {'dev30303'}
        with raises(self, FR.SourceStop, 'the block is stopped'):
            FR.generate_full('test', src, GB)

    @needs_small_build
    def test_the_release_bundle_seam(self):
        """full_target's bundle is r3a_light.release_bundle (coordinator 17 Nov). The seam (release_bundle=) is
        the tests' only: without it, a tree with no runner/r3a_light.py stops the full build (SourceStop) and small
        builds never reach it; once P26b's module is in the tree, its release_bundle has the signature the seam stands
        in for (then drop the seam)."""
        self.assertEqual(FR.LIGHT_FILE, os.path.join('runner', 'r3a_light.py'))
        sig = inspect.signature(FR.P26aSource).parameters
        self.assertEqual((list(sig)[-1], sig['release_bundle'].default), ('release_bundle', None))
        src, _fake = self.source(release_bundle=None)
        ok(FR.generate, 'test', src, GB)                           # small builds never call release_bundle
        if not os.path.isfile(os.path.join(FR.ROOT, FR.LIGHT_FILE)):
            with raises(self, FR.SourceStop, r'runner/r3a_light\.py \(P26b\) is not in this tree'):
                FR.generate_full('test', src, GB)
            self.assertNotIn('light', FR._RUN)
        else:
            rb = inspect.signature(FR.light_module().release_bundle).parameters
            self.assertEqual(list(rb), ['rec', 'refs', 'gate', 'ledger', 'block_dir', 'mfst'])
            # P26b v3: mfst (the light manifest) is a test hook; full_target passes the first five only, so
            # it must default to None (release_bundle then reads the pinned manifest)
            self.assertIs(rb['mfst'].default, None)
        self.assertEqual([c for c in src.T.calls if c[0] == 'release_bundle'], [])

    @needs_small_build
    def test_a_control_refusal_stops_the_build(self):
        self.assertIn('control', FR.STOP_CODES)
        with raises(self, FR.BuildError, 'stops the build: control'):
            FR.generate('test', FakeSource(guard_rate=1.0, guard_code='control'), GB)


class TestRealPeople(T.Base):
    """P26aSource.people and people_of on the real r3a_target.people (main f1cdbfd), in a child that imports main's
    own fixtures (runner/tests/m4_r3a_small_start_test: a fake ledger under RUNNER_TEST_TMP, a fake gate, draw folders
    of fake records, a target table written by r3a_target.target_table): no D: data, no face file; the real ledger is
    only read."""

    @needs_file('mh_character/mhc_spec.py', 'the older character generator',
                'the target table records the sha256 of each builder file')
    def test_people_on_the_real_function(self):
        got = self.child(PEOPLE_CHILD, [ROOT], 'people.json', RUNNER_TEST_TMP=os.path.join(self.tmp, 'runner'))
        self.assertEqual((got['ok'], got['errors']), (True, []))
        self.assertEqual(got['source'], got['real'])                    # handed through as r3a_target returns it
        gate1 = {'split_guard': 0, 'gate': 1, 'table': 0}
        self.assertEqual(got['small4'], [['dev30605', 'dev30600', 'dev30603', 'dev30601'], ['dev30604'],
                                         {'spares_short': 0, 'skipped': gate1}])
        self.assertEqual(got['small6'], [['dev30605', 'dev30600', 'dev30603', 'dev30601', 'dev30604', 'dev30606'],
                                         ['dev30607'], {'spares_short': 1, 'skipped': gate1}])
        self.assertEqual(got['full3'], [['dev30605', 'dev30600', 'dev30603'], ['dev30601'],
                                        {'spares_short': 0, 'skipped': {'split_guard': 0, 'gate': 0, 'table': 4}}])
        self.assertEqual(got['full3'][:2], [got['full_real']['list'], got['full_real']['spares']])
        self.assertRegex(got['below_n'], r'^people\(small\) of dev30600-dev30624 refuses \(TargetError: '
                                         r'people\(small\): 7 admissible people in the block, fewer than n = 8')
        self.assertRegex(got['stopped'], r'^people\(small\) of stopped refuses \(BlockStopped: ')
        self.assertRegex(got['no_table'], r'^people\(full\) of dev30600-dev30624 refuses \(TargetError: '
                                          r'people\(full\): full targets come only from')


class TestRealRelease(T.Base):
    """P26b's blocker: table_row on REAL release_target and target_table output. P26b's dev draw
    (REAL_DRAW, read-only; copied, since target_table writes its table into the draw folder) through r3a_target's own
    functions, with the tree's real ledger (photoreal/block_ledger.json, read once and copied: the copy's r3a_dev use
    is this test's own claim, as the run ID of R3a's is never read), a G14 table and report written for the drawn
    people (main's fixture), and stand-in image sha256s (no image is read). Counts only. The copy and the child's
    whole fixture folder live only on D: (coordinator, 17 Nov: face states are MetaHuman-derived) and are deleted
    after the test; with D: absent the test skips. Every released person passes
    table_row; shot names differ from ref names (at least one person), which the old rule (the table's shot against
    the released shot) refused; and generate_full('dev') builds its 4 full episodes through P26aSource."""

    d_ok = ()

    def writes_outside(self, paths):
        """Base's write audit, except this test's own D: folder (the copy may live nowhere else)."""
        return [p for p in super().writes_outside(paths) if not any(T.under(p, x) for x in self.d_ok)]

    def test_table_row_on_the_real_release_and_table(self):
        if os.environ.get('R2GA_REAL_DRAW'):                 # review S4: a named draw must be there (no skip)
            self.assertTrue(os.path.ismount(D_ROOT) and os.path.isfile(os.path.join(REAL_DRAW, 'manifest.json')),
                            f'R2GA_REAL_DRAW names no dev draw on D: ({REAL_DRAW})')
        why = file_reason(os.path.join(REAL_DRAW, 'manifest.json'), 'the drawn people of the dev block (face states, '
                                                                     'read and copied under the data root only)')
        if why or not os.path.ismount(D_ROOT):
            self.skipTest(why or f'needs {D_ROOT} mounted: the draw copy is made under the data root only')
        self.assertTrue(os.path.realpath(REAL_DRAW).startswith(D_ROOT + '/'), 'the dev draw is read on D: only')
        base = os.path.realpath(os.environ.get('CHARGEN_TEST_TMP') or REAL_TMP_D)
        self.assertTrue(base.startswith(D_ROOT + '/'), f'the draw copy must live on D:, not {base}')
        self.d_ok = (base,)
        os.makedirs(base, exist_ok=True)
        d = os.path.realpath(tempfile.mkdtemp(prefix='r2ga_real_release_', dir=base))

        def drop():
            shutil.rmtree(d, ignore_errors=True)
            self.assertFalse(os.path.exists(d), f'the D: copy {d} was not deleted')
        self.addCleanup(drop)
        self.assertTrue(d.startswith(D_ROOT + '/'), d)
        self.assertEqual(os.stat(d).st_dev, os.stat(D_ROOT).st_dev)
        self.assertNotEqual(os.stat(d).st_dev, os.stat(self.tmp).st_dev)          # not the ext4 test folder
        got = self.child(REAL_RELEASE_CHILD, [ROOT, REAL_DRAW], 'real_release.json', RUNNER_TEST_TMP=d)
        self.assertEqual((got['ok'], got['errors'], got.get('copy_on_d')), (True, [], True))
        c = got['counts']
        sys.stderr.write(f'real release (counts): {json.dumps(c, sort_keys=True)}; dev full {got["dev_full"]}\n')
        self.assertGreaterEqual(c['released'], 4)
        self.assertEqual(c['table_row_ok'], c['released'])
        self.assertGreater(c['people_ref_ne_shot'], 0)                # a person whose ref name is not its shot name
        self.assertEqual(c['old_rule_differs'], c['people_ref_ne_shot'])
        self.assertEqual(c['ref_as_shot_refused'], c['people_ref_ne_shot'])
        self.assertEqual((got['dev_full']['episodes'], got['dev_full']['invalid']), (4, 0))
        self.assertGreater(got['dev_full']['ref_ne_shot'], 0)


class TestP24cInStep(T.Base):
    """Ruling (b) of 17 Nov: one full and one small entry's spec through P24c's real r3a checks (runner/episode.py on
    main with P24c f1: spec_problems and r3a_prebegin), on P24c's own fixture (runner/tests/common.R3aFix: the gates,
    the reference files, the shot records file, the person's draw folder), so families_r3a and P24c stay in step.
    The full entry is full_episode on the fixture's release; the small one generate('dev') and episode() for the
    fixture's person (dev30600). The start rides beside the spec, so the test maps it as the bridge does
    (start_face; a small task's start_state). The pooled mean is P26a's state on D: (read in place, never copied; its
    sha256 is r3a_faces' T-START pin): without it the test skips."""

    def test_full_and_small_specs_pass_p24cs_checks(self):
        if not os.path.isfile(POOL_CACHE):
            self.skipTest(file_reason(POOL_CACHE, 'the stored pooled-mean start state (a face state under the data root)'))
        rt = os.path.join(self.tmp, 'rt')
        os.makedirs(rt)
        got = self.child(IN_STEP_CHILD, [ROOT, POOL_CACHE], 'in_step.json', RUNNER_TEST_TMP=rt)
        self.assertEqual((got['ok'], got['errors']), (True, []))
        self.assertEqual((got['full_spec_problems'], got['small_spec_problems']), ([], []))
        f = got['full']
        self.assertEqual((f['kind'], f['images'], f['shots'], f['start'], f['episode_id'], f['calls']),
                         ('pool_mean', True, True, True, True, []))
        self.assertEqual(f['seed'], f['spec_seed'])
        self.assertEqual(f['seed'], f['entry_seed'])
        self.assertEqual(f['ref_keys'], ['file', 'image_id', 'image_sha256', 'shot', 'size', 'view'])
        self.assertTrue(f['shot_is_id'])
        s = got['small']
        self.assertEqual((s['kind'], s['images'], s['shots'], s['rows'], s['source']),
                         ('person', {}, {}, True, 'person'))
        self.assertEqual((s['start_seed_in_spec'], s['refs_in_spec']), (False, False))


if __name__ == '__main__':
    sys.exit(T.main(sys.modules[__name__]))
