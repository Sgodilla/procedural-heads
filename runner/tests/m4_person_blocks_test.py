"""P26a: R3a's people come from split_guard only (runner/r3a_target.py Ledger, release_target, start_face_ref), 16 Nov
2026. R3aPersonBlocks: the block's list, check_seed then check_use per person (purpose = the block's kind, test
R3a:v1, the run ID read from its file), refusals with who holds the place, and D2 (the part-1 review):
release_target and start_face_ref check the ledger as well as the gate, so a person refused for another reason who
still holds an old PASS row is refused.

Every ledger here is a fake written under this test's own temp folder (RUNNER_TEST_TMP, else a new system temp
folder): the five ruled R3a blocks and one development block, no real entry. claim, refuse and close run only on that
fake. CHARGEN_LEDGER names a path in an empty temp folder before split_guard is loaded, and every call passes the fake
ledger's path. Nothing reads a face file, a library or the real ledger; no Blender.

    cd procedural-heads && RUNNER_TEST_TMP=... nice -n 19 ~/venvs/chargen-model/bin/python -I -B \
        runner/tests/m4_person_blocks_test.py
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
_base = os.environ.get('RUNNER_TEST_TMP')
if _base:
    os.makedirs(_base, exist_ok=True)
TMP = os.path.realpath(tempfile.mkdtemp(prefix='p26a_blocks_', dir=_base or None))
os.environ['CHARGEN_LEDGER'] = os.path.join(TMP, 'no_ledger_here', 'block_ledger.json')     # before any import
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import runner.r3a_gate as G  # noqa: E402
import runner.r3a_markers as M  # noqa: E402
import runner.r3a_target as T  # noqa: E402

REAL_LEDGER = os.path.join(ROOT, 'photoreal', 'block_ledger.json')
for _p in (TMP, os.environ['CHARGEN_LEDGER']):
    assert not (os.path.realpath(_p) + os.sep).startswith(os.path.realpath(ROOT) + os.sep)
SG = T.dep('split_guard')
SG.LEDGER = os.environ['CHARGEN_LEDGER']
DEV, TRN = 'dev30600-dev30624', 'dev30000-dev30199'
RULED = {TRN: ('r3a_trn', 180), 'dev30200-dev30259': ('r3a_eval', 50), 'dev30300-dev30329': ('r3a_test', 25),
         'dev30400-dev30509': ('r3a_test', 100), DEV: ('r3a_dev', 20)}


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def blk(name, kind, **kw):
    first, last = name.split('-')
    return dict(block=name, split='dev', lo=int(first[3:]), hi=int(last[3:]), kind=kind,
                note='P26a test fixture, not a ledger entry', **kw)


def real_sha():
    """The real ledger's sha256, or None while there is none (it is not shipped): every test checks it is unchanged."""
    if not os.path.exists(REAL_LEDGER):
        return None
    with open(REAL_LEDGER, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


REAL_SHA = real_sha()


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='t_', dir=TMP)
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.addCleanup(lambda: self.assertEqual(real_sha(), REAL_SHA, 'the real ledger changed'))
        self.ledger = os.path.join(self.tmp, 'block_ledger.json')
        blocks = [blk('dev000-dev299', 'development')]
        blocks += [blk(n, kind, use_n=n_use, assigned_to='R3a') for n, (kind, n_use) in RULED.items()]
        with open(self.ledger, 'w') as f:
            json.dump({'version': 1, 'about': 'P26a test ledger', 'blocks': blocks, 'uses': [], 'exclusions': []}, f)
        self.assertFalse(os.path.exists(REAL_LEDGER) and os.path.samefile(self.ledger, REAL_LEDGER))

    def claim(self, block=DEV):
        run = SG.claim(block, M.TEST, 'R3a', ledger_path=self.ledger)['run']
        return self.runfile(run), run

    def runfile(self, run, name='run'):
        p = os.path.join(self.tmp, name)
        with open(p, 'w') as f:
            f.write(run + '\n')
        return p

    def refused(self, fn, *a, want=None, exc=T.LedgerRefused, **kw):
        try:
            fn(*a, **kw)
        except exc as e:
            msg = str(e)
        except Exception as e:
            self.fail(f'raised {type(e).__name__}: {str(e)[:200]}, not {exc.__name__}')
        else:
            self.fail('not refused')
        if want:
            self.assertIn(want, msg)
        return msg


class R3aPersonBlocks(Case):
    def test_block_list_and_seeds(self):
        rf, _run = self.claim()
        L = T.Ledger(DEV, rf, self.ledger)
        self.assertEqual(L.kind, 'r3a_dev')
        self.assertEqual(L.people(), [f'dev{k}' for k in range(30600, 30620)])
        self.assertEqual(L.people(first=3), ['dev30600', 'dev30601', 'dev30602'])
        for pid in ('dev30600', 'dev30619'):
            k = int(pid[3:])
            self.assertEqual(L.check(pid), (9_500_000 + k, k))

    def test_6_1_check_seed_then_check_use(self):
        """Every person: check_seed(pid, seed_of) and then check_use(pid, the block's kind, test R3a:v1, the run ID,
        block), in that order, before anything else (a spy on split_guard's own functions)."""
        rf, run = self.claim()
        L = T.Ledger(DEV, rf, self.ledger)
        calls = []
        real_seed, real_use = SG.check_seed, SG.check_use

        def spy_seed(pid, seed):
            calls.append(('check_seed', pid, seed))
            return real_seed(pid, seed)

        def spy_use(pid, purpose, test=None, ledger_path=None, run=None, *, block=None, cells=None):
            calls.append(('check_use', pid, purpose, test, ledger_path, run, block, cells))
            return real_use(pid, purpose, test=test, ledger_path=ledger_path, run=run, block=block, cells=cells)
        SG.check_seed, SG.check_use = spy_seed, spy_use
        got = []
        try:
            for pid in ('dev30605', 'dev30622'):
                try:
                    got.append(L.check(pid))
                except T.LedgerRefused:
                    got.append('refused')
        finally:
            SG.check_seed, SG.check_use = real_seed, real_use
        self.assertEqual(calls, [
            ('check_seed', 'dev30605', 9_530_605),
            ('check_use', 'dev30605', 'r3a_dev', 'R3a:v1', os.path.abspath(self.ledger), run, DEV, None),
            ('check_seed', 'dev30622', 9_530_622),
            ('check_use', 'dev30622', 'r3a_dev', 'R3a:v1', os.path.abspath(self.ledger), run, DEV, None)])
        self.assertEqual(got, [(9_530_605, 30605), 'refused'])               # dev30622: a spare

    def test_not_an_r3a_block(self):
        rf, _run = self.claim()
        with self.assertRaises(T.TargetError):
            T.Ledger('dev000-dev299', rf, self.ledger)

    def test_run_id_file(self):
        for bad in ('', 'not a run id', 'ABCDEF0123', '0123 4567', 'x' * 40):
            p = self.runfile(bad, 'bad')
            msg = self.refused(T.read_run_id, p, exc=T.TargetError, want='does not hold one run ID')
            if bad:
                self.assertNotIn(bad, msg)

    def test_claim_and_run(self):
        _rf, real = self.claim()
        other = self.runfile('0123456789abcdef0123456789abcdef', 'other')
        L = T.Ledger(DEV, other, self.ledger)
        msg = self.refused(L.check, 'dev30600', want='split_guard refuses dev30600')
        self.assertNotIn('0123456789abcdef0123456789abcdef', msg)            # a wrong run ID is scrubbed too
        self.assertIn('<run ID>', msg)
        self.assertNotIn(real, msg)
        # an unclaimed block
        L2 = T.Ledger(TRN, other, self.ledger)
        self.refused(L2.check, 'dev30000', want='has not been claimed')

    def test_outside_the_block_and_spares(self):
        rf, _run = self.claim()
        L = T.Ledger(DEV, rf, self.ledger)
        self.refused(L.check, 'dev30000', want='not in dev30600-dev30624')        # an r3a_trn person
        self.refused(L.check, 'dev00042', want='not in dev30600-dev30624')        # a development person
        self.refused(L.check, 'dev30621', want='a spare')
        self.refused(L.check, 'dev30625', want='not in dev30600-dev30624')
        self.refused(L.check, 'trn000001', want='split_guard refuses')

    def test_refused_person_names_its_replacement(self):
        rf, _run = self.claim()
        L = T.Ledger(DEV, rf, self.ledger)
        SG.refuse('dev30603', 'face_overlap', 'p26a test', ledger_path=self.ledger)
        msg = self.refused(L.check, 'dev30603', want='refused (face_overlap')
        self.assertIn('dev30620 holds its place now', msg)
        self.assertEqual(L.people()[-1], 'dev30620')
        self.assertNotIn('dev30603', L.people())
        self.assertEqual(L.check('dev30620'), (9_530_620, 30620))
        self.assertEqual(L.held_by('dev30600'), 'it has not been refused')

    def test_closed_claim(self):
        rf, run = self.claim()
        L = T.Ledger(DEV, rf, self.ledger)
        SG.close(DEV, M.TEST, run, ledger_path=self.ledger)
        msg = self.refused(L.check, 'dev30600', want='closed its claim')
        self.assertNotIn(run, msg)


def record(pid, k, n_shots=2):
    """A target record with the R-2 markers and the fields release_target reads (no face is drawn)."""
    return {'person_id': pid, 'block': DEV, 'kind': 'r3a_dev', 'k': k, 'seed': 9_500_000 + k,
            'licence_tag': M.LICENCE_TAG,
            'meta': M.meta(person_id=pid, k=k, face_state_sha256=sha(f'face{k}'), recipe_sha256=sha(f'recipe{k}')),
            'shots': [{'shot': f's{i}', 'ref': f'ref{i + 1}'} for i in range(n_shots)]}


def refs(k, n=2):
    return [{'image_id': f'img{k}_{i}', 'view': 'front', 'size': 512, 'file': f'{k}_{i}.png', 'shot': f'ref{i + 1}',
             'image_sha256': sha(f'img{k}_{i}')} for i in range(n)]


SCREEN = {'screen_version': 'adult_screen_v1', 'prereg_sha256': sha('prereg'),
          'prereg_amendments': [{'file': G.AMENDMENT, 'sha256': G.AMENDMENT_SHA256}]}


def row(rec, verdict='PASS'):
    k = rec['k']
    return {'person_id': rec['person_id'], 'verdict': verdict, 'population': M.POPULATION, 'block': DEV, 'cell': None,
            'library': M.library(), 'k': k, 'face_sha256': sha(f'face{k}'), 'recipe_sha256': sha(f'recipe{k}'),
            'screen': SCREEN, 'generator_pin': 'pin', 'action': None,
            'shots': [{'shot': r['shot'], 'image_sha256': r['image_sha256'], 'verdict': 'PASS'} for r in refs(k)]}


def pool_row(face=T.T_START_POOL_SHA):
    return {'person_id': M.POOL_MEAN_ID, 'verdict': 'PASS', 'population': M.POOL_MEAN_POPULATION, 'block': None,
            'cell': None, 'library': M.library(), 'k': None, 'face_sha256': face, 'recipe_sha256': sha('poolr'),
            'screen': SCREEN, 'generator_pin': 'pin', 'action': None, 'shots': []}


def block_folder(d, recs, reach=None, stopped=False, marker=False, manifest=True):
    """A draw folder as draw_block leaves it: <pid>/target.json (the record), <pid>/state.json (bytes whose sha256 is
    the record's face sha: the fake records use sha('face<k>')), manifest.json with a clean count."""
    os.makedirs(d)
    rows = []
    for r in recs:
        os.makedirs(os.path.join(d, r['person_id']))
        with open(os.path.join(d, r['person_id'], 'target.json'), 'wb') as f:
            f.write(T.canon(r))
        with open(os.path.join(d, r['person_id'], 'state.json'), 'wb') as f:
            f.write(f'face{r["k"]}'.encode())
        rows.append({'person_id': r['person_id'], 'k': r['k'], 'seed': r['seed'], 'dir': r['person_id'],
                     'face_state_sha256': r['meta']['face_state_sha256'], 'recipe_sha256': r['meta']['recipe_sha256']})
    mfst = {'not_for_use': 'draw manifest', 'block': DEV, 'people': rows,
           'reach': {'n_flagged': 0, 'flagged_people': []} if reach is None else reach}
    if stopped:
        mfst['stopped'] = {'by': 'reach', 'n_flagged': 1}
    if manifest:
        with open(os.path.join(d, 'manifest.json'), 'wb') as f:
            f.write(T.canon(mfst))
    if marker:
        with open(os.path.join(d, T.STOP_FILE), 'wb') as f:
            f.write(b'{}')
    return d


class R3aReleaseLedger(Case):
    def gate(self, rows):
        raw = ''.join(json.dumps(r, sort_keys=True, separators=(',', ':')) + '\n'
                      for r in sorted(rows, key=lambda r: r['person_id'])).encode()
        tp = os.path.join(self.tmp, f'table{len(os.listdir(self.tmp))}.jsonl')
        with open(tp, 'wb') as f:
            f.write(raw)
        tsha = hashlib.sha256(raw).hexdigest()
        rraw = json.dumps({'go': True, 'dry_run': False, 'table_sha256': tsha}).encode()
        rp = tp[:-6] + '_report.json'
        with open(rp, 'wb') as f:
            f.write(rraw)
        return G.Gate(tp, tsha, rp, hashlib.sha256(rraw).hexdigest())

    def test_release_needs_ledger_and_gate(self):
        rf, _run = self.claim()
        L = T.Ledger(DEV, rf, self.ledger)
        recs = [record('dev30600', 30600), record('dev30601', 30601)]
        bd = block_folder(os.path.join(self.tmp, 'blk'), recs)
        g = self.gate([row(r) for r in recs])
        out = T.release_target(recs[0], refs(30600), g, L, bd)
        self.assertEqual(out['person_id'], 'dev30600')
        self.assertEqual(out['meta']['adult_table_sha256'], g.sha256)
        self.assertEqual(out['meta']['adult_report_sha256'], g.report_sha256)
        self.assertEqual(out['meta'].get('block'), DEV)                    # P24c, 17 Nov: the runner's records
        given = refs(30600)                                                 # P24c: each ref keeps its image_sha256
        self.assertEqual(out['refs'], [{k: r[k] for k in ('image_id', 'view', 'size', 'file', 'shot',
                                                          'image_sha256')} for r in given])
        self.assertEqual([r['image_sha256'] for r in out['refs']], [sha('img30600_0'), sha('img30600_1')])
        extra = [dict(r, note='x') for r in given]                         # no other key is passed through
        self.assertEqual(T.release_target(recs[0], extra, g, L, bd)['refs'], out['refs'])
        # D2: excluded for another reason (face_overlap), holding an old PASS row: refused, the replacement named
        SG.refuse('dev30600', 'face_overlap', 'p26a test', ledger_path=self.ledger)
        self.assertEqual(g.check('person', {'person_id': 'dev30600', 'block': DEV, 'face_sha256': sha('face30600'),
                                            'recipe_sha256': sha('recipe30600'), 'image_sha256': []})['verdict'],
                         'PASS')                                    # the stale row still says PASS
        msg = self.refused(T.release_target, recs[0], refs(30600), g, L, bd, want='refused (face_overlap')
        self.assertIn('dev30620 holds its place now', msg)
        g_fail = self.gate([row(recs[0], verdict='FAIL'), row(recs[1])])  # X2: the ledger is asked before the gate
        self.refused(T.release_target, recs[0], refs(30600), g_fail, L, bd, want='refused (face_overlap')
        self.assertEqual(T.release_target(recs[1], refs(30601), g, L, bd)['person_id'], 'dev30601')

    def test_release_refusals(self):
        rf, _run = self.claim()
        L = T.Ledger(DEV, rf, self.ledger)
        rec = record('dev30602', 30602)
        bd = block_folder(os.path.join(self.tmp, 'blk'), [rec])
        g = self.gate([row(rec)])
        self.refused(T.release_target, rec, refs(30602), g, None, bd, want="ledger of the target's own block")
        L2 = T.Ledger(TRN, rf, self.ledger)
        self.refused(T.release_target, rec, refs(30602), g, L2, bd, want="ledger of the target's own block")
        self.refused(T.release_target, rec, refs(30602), None, L, bd, exc=G.GateRefused)
        nfu = dict(rec, not_for_use='x')
        self.refused(T.release_target, nfu, refs(30602), g, L, block_folder(os.path.join(self.tmp, 'nfu'), [nfu]),
                     exc=T.TargetError, want='not_for_use')
        s1 = dict(rec, seed=1)
        self.refused(T.release_target, s1, refs(30602), g, L, block_folder(os.path.join(self.tmp, 's1'), [s1]),
                     exc=T.TargetError, want='seed or k')
        self.refused(T.release_target, rec, refs(30602, 1), g, L, bd, exc=T.TargetError, want='1 refs for 2 shots')
        bad = refs(30602)
        bad[1]['image_sha256'] = sha('another image')
        self.refused(T.release_target, rec, bad, g, L, bd, exc=G.GateRefused, want='1 of 2')
        g2 = self.gate([row(rec, verdict='FAIL')])
        self.refused(T.release_target, rec, refs(30602), g2, L, bd, exc=G.GateRefused, want='verdict FAIL')

    def test_release_reads_the_block_folder(self):
        # review MUST 1 and SHOULD 5: the stop and the pinned bytes are read from the folder, never from an argument
        rf, _run = self.claim()
        L = T.Ledger(DEV, rf, self.ledger)
        rec = record('dev30603', 30603)
        g = self.gate([row(rec)])
        go = lambda d, r=rec: T.release_target(r, refs(30603), g, L, d)
        self.assertEqual(go(block_folder(os.path.join(self.tmp, 'ok'), [rec]))['person_id'], 'dev30603')
        self.refused(go, block_folder(os.path.join(self.tmp, 'mk'), [rec], marker=True), exc=T.BlockStopped)
        self.refused(go, block_folder(os.path.join(self.tmp, 'mk2'), [rec], marker=True, manifest=False),
                     exc=T.BlockStopped)                                       # a partial draw's marker alone
        self.refused(go, block_folder(os.path.join(self.tmp, 'st'), [rec], stopped=True), exc=T.BlockStopped)
        for i, reach in enumerate((None, {'n_flagged': 1}, {})):
            d = block_folder(os.path.join(self.tmp, f'rc{i}'), [rec], reach=reach or {'n_flagged': None})
            self.refused(go, d, exc=T.BlockStopped)                            # no clean count
        self.refused(go, block_folder(os.path.join(self.tmp, 'nm'), [rec], manifest=False), exc=T.TargetError,
                     want='no finished draw')
        self.refused(go, block_folder(os.path.join(self.tmp, 'other'), [record('dev30604', 30604)]),
                     exc=T.TargetError, want="not in this block folder's draw")
        d = block_folder(os.path.join(self.tmp, 'edit'), [rec])
        self.refused(go, d, dict(rec, meta=dict(rec['meta'], recipe_sha256=sha('x'))), exc=T.TargetError,
                     want="not the block folder's own target.json")
        with open(os.path.join(d, 'dev30603', 'state.json'), 'wb') as f:
            f.write(b'a re-draw elsewhere')
        self.refused(go, d, exc=T.TargetError, want="not the record's pinned face sha256")

    def test_start_face_ref(self):
        rf, _run = self.claim()
        L = T.Ledger(DEV, rf, self.ledger)
        pool = {'licence_tag': M.LICENCE_TAG,
                'meta': M.meta(face_state_sha256=T.T_START_POOL_SHA, recipe_sha256=sha('poolr'))}
        g = self.gate([pool_row()])
        bd = block_folder(os.path.join(self.tmp, 'blk'), [record(f'dev{k}', k) for k in (30604, 30605, 30621)])
        self.assertEqual(T.start_face_ref(pool, g, L, 'dev30604', bd),
                         {'library': 'identity_v21', 'id': 'r3a_pool_mean', 'sha256': T.T_START_POOL_SHA})
        SG.refuse('dev30604', 'face_overlap', 'p26a test', ledger_path=self.ledger)
        self.refused(T.start_face_ref, pool, g, L, 'dev30604', bd, want='refused (face_overlap')
        self.refused(T.start_face_ref, pool, g, L, 'dev30621', bd, want='a spare')
        self.refused(T.start_face_ref, pool, g, None, 'dev30605', bd, want="ledger of the episode person's block")
        self.refused(T.start_face_ref, dict(pool, not_for_use='x'), g, L, 'dev30605', bd, exc=T.TargetError)
        bad = dict(pool, meta=dict(pool['meta'], face_state_sha256=sha('other')))
        g_bad = self.gate([pool_row(sha('other'))])                    # NIT: a fresh PASS row is not T-START
        self.refused(T.start_face_ref, bad, g_bad, L, 'dev30605', bd, exc=T.TargetError,
                     want='not the pinned start (T_START_POOL_SHA')                            # the S2 pin's text
        g_other = self.gate([pool_row(sha('other'))])
        self.refused(T.start_face_ref, pool, g_other, L, 'dev30605', bd, exc=G.GateRefused, want='face_sha256')
        for kw in ({'marker': True}, {'stopped': True}, {'marker': True, 'manifest': False}):
            d = block_folder(os.path.join(self.tmp, 'stop' + ''.join(sorted(kw))), [record('dev30605', 30605)], **kw)
            self.refused(T.start_face_ref, pool, g, L, 'dev30605', d, exc=T.BlockStopped)
        self.refused(T.start_face_ref, pool, g, L, 'dev30606', bd, exc=T.TargetError, want="not in this block")


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
