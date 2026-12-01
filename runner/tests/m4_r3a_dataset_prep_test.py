"""P26b: runner/r3a_dataset_prep.py (stage, lists, inputs) on fakes of r3a_render, r3a_target,
r3a_gate and families_r3a. The real modules run in the dry run itself.

    TMPDIR=/var/tmp/p26b_tmp ~/venvs/chargen-model/bin/python -I -B runner/tests/m4_r3a_dataset_prep_test.py
"""
import copy
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
import unittest.mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import runner.r3a_dataset as R  # noqa: E402
import runner.r3a_dataset_job as J  # noqa: E402
import runner.r3a_dataset_prep as P  # noqa: E402
import r3a_dataset_fakes as FK  # noqa: E402

BLOCK = 'dev30600-dev30624'
POOL = b'{"pooled mean": "T-START"}'
POOL_SHA = hashlib.sha256(POOL).hexdigest()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def png(tag, w=768, h=1024):
    return P.PNG_MAGIC + b'\x00\x00\x00\x0dIHDR' + w.to_bytes(4, 'big') + h.to_bytes(4, 'big') + tag.encode()


def write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(data)
    return sha(data)


class LedgerRefused(RuntimeError):
    pass


class TargetError(RuntimeError):
    pass


class GateRefused(ValueError):
    pass


class FakeT:
    T_START_POOL_SHA = POOL_SHA
    LedgerRefused, TargetError = LedgerRefused, TargetError

    def __init__(self):
        self.refuse, self.admitted, self.tables, self.ledgers = {}, [], [], []

    def Ledger(self, block, runid_file, ledger_path):
        self.ledgers.append((block, runid_file, ledger_path))
        return ('ledger', block)

    @staticmethod
    def block_record(blk, pid):
        with open(os.path.join(blk, pid, 'target.json'), 'rb') as f:
            return json.loads(f.read()), {'dir': pid}

    def admit_release(self, rec, refs, gate, ledger, blk):
        self.admitted.append((rec['person_id'], [dict(r) for r in refs], gate.tag, ledger))
        exc = self.refuse.get(rec['person_id'])
        if exc:
            raise exc
        return {}

    def target_table(self, blk, gate, ledger, released):
        self.tables.append((blk, gate.tag, ledger, {p: [dict(r) for r in v] for p, v in released.items()}))
        data = json.dumps({'rows': sorted(released)}).encode()
        path = os.path.join(blk, 'target_table.json')
        with open(path, 'xb') as f:
            f.write(data)
        return path, sha(data)


class FakeGateMod:
    PERSON, POOL_MEAN = 'person', 'pool_mean'
    GateRefused = GateRefused

    class Gate:
        def __init__(self, t, ts, r, rs):
            for p, h in ((t, ts), (r, rs)):
                with open(p, 'rb') as f:
                    if sha(f.read()) != h:
                        raise GateRefused('pin')
            self.tag = os.path.basename(t).split('_')[0]


class FakeRender:
    def __init__(self, rows, records=None):
        self.rows, self.calls, self.hooks, self.records = rows, [], 0, records or {}

    def shot_records(self, rd):
        return copy.deepcopy(self.records[os.path.basename(rd)])

    @staticmethod
    def shot_line(row):
        return (json.dumps(row, sort_keys=True, separators=(',', ':')) + '\n').encode()

    def install_hook(self):
        self.hooks += 1

    def screen_people(self, rd, blk):
        self.calls.append((os.path.basename(rd), blk))
        return self.rows[os.path.basename(rd)]


class FakeF:
    GROOM_BUILDER = 'stable_v1'

    def __init__(self):
        self.sources = []
        test = self

        class P26aSource:
            def __init__(self, **kw):
                test.sources.append(kw)
        self.P26aSource = P26aSource

    @staticmethod
    def prompt_key(row):
        return row['key']

    def generate(self, split, src, groom, avoid=None):
        self.avoid = avoid
        return [{'task_id': f'r3a_{split}_s{i}'} for i in range(3)], {'rows': 3}

    def generate_full(self, split, src, groom):
        return [{'task_id': f'r3a_{split}_full_000'}], {'episodes': 1}

    @staticmethod
    def jsonl(rows):
        return ''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows)


class Case(unittest.TestCase):
    def setUp(self):
        base = os.environ.get('RUNNER_TEST_TMP') or None
        self.tmp = tempfile.mkdtemp(prefix='p26b_prep_', dir=base)
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.D = os.path.join(self.tmp, 'D')
        FK.synthetic_d(self, J, self.D)
        self.draw = os.path.join(self.D, 'draw')
        self.pids = ['dev30600', 'dev30601', 'dev30602']
        people = []
        for pid in self.pids:
            rec = {'person_id': pid, 'shots': [{'ref': 'ref1', 'shot': 's1', 'view': 'front'},
                                               {'ref': 'ref2', 'shot': 's4', 'view': 'left34'}]}
            write(os.path.join(self.draw, pid, 'target.json'), json.dumps(rec).encode())
            write(os.path.join(self.draw, pid, 'state.json'), f'{{"face": "{pid}"}}'.encode())
            people.append({'person_id': pid, 'dir': pid})
        write(os.path.join(self.draw, 'manifest.json'), json.dumps({'block': BLOCK, 'people': people}).encode())
        write(os.path.join(self.draw, 'reach.json'), b'{}')
        self.renders, rows, recs = {}, {}, {}
        for name, pids in (('h1', ['dev30600', 'dev30601']), ('h2', ['dev30602'])):
            d = os.path.join(self.D, 'renders', name)
            write(os.path.join(d, 'screen_manifest.json'), name.encode())
            rows[name], recs[name] = [], []
            for pid in pids:
                shots = []
                for ref in ('ref1', 'ref2'):
                    h = write(os.path.join(d, pid, f'{ref}.png'), png(f'{pid} {ref}'))
                    shots.append({'shot': ref, 'image_sha256': h})
                    recs[name].append({'image_sha256': h, 'person_id': pid, 'shot': ref,
                                       'record': {'version': 'shot_m1_v1', 'of': f'{pid} {ref}'}})
                rows[name].append({'person_id': pid, 'shots': shots})
            self.renders[name] = d
        recs['h1'].append({'image_sha256': sha(b'pool shot'), 'person_id': 'r3a_pool_mean:identity_v21',
                           'shot': 'pool_T1_000', 'record': {'version': 'shot_m1_v1'}})    # never a released ref
        self.Rr = FakeRender(rows, recs)
        self.T, self.G, self.F = FakeT(), FakeGateMod(), FakeF()
        self.gates = {}
        for g in ('people', 'pool'):
            self.gates[g] = (os.path.join(self.D, 'screen', g, 'g14_table.jsonl'),
                             os.path.join(self.D, 'screen', g, 'g14_report.json'))
            write(self.gates[g][0], f'{g} table\n'.encode())
            write(self.gates[g][1], f'{{"{g}": "report"}}'.encode())
        self.pool = os.path.join(self.D, 'start', 'pool_mean_state.json')
        write(self.pool, POOL)
        self.eval = os.path.join(self.D, 'eval', 'r3a_eval_shot.json')
        write(self.eval, b'{"eval": 1}')
        self.tpl = os.path.join(self.D, 'metahuman', 'mh01')
        write(os.path.join(self.tpl, 'dna', 'head.dna'), b'dna bytes')
        write(os.path.join(self.tpl, 'meta.json'), b'{}')
        self.ledger = os.path.join(self.tmp, 'block_ledger.json')
        write(self.ledger, b'{"ledger": 1}')
        self.runid = os.path.join(self.tmp, 'runid')
        write(self.runid, b'never read here\n')
        self.out = os.path.join(self.D, 'stage')

    def m(self):
        return self.Rr, self.T, self.G, self.F

    def stage(self, **kw):
        a = dict(out=self.out, draw_dir=self.draw, render_dirs=[self.renders['h1'], self.renders['h2']],
                 people_gate=self.gates['people'], pool_gate=self.gates['pool'], pool_state=self.pool,
                 eval_shot=self.eval, template='mh:' + self.tpl, runid_file=self.runid, ledger_path=self.ledger,
                 m=self.m())
        a.update(kw)
        return P.stage(**a)

    def refused(self, want, **kw):
        with self.assertRaises((P.PrepError, TargetError, OSError)) as cm:
            self.stage(**kw)
        self.assertIn(want, str(cm.exception))
        self.assertFalse(os.path.lexists(kw.get('out', self.out)), 'a refused stage left its root')
        self.assertFalse(os.path.lexists(kw.get('out', self.out) + '.part'), 'a refused stage left its .part')


class TestStage(Case):
    def test_the_tree(self):
        try:
            st = self.stage()
        except P.PrepError as e:
            self.fail(f'the stage refused: {e}')
        self.assertFalse(os.path.lexists(self.out + '.part'))
        self.assertEqual(self.Rr.hooks, 1)
        self.assertEqual(st, P.load_stage(self.out))
        blk = f'blocks/{BLOCK}'
        for rel in ('manifest.json', 'reach.json', 'dev30600/target.json', 'dev30602/state.json'):
            with open(os.path.join(self.draw, rel), 'rb') as f:
                self.assertEqual(st['files'][f'{blk}/{rel}'], sha(f.read()))
        self.assertEqual(st['files']['pool/pool_mean_state.json'], POOL_SHA)
        self.assertEqual(st['files']['template/mh01/dna/head.dna'], sha(b'dna bytes'))
        self.assertEqual(st['eval_shot'], 'eval/r3a_eval_shot.json')
        self.assertEqual(st['gates']['people'], {'table': 'gates/people_table.jsonl',
                                                 'report': 'gates/people_report.json'})
        self.assertEqual([c[0] for c in self.Rr.calls], ['h1', 'h2'])
        self.assertTrue(all(c[1].endswith('stage.part/' + blk) for c in self.Rr.calls))
        refs = st['released']['dev30601']
        self.assertEqual(refs, [{'image_id': 'ref1', 'view': 'front', 'size': [768, 1024],
                                 'file': 'refs/dev30601/ref1.png', 'shot': 'ref1',
                                 'image_sha256': sha(png('dev30601 ref1'))},
                                {'image_id': 'ref2', 'view': 'left34', 'size': [768, 1024],
                                 'file': 'refs/dev30601/ref2.png', 'shot': 'ref2',
                                 'image_sha256': sha(png('dev30601 ref2'))}])
        self.assertEqual(st['files']['refs/dev30601/ref2.png'], sha(png('dev30601 ref2')))
        self.assertEqual([a[0] for a in self.T.admitted], self.pids)          # the manifest's order
        self.assertTrue(all(a[2] == 'people' for a in self.T.admitted))
        (blk_dir, tag, _l, rel), = self.T.tables
        self.assertEqual((tag, sorted(rel)), ('people', self.pids))
        self.assertEqual(st['target_table']['rel'], f'{blk}/target_table.json')
        self.assertEqual(st['files'][st['target_table']['rel']], st['target_table']['sha256'])
        self.assertEqual(self.T.ledgers, [(BLOCK, self.runid, self.ledger)])
        self.assertEqual(st['ledger'], {'path': self.ledger, 'sha256': sha(b'{"ledger": 1}')})
        self.assertEqual(st['skipped'], {'split_guard': 0, 'gate': 0})
        want = [FakeRender.shot_line({'image_sha256': sha(png(f'{pid} {ref}')), 'person_id': pid, 'shot': ref,
                                      'record': {'version': 'shot_m1_v1', 'of': f'{pid} {ref}'}})
                for pid in self.pids for ref in ('ref1', 'ref2')]           # released refs only, in release order
        with open(os.path.join(self.out, P.SHOT_REL), 'rb') as f:
            data = f.read()
        self.assertEqual(data, b''.join(want))
        self.assertEqual(st['shot_records'], {'rel': P.SHOT_REL, 'n': 6})
        self.assertEqual(st['files'][P.SHOT_REL], sha(data))
        with open(os.path.join(self.out, P.STAGE_FILE), 'rb') as f:
            self.assertNotIn(self.tmp.encode(), f.read().replace(self.ledger.encode(), b'')
                             .replace(self.renders['h1'].encode(), b'').replace(self.renders['h2'].encode(), b''))

    def test_refused_people_are_skipped_by_cause_only(self):
        self.T.refuse = {'dev30600': LedgerRefused('retired'), 'dev30602': GateRefused('no PASS')}
        st = self.stage()
        self.assertEqual(sorted(st['released']), ['dev30601'])
        self.assertEqual(st['skipped'], {'split_guard': 1, 'gate': 1})
        self.assertFalse(os.path.lexists(os.path.join(self.out, 'refs', 'dev30600')))
        with open(os.path.join(self.out, P.SHOT_REL), 'rb') as f:
            self.assertEqual([json.loads(x)['person_id'] for x in f.read().splitlines()], ['dev30601'] * 2)
        self.assertEqual(sorted(self.T.tables[0][3]), ['dev30601'])

    def test_any_other_refusal_stops(self):
        self.T.refuse = {'dev30601': TargetError('a stop marker')}
        self.refused('a stop marker')
        self.T.refuse = {p: GateRefused('x') for p in self.pids}
        self.refused('no screened person is released')

    def test_refusals(self):
        os.makedirs(self.out)
        self.assertRaises(P.PrepError, self.stage)
        os.rmdir(self.out)
        self.refused('strictly under', out=os.path.join(self.tmp, 'elsewhere'))
        J.D_MOUNT = self.draw                          # addendum 1: D: not mounted, no fallback
        self.refused('is not mounted')
        J.D_MOUNT, J.LAPTOP_DISK = FK.mount_point(self.D), self.D      # D: is the laptop's disk
        self.refused("not on D:'s device")
        J.LAPTOP_DISK = '/proc'
        bad = os.path.join(self.D, 'other_pool.json')
        write(bad, b'{"another pooled mean": 1}')
        self.refused('T-START', pool_state=bad)
        self.refused('mh:', template=self.tpl)
        self.refused('each once', render_dirs=[self.renders['h1'], self.renders['h1']])
        self.Rr.rows['h2'] = self.Rr.rows['h1']
        self.refused('two render folders')

    def test_shot_record_refusals(self):
        keep = copy.deepcopy(self.Rr.records)
        for name, edit in (
                ('missing', lambda r: r['h2'].pop()),
                ('another person', lambda r: r['h2'][0].update(person_id='dev30600')),
                ('another shot', lambda r: r['h2'][0].update(shot='ref2'))):
            with self.subTest(name):
                self.Rr.records = copy.deepcopy(keep)
                edit(self.Rr.records)
                self.refused('holds no shot record of this image')
        self.Rr.records = copy.deepcopy(keep)
        self.Rr.records['h2'].append(dict(self.Rr.records['h1'][0]))
        self.refused('shot records in two render folders')

    def test_the_staged_shot_records_read_back_through_the_runner(self):
        """The writer and f1's reader in step (coordinator 17 Nov): prep's staged shots/shot_records.jsonl, written with
        r3a_render.shot_line, pinned in a real RunConfig(mode 'r3a', shot_records=) and read by runner.episode's
        r3a_shot_records for each released person's refs, gives back each ref's full record."""
        import tempfile as TF
        import common as C
        import runner.r3a_render as RR
        RE = C.RE
        full = {}
        for rows in self.Rr.records.values():
            for r in rows:
                r['record'] = C.standin_record(len(full), of=f'{r["person_id"]} {r["shot"]}')
                full[r['image_sha256']] = r['record']
        self.Rr.shot_line = RR.shot_line                     # the writer's own line (allow_nan=False)
        st = self.stage()
        path = os.path.join(self.out, P.SHOT_REL)
        with open(path, 'rb') as f:
            pin = {'path': path, 'sha256': sha(f.read())}
        self.assertEqual(st['files'][P.SHOT_REL], pin['sha256'])
        base = TF.mkdtemp(prefix='t', dir=C.TMP_BASE)
        self.addCleanup(shutil.rmtree, base, ignore_errors=True)
        cfg = C.r3a_config('p26b-prep', 'stub', 1, C.TEST_TAG, base_dir=base, shot_records=pin)
        self.assertEqual(cfg.shot_records, pin)
        for pid, refs in st['released'].items():
            try:
                got = RE.r3a_shot_records(cfg, refs, pid)
            except ValueError as e:
                self.fail(f'the runner refused the staged file: {e}')
            self.assertEqual(got, {r['image_id']: full[r['image_sha256']] for r in refs})
        with self.assertRaisesRegex(ValueError, "another person's"):
            RE.r3a_shot_records(cfg, st['released']['dev30600'], 'dev30601')

    def test_the_shot_lines_never_repeat_a_key(self):
        rows = [{'image_sha256': sha(b'a'), 'person_id': 'dev30600', 'shot': 'ref1', 'record': {}},
                {'image_sha256': sha(b'b'), 'person_id': 'dev30600', 'shot': 'ref2', 'record': {}}]
        by_sha = {r['image_sha256']: r for r in rows}
        refs = [{'image_sha256': r['image_sha256'], 'shot': r['shot']} for r in rows]
        self.assertEqual(P.shot_lines({'dev30600': refs}, by_sha, FakeRender.shot_line),
                         [FakeRender.shot_line(r) for r in rows])
        with self.assertRaisesRegex(P.PrepError, 'would be written twice'):     # a ref listed twice: one key, two
            P.shot_lines({'dev30600': refs + refs[:1]}, by_sha, FakeRender.shot_line)

    def test_a_changed_or_missing_image_refuses(self):
        write(os.path.join(self.renders['h2'], 'dev30602', 'ref2.png'), png('changed'))
        self.refused('missing or changed')

    def test_a_draw_with_a_table_or_a_link_refuses(self):
        os.symlink(self.pool, os.path.join(self.draw, 'dev30600', 'link.json'))
        self.refused('a link')
        os.remove(os.path.join(self.draw, 'dev30600', 'link.json'))
        write(os.path.join(self.draw, 'target_table.json'), b'{}')
        self.refused('holds a target table')

    def test_load_stage_refuses_a_changed_extra_or_linked_file(self):
        self.stage()
        p = os.path.join(self.out, 'gates', 'people_table.jsonl')
        with open(p, 'ab') as f:
            f.write(b'x')
        with self.assertRaisesRegex(P.PrepError, 'changed since'):
            P.load_stage(self.out)
        shutil.rmtree(self.out)
        self.T.tables.clear()
        self.stage()
        write(os.path.join(self.out, 'extra.json'), b'{}')
        with self.assertRaisesRegex(P.PrepError, '1 unlisted'):
            P.load_stage(self.out)
        os.remove(os.path.join(self.out, 'extra.json'))
        os.symlink(self.pool, os.path.join(self.out, 'pool', 'link.json'))
        with self.assertRaisesRegex(P.PrepError, 'a link'):
            P.load_stage(self.out)


class ListsCase(Case):
    def setUp(self):
        super().setUp()
        self.stage()
        self.lists_dir = os.path.join(self.D, 'lists')
        self.pool_rec = {'meta': {'face_state_sha256': POOL_SHA, 'recipe_sha256': 'e' * 64}}

    def lists(self, **kw):
        a = dict(stage_root=self.out, out=self.lists_dir, split='dev', runid_file=self.runid,
                 ledger_path=self.ledger, m=self.m(), pool_rec=self.pool_rec)
        a.update(kw)
        return P.lists(**a)


class TestLists(ListsCase):
    def test_the_source_and_the_files(self):
        res = self.lists()
        src, = self.F.sources
        blk = os.path.join(self.out, 'blocks', BLOCK)
        self.assertEqual(src['block_dirs'], {BLOCK: blk})
        self.assertEqual(src['full_block'], BLOCK)
        self.assertIs(src['pool_rec'], self.pool_rec)
        self.assertEqual(src['gate'].tag, 'people')
        self.assertEqual({k: v.tag for k, v in src['gates'].items()}, {'person': 'people', 'pool_mean': 'pool'})
        self.assertEqual(src['tables'], {BLOCK: (os.path.join(blk, 'target_table.json'),
                                                 P.load_stage(self.out)['target_table']['sha256'])})
        self.assertEqual(src['released']['dev30600'][1]['file'], os.path.join(self.out, 'refs/dev30600/ref2.png'))
        self.assertNotIn('release_bundle', src)                          # R2g-a's seam stays None (r3a_light)
        self.assertEqual(self.T.ledgers[-1], (BLOCK, self.runid, self.ledger))
        self.assertEqual((res['small']['n'], res['full']['n']), (3, 1))
        for k, fn in (('small', P.SMALL_FILE), ('full', P.FULL_FILE)):
            with open(os.path.join(self.lists_dir, fn), 'rb') as f:
                self.assertEqual(res[k]['sha256'], sha(f.read()))
        self.assertEqual(res['pool_record'], {'face_state_sha256': POOL_SHA, 'recipe_sha256': 'e' * 64})
        self.assertEqual(res['ledger']['sha256'], sha(b'{"ledger": 1}'))
        self.assertIsNone(self.F.avoid)

    def test_refusals(self):
        off = os.path.join(self.tmp, 'lists_off_d')            # addendum 1: the per-person rows stay on D:
        with self.assertRaisesRegex(P.PrepError, 'the lists folder: '):
            self.lists(out=off)
        self.assertFalse(os.path.lexists(off))
        with self.assertRaisesRegex(P.PrepError, 'T-START'):
            self.lists(pool_rec={'meta': {'face_state_sha256': 'f' * 64, 'recipe_sha256': 'e' * 64}})
        self.assertFalse(os.path.lexists(self.lists_dir))
        os.remove(os.path.join(self.out, 'refs', 'dev30600', 'ref1.png'))
        with self.assertRaisesRegex(P.PrepError, 'lacks 1 listed'):
            self.lists()
        os.makedirs(self.lists_dir)
        with self.assertRaisesRegex(P.PrepError, 'written once'):
            self.lists()

    def test_train_avoids_the_test_prompts(self):
        av = os.path.join(self.tmp, 'test_rows.jsonl')
        write(av, b'{"key": "a"}\n{"key": "b"}\n')
        with self.assertRaisesRegex(P.PrepError, re.escape('--avoid is required (S5)')):
            self.lists(split='train')                              # S5: train lists always avoid the test rows
        self.assertFalse(os.path.lexists(self.lists_dir))
        res = self.lists(split='train', avoid_path=av)
        self.assertEqual(self.F.avoid, {'sha256': sha(b'{"key": "a"}\n{"key": "b"}\n'), 'keys': ['a', 'b']})
        self.assertEqual(res['avoid'], {'path': av, 'sha256': sha(b'{"key": "a"}\n{"key": "b"}\n'), 'n': 2})


class TestInputsTrain(ListsCase):
    def test_the_inputs_carry_the_lists_avoid_pin(self):          # S5: the plan compares the test list with it
        av = os.path.join(self.tmp, 'test_rows.jsonl')
        write(av, b'{"key": "a"}\n')
        res = self.lists(split='train', avoid_path=av)
        out = os.path.join(self.D, 'plan_inputs.json')
        inp = P.inputs(self.out, self.lists_dir, dict(TestInputs.BASE, split='train'), out, 'stable_v1')
        self.assertEqual(inp['avoid'], res['avoid'])


class TestInputs(ListsCase):
    BASE = {'arm': 250, 'dataset_run_id': 'r3a-dry-t1', 'dry_run': True, 'expected_s': {'full': 900, 'small': 60},
            'extra_pins': {}, 'keep': {'k': 1}, 'provisional': ['PREREG_R3A_SHA256'], 'root': '/r',
            'run_config': {'device': 'GPU'}, 'seed': 7, 'source': {'ledger_path': '/l', 'runid_file': '/f'},
            'split': 'dev'}

    def test_the_inputs(self):
        self.lists()
        out = os.path.join(self.D, 'plan_inputs.json')
        inp = P.inputs(self.out, self.lists_dir, dict(self.BASE), out, 'stable_v1')
        self.assertEqual(sorted(inp), sorted(R.INPUT_KEYS))
        with open(out, 'rb') as f:
            self.assertEqual(json.loads(f.read()), inp)
        st = P.load_stage(self.out)
        self.assertEqual(inp['run_config'], {'device': 'GPU', 'groom_builder': 'stable_v1',
                                             'template': 'mh:' + os.path.join(self.out, 'template', 'mh01'),
                                             'start_face': {'sha256': POOL_SHA, 'recipe_sha256': 'e' * 64},
                                             'shot_records': {'path': os.path.join(self.out, P.SHOT_REL),
                                                              'sha256': st['files'][P.SHOT_REL]}})
        self.assertEqual(inp['stage'], {'root': self.out, 'blocks': {BLOCK: f'blocks/{BLOCK}'},
                                        'pool_mean': 'pool/pool_mean_state.json'})
        self.assertEqual(inp['people_g14']['table'], {'path': os.path.join(self.out, 'gates/people_table.jsonl'),
                                                      'sha256': st['files']['gates/people_table.jsonl']})
        self.assertEqual(inp['target_table']['sha256'], st['target_table']['sha256'])
        self.assertEqual(inp['task_lists']['small']['path'], os.path.join(self.lists_dir, P.SMALL_FILE))
        self.assertEqual(inp['class_weights']['path'], R.CLASS_WEIGHTS_FILE)
        self.assertIsNone(inp['avoid'])                            # S5: lists.json's avoid pin (dev: none)
        for k in P.BASE_KEYS:
            if k != 'run_config':
                self.assertEqual(inp[k], self.BASE[k])

    def test_refusals(self):
        self.lists()
        out = os.path.join(self.D, 'plan_inputs.json')
        for base, want in ((dict(self.BASE, run_config={'template': 'mh:/x'}), 'the stage pins them'),
                           (dict(self.BASE, run_config={'shot_records': {}}), 'the stage pins them'),
                           ({k: v for k, v in self.BASE.items() if k != 'seed'}, 'the base is exactly'),
                           (dict(self.BASE, split='train'), 'another split')):
            with self.subTest(want=want), self.assertRaisesRegex(P.PrepError, want):
                P.inputs(self.out, self.lists_dir, base, out, 'stable_v1')
            self.assertFalse(os.path.lexists(out))
        with open(os.path.join(self.lists_dir, P.SMALL_FILE), 'ab') as f:
            f.write(b'{}\n')
        with self.assertRaisesRegex(P.PrepError, 'changed since lists'):
            P.inputs(self.out, self.lists_dir, dict(self.BASE), out, 'stable_v1')


# ------------------------------------------------------------------------------------------------ --pool-record (18f)
class TestPoolRecordWiring(ListsCase):
    """lists with pool_record (18f): given_pool_record's record is the start, and lists.json pins the file and the
    differing code files; without it, lists is as before (no pool_record_file)."""

    def test_the_record_and_its_pin(self):
        rec = {'meta': {'face_state_sha256': POOL_SHA, 'recipe_sha256': 'd' * 64}}
        pin = {'path': '/data/x/pool_record.json', 'sha256': 'a' * 64, 'code_differs': ['runner/r3a_faces.py']}
        with unittest.mock.patch.object(P, 'given_pool_record', return_value=(rec, pin)) as g:
            try:
                res = self.lists(pool_rec=None, pool_record=('/data/x/pool_record.json', 'a' * 64))
            except P.PrepError as e:
                self.fail(f'lists refused the given record: {e}')
        g.assert_called_once()
        self.assertEqual(g.call_args.args[:2], ('/data/x/pool_record.json', 'a' * 64))
        src, = self.F.sources
        self.assertIs(src['pool_rec'], rec)
        self.assertEqual(res['pool_record'], {'face_state_sha256': POOL_SHA, 'recipe_sha256': 'd' * 64})
        self.assertEqual(res.get('pool_record_file'), pin)
        with open(os.path.join(self.lists_dir, P.LISTS_FILE), 'rb') as f:
            self.assertEqual(json.loads(f.read()).get('pool_record_file'), pin)

    def test_without_it_nothing_changes(self):
        with unittest.mock.patch.object(P, 'given_pool_record') as g:
            res = self.lists()
        g.assert_not_called()
        self.assertNotIn('pool_record_file', res)

    def test_exclusive_with_pool_rec(self):
        with self.assertRaisesRegex(P.PrepError, 'exclusive'):
            self.lists(pool_record=('/data/x/pool_record.json', 'a' * 64))
        self.assertFalse(os.path.lexists(self.lists_dir))

    def test_the_cli_takes_both_or_neither(self):
        for extra in (['--pool-record', '/data/x'], ['--pool-record-sha256', 'a' * 64]):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                P.main(['lists', '--stage', self.out, '--split', 'dev', '--runid-file', self.runid, '--ledger',
                        self.ledger, '--out', self.lists_dir] + extra)
        self.assertFalse(os.path.lexists(self.lists_dir))


REAL_POOL_RECORD = '/data/chargen_data/agent_tmp/p26b/s2_stages/s2_start_try1_b/pool_record.json'   # S2's start
D_TMP = os.environ.get('RUNNER_TEST_TMP') or ''


@unittest.skipUnless(os.path.isfile(REAL_POOL_RECORD) and D_TMP.startswith('/data/chargen_data/'),
                     f'needs the staged pool record of the start read and a scratch folder on the data drive: '
                     f'{REAL_POOL_RECORD} must exist and $RUNNER_TEST_TMP must be a folder under /data/chargen_data/ '
                     '(the record\'s copies name HDRIs, so they stay there)')
class TestGivenPoolRecord(unittest.TestCase):
    """given_pool_record on the S2 start read's own staged record (s2-try1-b, read on 720c959's code) and on changed
    copies of it: the rebuild with the record's own code is the file byte for byte; anything else refuses."""

    @classmethod
    def setUpClass(cls):
        with open(REAL_POOL_RECORD, 'rb') as f:
            cls.raw = f.read()
        cls.sha = sha(cls.raw)
        cls.rec = json.loads(cls.raw)
        _Rr, cls.T, _G, _F = P.mods()
        cls.canon = staticmethod(J.runner_mod('r3a_g14_read').canon)

    def setUp(self):
        self.d = tempfile.mkdtemp(prefix='p26b_poolrec_', dir=D_TMP)
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)

    def copy(self, rec=None, raw=None):
        data = self.canon(rec) if raw is None else raw
        p = os.path.join(self.d, f'pool_record_{len(os.listdir(self.d))}.json')
        return p, write(p, data)

    def refuses(self, want, path, h):
        with self.assertRaises(P.PrepError) as cm:
            P.given_pool_record(path, h)
        self.assertIn(want, str(cm.exception))

    def test_the_start_reads_record(self):
        try:
            rec, pin = P.given_pool_record(REAL_POOL_RECORD, self.sha)
        except P.PrepError as e:
            self.fail(f'the start read\'s own record is refused: {e}')
        self.assertEqual(rec, self.rec)
        self.assertEqual(rec['meta']['face_state_sha256'], self.T.T_START_POOL_SHA)
        now = self.T.code_shas()
        want = sorted(p for p in self.T.CODE if self.rec['code'][p] != now[p])
        self.assertEqual(pin, {'path': REAL_POOL_RECORD, 'sha256': self.sha, 'code_differs': want})
        self.assertIn('runner/r3a_faces.py', pin['code_differs'])          # 60adc09's pin: read on other code
        self.assertTrue(set(pin['code_differs']) <= set(self.T.CODE))

    def test_the_pin_sha(self):
        self.refuses('not its pinned sha256', REAL_POOL_RECORD, 'f' * 64)
        self.refuses('64 hex', REAL_POOL_RECORD, self.sha[:63])
        self.refuses('64 hex', REAL_POOL_RECORD, self.sha.upper())

    def test_not_json(self):
        self.refuses('not JSON', *self.copy(raw=b'{not json'))

    def test_another_face(self):
        rec = copy.deepcopy(self.rec)
        rec['meta']['face_state_sha256'] = '0' * 64
        self.refuses("not the pinned start's", *self.copy(rec))
        self.refuses("not the pinned start's", *self.copy([self.rec]))

    def test_the_code_dict(self):
        for name, change in (('a file left out', lambda c: c.pop('runner/r3a_faces.py')),
                             ('an extra file', lambda c: c.update({'runner/extra.py': '0' * 64})),
                             ('a short sha', lambda c: c.update({'runner/r3a_faces.py': '0' * 63}))):
            rec = copy.deepcopy(self.rec)
            change(rec['code'])
            with self.subTest(name):
                self.refuses('one sha256 per r3a_target.CODE file', *self.copy(rec))

    def test_the_rebuild_is_the_file_byte_for_byte(self):
        now = self.T.code_shas()
        for name, change in (
                ('another code sha', lambda r: r['code'].update({'runner/r3a_gate.py': '0' * 64})),
                ('the current code', lambda r: r.update(code=dict(now))),
                ('another recipe', lambda r: r['meta'].update(recipe_sha256='0' * 64)),
                ('one shot less', lambda r: r['shots'].pop()),
                ('another env', lambda r: r.update(env={'x': 1})),
                ('an extra key', lambda r: r.update(extra=1))):
            rec = copy.deepcopy(self.rec)
            change(rec)
            with self.subTest(name):
                self.refuses('rebuilt with its own code, byte for byte', *self.copy(rec))
        self.refuses('rebuilt with its own code, byte for byte',
                     *self.copy(raw=json.dumps(self.rec, sort_keys=True).encode()))    # same JSON, other bytes


class TestExtraDraws(Case):
    """stage(..., extra_draws=[(draw2, [render3]), ...]) merges replacement draws of the same block while screening
    each render folder against its own draw manifest."""

    def add_extra_draw(self, name='draw_repl', rname='h3', pids=('dev30603',), block=BLOCK, reach=None):
        ed = os.path.join(self.D, name)
        people = []
        for pid in pids:
            rec = {'person_id': pid, 'shots': [{'ref': 'ref1', 'shot': 's1', 'view': 'front'},
                                               {'ref': 'ref2', 'shot': 's4', 'view': 'left34'}]}
            write(os.path.join(ed, pid, 'target.json'), json.dumps(rec).encode())
            write(os.path.join(ed, pid, 'state.json'), f'{{"face": "{pid}"}}'.encode())
            people.append({'person_id': pid, 'dir': pid})
        mfst = {'block': block, 'people': people}
        if reach is not None:
            mfst['reach'] = reach
        msha = write(os.path.join(ed, 'manifest.json'), json.dumps(mfst).encode())
        rd = os.path.join(self.D, 'renders', rname)
        write(os.path.join(rd, 'screen_manifest.json'), rname.encode())
        rrows, rrecs = [], []
        for pid in pids:
            shots = []
            for ref in ('ref1', 'ref2'):
                h = write(os.path.join(rd, pid, f'{ref}.png'), png(f'{pid} {ref}'))
                shots.append({'shot': ref, 'image_sha256': h})
                rrecs.append({'image_sha256': h, 'person_id': pid, 'shot': ref,
                              'record': {'version': 'shot_m1_v1', 'of': f'{pid} {ref}'}})
            rrows.append({'person_id': pid, 'shots': shots})
        self.Rr.rows[rname] = rrows
        self.Rr.records[rname] = rrecs
        return ed, rd, msha

    def test_merges_primary_and_extra_draw(self):
        # Give primary draw a reach summary too so merged reach sums n_targets.
        with open(os.path.join(self.draw, 'manifest.json'), 'rb') as f:
            pman = json.loads(f.read())
        pman['reach'] = {'n_targets': 3, 'n_flagged': 0, 'flagged_people': [], 'flagged_pairs': []}
        p_msha = write(os.path.join(self.draw, 'manifest.json'), json.dumps(pman).encode())
        ed, rd, e_msha = self.add_extra_draw(reach={'n_targets': 1, 'n_flagged': 0, 'flagged_people': [],
                                                    'flagged_pairs': []})
        st = self.stage(extra_draws=[(ed, [rd])])
        self.assertEqual(sorted(st['released']), ['dev30600', 'dev30601', 'dev30602', 'dev30603'])
        self.assertEqual(st['n_screened'], 4)
        self.assertEqual(st['shot_records']['n'], 8)
        self.assertEqual(st['source_draws'], [
            {'draw_manifest_sha256': p_msha, 'n_people': 3},
            {'draw_manifest_sha256': e_msha, 'n_people': 1},
        ])
        # Each render folder was screened against its own source draw folder.
        self.assertEqual(self.Rr.calls, [('h1', self.draw), ('h2', self.draw), ('h3', ed)])
        with open(os.path.join(self.out, 'blocks', BLOCK, 'manifest.json'), 'rb') as f:
            merged = json.loads(f.read())
        self.assertEqual([p['person_id'] for p in merged['people']], ['dev30600', 'dev30601', 'dev30602', 'dev30603'])
        self.assertEqual(merged['reach']['n_targets'], 4)
        self.assertEqual(merged['reach']['n_flagged'], 0)
        self.assertEqual(st, P.load_stage(self.out))

    def test_extra_draw_refusals(self):
        ed_blk, rd_blk, _ = self.add_extra_draw('draw_other', 'h_other', ('dev30603',), block='dev30000-dev30199')
        with self.assertRaisesRegex(P.PrepError, 'same block'):
            self.stage(extra_draws=[(ed_blk, [rd_blk])])
        ed_dup, rd_dup, _ = self.add_extra_draw('draw_dup', 'h_dup', ('dev30601',))
        with self.assertRaisesRegex(P.PrepError, 'two draw folders'):
            self.stage(extra_draws=[(ed_dup, [rd_dup])])
        ed_flag, rd_flag, _ = self.add_extra_draw('draw_flag', 'h_flag', ('dev30604',),
                                                  reach={'n_targets': 1, 'n_flagged': 1})
        with self.assertRaisesRegex(P.PrepError, 'flagged reachability'):
            self.stage(extra_draws=[(ed_flag, [rd_flag])])
        with self.assertRaisesRegex(P.PrepError, 'one or more render folders'):
            self.stage(extra_draws=[(ed_blk, [])])
        with self.assertRaisesRegex(P.PrepError, 'only once'):
            self.stage(extra_draws=[(self.draw, [rd_blk])])


if __name__ == '__main__':
    unittest.main()
