"""P26b: runner/r3a_g14_read.py, the R3a dev G14 read's inputs (stage) and its judge round (read),
against stand-ins: fake render folders and screen functions for stage; a fake box_round / keep_reader pair for read
(L1a's modules are not on main yet; nothing here reaches Vast, SSH or the network).

    TMPDIR=/var/tmp/p26b_tmp ~/venvs/chargen-model/bin/python -I -B runner/tests/m4_r3a_g14_read_test.py
"""
import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
import unittest.mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import runner.r3a_g14_read as G  # noqa: E402
import runner.r3a_render as R  # noqa: E402
import runner.r3a_target as T  # noqa: E402

PNG = b'\x89PNG\r\n\x1a\n'


def sha(b):
    return hashlib.sha256(b).hexdigest()


def png(text):
    return PNG + text.encode()


def mount_of(path):
    """The mount point a synthetic fixture lies on (it stands in for D: in d_problem)."""
    p = os.path.realpath(path)
    while not os.path.ismount(p):
        p = os.path.dirname(p)
    return p


class StageCase(unittest.TestCase):
    PEOPLE = {'h1': {'dev30600': ['s1', 's4'], 'dev30601': ['s1', 's4', 's5']}, 'h2': {'dev30602': ['s1', 's4']}}
    POOL = ['pool_T1_000', 'pool_T2_043', 'pool_T3_087']

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='g14_', dir=os.environ.get('RUNNER_TEST_TMP') or None)
        self.addCleanup(shutil.rmtree, self.tmp, True)
        for n, v in (('D_DATA', self.tmp), ('D_MOUNT', mount_of(self.tmp))):    # synthetic data: its own "D:"
            self.addCleanup(setattr, G, n, getattr(G, n))
            setattr(G, n, v)
        self.draw = os.path.join(self.tmp, 'draw')
        os.makedirs(self.draw)
        self.write(os.path.join(self.draw, 'manifest.json'), json.dumps(
            {'block': 'dev30600-dev30624', 'people': [{'person_id': p} for d in sorted(self.PEOPLE)
                                                      for p in sorted(self.PEOPLE[d])]}).encode())
        self.dirs = {}
        for d, people in self.PEOPLE.items():
            self.dirs[d] = os.path.join(self.tmp, 'renders', d)
            for pid, refs in people.items():
                for r in refs:
                    self.write(os.path.join(self.dirs[d], pid, f'{r}.png'), png(f'{pid} {r}'))
        for r in self.POOL:
            self.write(os.path.join(self.dirs['h1'], 'r3a_pool_mean', f'{r}.png'), png(f'pool {r}'))
        self.manifest('h1')
        self.manifest('h2')
        self.pool_rec = {'person_id': 'r3a_pool_mean', 'meta': {'face_state_sha256': T.T_START_POOL_SHA}}
        self.out = os.path.join(self.tmp, 'read')
        self.calls = []

    SM = {'template': 'mh:mh01', 'built': ['face', 'env', 'skin', 'eyes', 'camera'], 'tier': 'P2', 'device': 'GPU',
          'pool_mean_state_sha256': T.T_START_POOL_SHA}

    def manifest(self, d, drop=(), **kw):
        """Write folder d's screen_manifest.json in r3a_render's form: h1 the pool folder, h2 skipped onto h1."""
        sm = dict(self.SM, folder=d, renders_sha256=sha(f'{d} renders'.encode()))
        if d != 'h1':
            with open(os.path.join(self.dirs['h1'], 'screen_manifest.json'), 'rb') as f:
                h1 = f.read()
            sm['pool_from'] = {'screen_manifest_sha256': sha(h1), 'renders_sha256': json.loads(h1)['renders_sha256'],
                               'n_rows': len(self.POOL)}
        sm.update(kw)
        for k in drop:
            sm.pop(k, None)
        self.write(os.path.join(self.dirs[d], 'screen_manifest.json'), json.dumps(sm).encode())

    @staticmethod
    def write(path, data):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            f.write(data)

    def screen_people(self, d, draw):
        self.calls.append(('people', os.path.basename(d), draw))
        name = os.path.basename(d)
        return [{'person_id': pid, 'population': 'r3a',
                 'shots': [{'shot': r, 'image_sha256': sha(png(f'{pid} {r}'))} for r in refs]}
                for pid, refs in sorted(self.PEOPLE[name].items(), reverse=True)]

    def screen_pool(self, d, rec):
        self.calls.append(('pool', os.path.basename(d), rec.get('person_id')))
        return {'person_id': 'r3a_pool_mean', 'population': 'r3a_pool_mean',
                'shots': [{'shot': r, 'image_sha256': sha(png(f'pool {r}'))} for r in self.POOL]}

    def stage(self, **kw):
        args = dict(draw_dir=self.draw, render_dirs=[self.dirs['h1'], self.dirs['h2']], pool_dir=self.dirs['h1'],
                    out=self.out, run_id='g14-r3a-dev-a1', read_id='dev-g14', pool_rec=self.pool_rec,
                    screen_people=self.screen_people, screen_pool=self.screen_pool)
        args.update(kw)
        return G.stage(**args)


class TestStage(StageCase):
    def test_the_inputs(self):
        sm = self.stage()
        self.assertEqual((sm['n_people'], sm['n_people_shots'], sm['n_pool_shots'], sm['n_images']), (3, 7, 3, 10))
        with open(os.path.join(self.out, 'people_r3a.json')) as f:
            rows = json.load(f)
        self.assertEqual([r['person_id'] for r in rows], ['dev30600', 'dev30601', 'dev30602'])   # the draw's order
        with open(os.path.join(self.out, 'people_pool.json')) as f:
            self.assertEqual([r['person_id'] for r in json.load(f)], ['r3a_pool_mean'])
        with open(os.path.join(self.out, 'pool_record.json')) as f:
            self.assertEqual(json.load(f), self.pool_rec)
        spec, sm2 = G.load_spec(os.path.join(self.out, 'read_spec.json'))
        self.assertEqual(sm2, sm)
        self.assertEqual((spec['run_id'], spec['read_id'], spec['out_name'], spec['attempt']),
                         ('g14-r3a-dev-a1', 'dev-g14', G.OUT_NAME, 1))
        names = sorted(os.listdir(os.path.join(self.out, 'stage')))
        self.assertEqual(names, sorted(spec['images']))
        for n, h in spec['images'].items():
            self.assertEqual(n, f'{h}.png')                          # ruled (A): the name says the format
            with open(os.path.join(self.out, 'stage', n), 'rb') as f:
                data = f.read()
            self.assertEqual(sha(data), h)
            self.assertTrue(data.startswith(PNG))
        want = {sha(png(f'{p} {r}')) for d in self.PEOPLE.values() for p, refs in d.items() for r in refs}
        want |= {sha(png(f'pool {r}')) for r in self.POOL}
        self.assertEqual(set(spec['images'].values()), want)
        self.assertEqual(sorted(x['people'] for x in sm['render_folders']),
                         [['dev30600', 'dev30601'], ['dev30602']])
        self.assertEqual([x['pool'] for x in sm['render_folders']], [True, False])
        self.assertIn(('pool', 'h1', 'r3a_pool_mean'), self.calls)

    def refused(self, want, **kw):
        with self.assertRaises(Exception) as cm:
            self.stage(**kw)
        self.assertIsInstance(cm.exception, G.G14Error, f'not refused but raised: {cm.exception!r}'[:300])
        self.assertIn(want, str(cm.exception))
        self.assertFalse(os.path.lexists(kw.get('out', self.out)), 'a refused stage wrote OUT')

    def test_the_folders_are_one_reads(self):
        """SHOULD 1 (v2 review): a GPU pool folder with a CPU people folder, or any other SAME field apart, or a
        pool_from that is not the pool folder, refuses."""
        for k in G.SAME:
            with self.subTest(k=k):
                self.manifest('h2', **{k: 'another'})
                self.refused(f'{k} differ from the pool folder')
        self.manifest('h2', device='CPU')
        self.refused('device differ from the pool folder')
        self.manifest('h2', pool_from={'screen_manifest_sha256': sha(b'x'), 'renders_sha256': sha(b'h1 renders')})
        self.refused('pool_from is not the pool folder')
        self.manifest('h2', pool_from={'screen_manifest_sha256': 'x'})
        self.refused('pool_from is not the pool folder')
        self.manifest('h2', drop=('pool_from',))
        self.refused('pool_from is not the pool folder')
        self.manifest('h2')
        with open(os.path.join(self.dirs['h1'], 'screen_manifest.json'), 'rb') as f:
            h1 = f.read()
        self.manifest('h1', renders_sha256=sha(b'other renders'))  # h2's pool_from no longer names h1's renders
        self.refused('pool_from is not the pool folder')
        self.write(os.path.join(self.dirs['h1'], 'screen_manifest.json'), h1)
        self.manifest('h1', pool_from={'screen_manifest_sha256': sha(b'y'), 'renders_sha256': sha(b'z')})
        self.refused('skipped the pooled mean itself')
        for k in G.SAME:
            with self.subTest(drop=k):
                self.manifest('h1', drop=(k,))
                self.refused('lacks one of')
        self.write(os.path.join(self.dirs['h1'], 'screen_manifest.json'), h1)
        os.remove(os.path.join(self.dirs['h2'], 'screen_manifest.json'))
        self.refused('no readable screen_manifest.json')
        self.manifest('h2')
        self.stage()

    def test_out_is_made_on_d_only(self):
        """SHOULD 2 (v2 review): d_problem runs again before the first write; OUT is made by os.mkdir (its parent
        exists) and must then be a folder on D:'s device; a device other than D:'s refuses (the fixture's "D:" is
        its own mount, so another mount stands in for the wrong device)."""
        here = os.stat(self.tmp).st_dev
        other = next((m for m in ('/proc', '/sys', '/dev', '/run') if os.path.ismount(m)
                      and os.stat(m).st_dev != here), None)
        if other is None:
            self.skipTest('no mount point on another device')
        G.D_MOUNT = other
        self.refused('OUT is not on D:\'s device')
        with unittest.mock.patch.object(G, 'd_problem', return_value=None):
            self.refused('OUT is not a folder on D:\'s device')
        G.D_MOUNT = mount_of(self.tmp)
        with unittest.mock.patch.object(G, 'd_problem', side_effect=[None, 'the second check refuses']) as m:
            self.refused('the second check refuses')
        self.assertEqual(m.call_count, 2)
        self.refused('its parent folder must exist', out=os.path.join(self.tmp, 'no_parent', 'read'))
        self.assertFalse(os.path.lexists(os.path.join(self.tmp, 'no_parent')))
        real = os.path.join(self.tmp, 'real_out')
        os.symlink(real, self.out)                                 # a dangling link at OUT: never followed
        self.addCleanup(lambda: os.path.lexists(self.out) and os.remove(self.out))
        with self.assertRaises(G.G14Error):
            self.stage()
        self.assertFalse(os.path.lexists(real))

    def test_refusals(self):
        self.refused('outside the repository', out=os.path.join(ROOT, 'g14_out_never'))
        self.refused('strictly under', out=os.path.join(os.path.dirname(self.tmp), 'g14_out_never'))
        G.D_MOUNT = self.draw                                     # not a mount point: D: absent, no fallback
        self.refused('is not mounted')
        G.D_MOUNT = mount_of(self.tmp)
        self.refused('plain names', run_id='a b')
        self.refused('plain names', read_id='../x')
        self.refused('each render folder once', render_dirs=[self.dirs['h1'], self.dirs['h1']])
        self.refused('each render folder once', render_dirs=[])
        self.refused('the pool folder is one of', pool_dir=self.draw)          # a folder, but not a render folder
        self.refused('2 of the draw\'s 3 people', render_dirs=[self.dirs['h1']])
        self.refused('not T-START', pool_rec={'meta': {'face_state_sha256': sha(b'x')}})
        twice = dict(self.PEOPLE, h2=dict(self.PEOPLE['h2'], dev30600=['s1']))
        with unittest.mock.patch.object(type(self), 'PEOPLE', twice):
            self.refused('two render folders')
        extra = dict(self.PEOPLE, h2=dict(self.PEOPLE['h2'], dev30699=['s1']))
        with unittest.mock.patch.object(type(self), 'PEOPLE', extra):
            self.refused('or others')

        def raises(exc):
            def f(*a):
                raise exc('a refusal from the screen input')
            return f
        self.refused('a refusal from the screen input', screen_people=raises(R.RenderError))
        self.refused('a refusal from the screen input', screen_pool=raises(T.TargetError))
        p = os.path.join(self.dirs['h2'], 'dev30602', 's4.png')
        self.write(p, png('another render'))
        self.refused('not the PNG of its sha256')
        self.write(p, png('dev30602 s4'))
        same = png('dev30602 s1')                                   # two shots with one sha256

        def dup(d, draw):
            rows = self.screen_people(d, draw)
            for r in rows:
                for s in r['shots']:
                    if r['person_id'] == 'dev30602':
                        s['image_sha256'] = sha(same)
            return rows
        self.refused('listed once', screen_people=dup)
        os.makedirs(self.out)
        self.addCleanup(shutil.rmtree, self.out, True)
        with self.assertRaises(G.G14Error) as cm:
            self.stage()
        self.assertIn('written once', str(cm.exception))

    def test_a_plain_os_error_is_a_refusal(self):
        """NIT 5: the CLI prints 'refused: ...' for a plain OSError in stage (here: no draw manifest)."""
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            try:
                rc = G.main(['stage', '--draw', os.path.join(self.tmp, 'no_draw'), '--renders', self.dirs['h1'],
                             self.dirs['h2'], '--pool-folder', self.dirs['h1'], '--out', self.out, '--run-id',
                             'g14-x', '--read-id', 'dev-g14'])
            except Exception as e:                                 # noqa: BLE001 - the NIT: never a traceback
                self.fail(f'stage raised {e!r}, not a refusal')
        self.assertEqual(rc, 2)
        self.assertTrue(err.getvalue().startswith('refused: FileNotFoundError'), err.getvalue()[:200])
        self.assertNotIn('Traceback', err.getvalue())
        self.assertFalse(os.path.lexists(self.out))

    def test_a_non_png_file_is_refused(self):
        bad = b'GIF89a not a png'
        p = os.path.join(self.dirs['h2'], 'dev30602', 's4.png')
        self.write(p, bad)

        def people(d, draw):
            rows = self.screen_people(d, draw)
            for r in rows:
                for s in r['shots']:
                    if (r['person_id'], s['shot']) == ('dev30602', 's4'):
                        s['image_sha256'] = sha(bad)
            return rows
        self.refused('not the PNG', screen_people=people)

    def test_a_link_is_not_followed(self):
        p = os.path.join(self.dirs['h2'], 'dev30602', 's4.png')
        real = os.path.join(self.tmp, 'elsewhere.png')
        os.replace(p, real)
        os.symlink(real, p)
        with self.assertRaises(OSError):
            self.stage()

    def test_r1_no_label_open_in_stage(self):
        lab = os.path.join(self.tmp, 'presets_meta.json')          # never written: the hook raises before the open

        def peeks(d, draw):
            try:
                with open(lab, 'rb') as f:
                    f.read()
            except FileNotFoundError:
                self.fail('stage let a label open through (no R-1 hook)')
            return self.screen_people(d, draw)
        with self.assertRaises(PermissionError):
            self.stage(screen_people=peeks)
        self.assertFalse(os.path.lexists(self.out))

    def load_refused(self, want):
        with self.assertRaises(Exception) as cm:
            G.load_spec(os.path.join(self.out, 'read_spec.json'))
        self.assertIsInstance(cm.exception, G.G14Error)
        self.assertIn(want, str(cm.exception))

    def test_load_spec_refuses_another_stage_dir_or_count(self):
        self.stage()
        p, mp = os.path.join(self.out, 'read_spec.json'), os.path.join(self.out, 'stage_manifest.json')
        with open(p, 'rb') as f:
            keep = f.read()
        self.write(p, json.dumps(dict(json.loads(keep), stage_dir=os.path.join(self.tmp, 'stage'))).encode())
        self.load_refused('OUT/stage next to it')
        self.write(p, keep)
        with open(mp, 'rb') as f:
            mkeep = f.read()
        sm = json.loads(mkeep)
        self.write(mp, json.dumps(dict(sm, n_images=sm['n_images'] + 1)).encode())
        self.load_refused('does not hold the stage manifest\'s images')
        self.write(mp, mkeep)
        G.load_spec(p)

    def test_load_spec_refuses_a_changed_file(self):
        self.stage()
        for n in G.FILES:
            p = os.path.join(self.out, n)
            with open(p, 'rb') as f:
                keep = f.read()
            with open(p, 'wb') as f:
                f.write(keep + b' ')
            with self.subTest(n=n), self.assertRaises(G.G14Error):
                G.load_spec(os.path.join(self.out, 'read_spec.json'))
            with open(p, 'wb') as f:
                f.write(keep)
        G.load_spec(os.path.join(self.out, 'read_spec.json'))


# ------------------------------------------------------------------------------------------------ read
class TestPeopleOnly(StageCase):
    """S2: a read of people only (pool_dir None, PEOPLE_STAGE_VERSION): every folder skipped the pooled mean
    onto one pool folder (one pool_from), no pooled mean is staged and nothing is checked against T-START."""
    PF = {'screen_manifest_sha256': sha(b'the S1 folder'), 'renders_sha256': sha(b'its renders'), 'n_rows': 32}

    def setUp(self):
        super().setUp()
        for d in ('h1', 'h2'):
            self.manifest(d, pool_from=dict(self.PF), pool_mean_state_sha256='d' * 64)   # not T-START's: unchecked

    def people_only(self, **kw):
        return self.stage(pool_dir=None, pool_rec=None, screen_pool=self.no_pool, **kw)

    def no_pool(self, d, rec):
        raise AssertionError('a people-only stage screened a pooled mean')

    def test_the_inputs(self):
        sm = self.people_only()
        self.assertEqual((sm['version'], sm['n_people'], sm['n_people_shots'], sm['n_pool_shots'], sm['n_images'],
                          sm['pool_face_sha256']), (G.PEOPLE_STAGE_VERSION, 3, 7, 0, 7, None))
        self.assertEqual(sorted(sm['files']), ['people_r3a.json', 'read_spec.json'])
        self.assertEqual(sorted(os.listdir(self.out)), ['people_r3a.json', 'read_spec.json', 'stage',
                                                         'stage_manifest.json'])
        self.assertEqual([x['pool'] for x in sm['render_folders']], [False, False])
        spec, sm2 = G.load_spec(os.path.join(self.out, 'read_spec.json'))
        self.assertEqual((sm2, G.STAGE_KINDS[sm2['version']]), (sm, ('r3a',)))
        want = {sha(png(f'{p} {r}')) for d in self.PEOPLE.values() for p, refs in d.items() for r in refs}
        self.assertEqual(set(spec['images'].values()), want)
        self.assertFalse([c for c in self.calls if c[0] == 'pool'])

    def refused(self, want, **kw):
        with self.assertRaises(Exception) as cm:
            self.people_only(**kw)
        self.assertIsInstance(cm.exception, G.G14Error, f'not refused but raised: {cm.exception!r}'[:300])
        self.assertIn(want, str(cm.exception))
        self.assertFalse(os.path.lexists(self.out), 'a refused stage wrote OUT')

    def test_the_folders_are_one_reads(self):
        self.manifest('h2', pool_from=dict(self.PF, n_rows=31), pool_mean_state_sha256='d' * 64)
        self.refused('onto one pool folder (pool_from)')
        self.manifest('h2', drop=('pool_from',), pool_mean_state_sha256='d' * 64)
        self.refused('onto one pool folder (pool_from)')
        self.manifest('h2', pool_from=dict(self.PF), pool_mean_state_sha256='d' * 64, device='CPU')
        self.refused('the render folders differ in one of')
        self.manifest('h2', pool_from=dict(self.PF), drop=('tier',), pool_mean_state_sha256='d' * 64)
        self.refused("a render folder's manifest lacks one of")
        self.manifest('h2', pool_from=dict(self.PF), pool_mean_state_sha256='d' * 64)
        self.assertEqual(self.people_only()['n_images'], 7)


class TestSubset(TestPeopleOnly):
    """S2 plan (b), 18 Nov: a people-only stage of a subset of the draw's listed people (subset_of). The subset is
    distinct listed ids ranked by a ranking of this draw at its sha256; the stage manifest records the subset, its
    ranking's sha256 and its prior stages; stages share no person, and the final one completes an exact cover."""

    def setUp(self):
        super().setUp()
        self.ledger = os.path.join(self.tmp, 'block_ledger.json')        # the 18d fix: the final cover's ledger
        self.write(self.ledger, json.dumps({'version': 1, 'about': 'g14 subset test ledger', 'uses': [],
                                            'exclusions': [], 'blocks': [
                                                {'block': 'dev30600-dev30624', 'split': 'dev', 'lo': 30600, 'hi': 30624,
                                                 'kind': 'r3a_dev', 'use_n': 3, 'assigned_to': 'R3a',
                                                 'note': 'test fixture, not a ledger entry'}]}).encode())
        self.SG = T.dep('split_guard')
        self.mfst_sha = sha(open(os.path.join(self.draw, 'manifest.json'), 'rb').read())
        self.rank = os.path.join(self.tmp, 'rank.json')
        self.write(self.rank, self.rank_doc())
        self.rank_sha = sha(open(self.rank, 'rb').read())

    def rank_doc(self, **kw):
        doc = {'version': 'r3a_s2_start_rank_v1', 'draw_manifest_sha256': self.mfst_sha, 'gate': None,
               'people': [{'person_id': p, 'distance': float(i)}
                          for i, p in enumerate(['dev30602', 'dev30600', 'dev30601'])]}
        doc.update(kw)
        return (json.dumps(doc, sort_keys=True) + '\n').encode()

    def led(self):
        return (self.ledger, sha(open(self.ledger, 'rb').read()))

    def sub(self, people, prior=(), final=False, rank=None, ledger=True):
        out = {'people': list(people), 'rank': rank or (self.rank, self.rank_sha), 'prior': list(prior),
               'final': final}
        if final and ledger:
            out['ledger'] = self.led()
        return out

    def staged(self, name, folders, people, prior=(), final=False):
        out = os.path.join(self.tmp, name)
        try:
            sm = self.people_only(render_dirs=[self.dirs[d] for d in folders], out=out,
                                  subset=self.sub(people, [os.path.join(self.tmp, p) for p in prior], final))
        except G.G14Error as e:                                  # a refusal of a good subset is a test failure
            self.fail(f'refused: {e}')
        return out, sm

    def test_two_subsets_cover_the_draw(self):
        o1, sm1 = self.staged('near', ['h2'], ['dev30602'])
        self.assertEqual((sm1['n_people'], sm1['n_images'], sm1['version']), (1, 2, G.PEOPLE_STAGE_VERSION))
        self.assertEqual(sm1['subset'], {'people': ['dev30602'], 'rank_sha256': self.rank_sha,
                                         'rank_version': 'r3a_s2_start_rank_v1', 'prior': [], 'final': False,
                                         'n_covered': 1, 'n_listed': 3})
        spec, _sm = G.load_spec(os.path.join(o1, 'read_spec.json'))
        self.assertEqual(sorted(spec['images'].values()), sorted(sha(png(f'dev30602 {r}')) for r in ('s1', 's4')))
        o2, sm2 = self.staged('rest', ['h1'], ['dev30600', 'dev30601'], prior=['near'], final=True)
        self.assertEqual((sm2['n_people'], sm2['subset']['final'], sm2['subset']['n_covered'],
                          sm2['subset']['n_admitted'], sm2['subset']['n_replaced'], sm2['subset']['ledger_sha256']),
                         (2, True, 3, 3, 0, self.led()[1]))
        self.assertEqual(sm2['subset']['prior'], [{'path': os.path.realpath(o1), 'n_people': 1,
                                                   'stage_manifest_sha256': sha(open(os.path.join(
                                                       o1, 'stage_manifest.json'), 'rb').read())}])
        self.assertNotIn('subset', self.people_only())                          # a whole-draw stage has none

    def subset_refused(self, want, folders, subset):
        with self.assertRaises(Exception) as cm:
            self.people_only(render_dirs=[self.dirs[d] for d in folders], subset=subset)
        self.assertIsInstance(cm.exception, G.G14Error, f'not refused but raised: {cm.exception!r}'[:300])
        self.assertIn(want, str(cm.exception))
        self.assertFalse(os.path.lexists(self.out), 'a refused stage wrote OUT')

    def test_subset_refusals(self):
        h1 = ['dev30600', 'dev30601']
        self.subset_refused('distinct person ids', ['h1'], self.sub(['dev30600', 'dev30601', 'dev30600']))
        self.subset_refused('distinct person ids', ['h1'], self.sub([]))
        self.subset_refused('not the draw\'s listed people', ['h1'], self.sub(h1 + ['dev30699']))
        self.subset_refused('hold 2 of the subset\'s 1 people', ['h1'], self.sub(['dev30600']))
        self.subset_refused('hold 2 of the subset\'s 3 people', ['h1'], self.sub(h1 + ['dev30602']))
        self.subset_refused('not at its sha256', ['h1'], self.sub(h1, rank=(self.rank, '0' * 64)))
        self.subset_refused('cannot be read', ['h1'], self.sub(h1, rank=(self.rank + '.none', self.rank_sha)))
        self.subset_refused('is (path, sha256)', ['h1'], self.sub(h1, rank=(self.rank, 'x')))
        self.subset_refused('{people, rank, prior, final[, ledger]}', ['h1'], dict(self.sub(h1), extra=1))
        self.subset_refused('final is true or false', ['h1'], self.sub(h1, final=1))
        for name, data in (('other_draw', self.rank_doc(draw_manifest_sha256='0' * 64)),
                           ('short', self.rank_doc(people=[{'person_id': 'dev30600'}])),
                           ('twice', self.rank_doc(people=[{'person_id': 'dev30600'}, {'person_id': 'dev30600'},
                                                           {'person_id': 'dev30601'}])),
                           ('not_json', b'{')):
            path = os.path.join(self.tmp, f'rank_{name}.json')
            self.write(path, data)
            want = 'does not rank every subset person' if name == 'short' else 'not a ranking of this draw'
            self.subset_refused(want, ['h1'], self.sub(h1, rank=(path, sha(data))))
        with self.assertRaises(G.G14Error) as cm:
            self.stage(subset=self.sub(h1 + ['dev30602']))                  # a stage with the pooled mean
        self.assertIn('a subset stage is a people-only stage', str(cm.exception))

    def test_the_cover_is_exact(self):
        self.subset_refused('it needs the ledger at its sha256', ['h1'], self.sub(['dev30600', 'dev30601'], final=True,
                                                                                  ledger=False))
        self.subset_refused('cover 2 of the 3 people the ledger admits now', ['h1'],
                            self.sub(['dev30600', 'dev30601'], final=True))
        self.subset_refused('the ledger is not at its sha256', ['h1'],
                            dict(self.sub(['dev30600', 'dev30601'], final=True), ledger=(self.ledger, '0' * 64)))
        o1, _sm = self.staged('near', ['h2'], ['dev30602'])
        self.subset_refused('each prior subset stage once', ['h1'], self.sub(['dev30600', 'dev30601'], [o1, o1]))
        self.subset_refused('a person is in two subset stages', ['h2'], self.sub(['dev30602'], [o1]))
        o3 = os.path.join(self.tmp, 'whole')
        self.people_only(out=o3)                                                # a whole-draw stage is no prior
        self.subset_refused('not a people-only subset stage of this draw on the same ranking', ['h1'],
                            self.sub(['dev30600', 'dev30601'], [o3]))
        other = os.path.join(self.tmp, 'rank_b.json')
        self.write(other, self.rank_doc(gate={'x': 1}))
        self.subset_refused('on the same ranking', ['h1'], self.sub(['dev30600', 'dev30601'], [o1],
                                                                    rank=(other, sha(open(other, 'rb').read()))))
        self.subset_refused('has no stage manifest', ['h1'], self.sub(['dev30600', 'dev30601'],
                                                                     [os.path.join(self.tmp, 'renders')]))
        o2, sm2 = self.staged('rest', ['h1'], ['dev30600', 'dev30601'], prior=['near'], final=True)
        self.subset_refused('(and not a final one)', ['h2'], self.sub(['dev30602'], [o2]))      # after the final
        self.assertEqual(sm2['subset']['n_covered'], 3)

    def test_the_cli(self):
        ids = os.path.join(self.tmp, 'ids.txt')
        self.write(ids, b'dev30602\n\n')
        argv = ['stage', '--draw', self.draw, '--renders', self.dirs['h2'], '--people-only', '--out', self.out,
                '--run-id', 'g14-r3a-dev-a1', '--read-id', 'dev-g14']
        with unittest.mock.patch.object(G, 'stage', side_effect=lambda *a, **kw: self.calls.append(kw) or
                                        {'n_people': 1, 'n_people_shots': 2, 'n_pool_shots': 0, 'n_images': 2,
                                         'blocked_label_opens': 0}), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(G.main(argv + ['--subset', ids, '--subset-rank', self.rank, '--subset-rank-sha256',
                                            self.rank_sha, '--final']), 0)
            self.assertEqual(self.calls.pop()['subset'], {'people': ['dev30602'], 'rank': (self.rank, self.rank_sha),
                                                          'prior': [], 'final': True})
            self.assertEqual(G.main(argv), 0)
            self.assertIsNone(self.calls.pop()['subset'])
            for extra in (['--subset', ids], ['--final'], ['--subset-rank', self.rank]):
                self.assertEqual(G.main(argv + extra), 2, extra)
            self.assertEqual(G.main([a for a in argv if a != '--people-only'] + ['--pool-folder', self.dirs['h2'],
                                     '--subset', ids, '--subset-rank', self.rank, '--subset-rank-sha256',
                                     self.rank_sha]), 2)
        self.assertEqual(self.calls, [])
        self.assertIn('--subset needs --people-only', err.getvalue())


class TestReplacement(TestSubset):
    """The 18d fix ("Swap failures, go on"): a replacement stage stages a draw of exactly split_guard's
    replacements (at the ledger's sha256) of the FAIL people of prior stages' real passes, and records the map refused
    -> replacement; the final cover counts a replaced person through its replacement's stage, and a refused person only
    through the stage that failed it. Here: stage 'rest' (dev30600, dev30601) reads dev30600 FAIL; the guard gives
    dev30603; the replacement stage reads dev30603; the final stage 'near' (dev30602) completes the cover."""
    BLOCK = 'dev30600-dev30624'
    # TestSubset's and TestPeopleOnly's own tests run there, not again on this fixture
    test_the_inputs = test_the_folders_are_one_reads = test_two_subsets_cover_the_draw = None
    test_subset_refusals = test_the_cover_is_exact = test_the_cli = None

    def setUp(self):
        super().setUp()
        self.rest, _sm = self.staged('rest', ['h1'], ['dev30600', 'dev30601'])
        self.table, self.report = self.pass_files('rest', {'dev30600': 'FAIL', 'dev30601': 'PASS'})
        self.assertEqual(self.SG.refuse('dev30600', 'adult_screen', 'G14 test pass', ledger_path=self.ledger),
                         'dev30603')
        self.repl_draw = os.path.join(self.tmp, 'repl_draw')
        self.repl_render = os.path.join(self.tmp, 'renders', 'h3')
        for r in ('s1', 's4'):
            self.write(os.path.join(self.repl_render, 'dev30603', f'{r}.png'), png(f'dev30603 {r}'))
        self.write(os.path.join(self.repl_render, 'screen_manifest.json'),
                   json.dumps(dict(self.SM, folder='h3', renders_sha256=sha(b'h3 renders'), pool_from=dict(self.PF),
                                   pool_mean_state_sha256='d' * 64)).encode())
        self.PEOPLE = dict(self.PEOPLE, h3={'dev30603': ['s1', 's4']})

    def pass_files(self, name, verdicts, report=None):
        raw = ''.join(json.dumps({'person_id': p, 'verdict': v, 'population': 'r3a', 'block': self.BLOCK},
                                 sort_keys=True) + '\n' for p, v in sorted(verdicts.items())).encode()
        t = os.path.join(self.tmp, f'{name}_table.jsonl')
        self.write(t, raw)
        rep = {'dry_run': False, 'table_sha256': sha(raw), 'go': True}
        rep.update(report or {})
        rb = json.dumps(rep).encode()
        r = os.path.join(self.tmp, f'{name}_report.json')
        self.write(r, rb)
        return (t, sha(raw)), (r, sha(rb))

    def priors(self, stage=None, table=None, report=None):
        return [{'stage': stage or self.rest, 'table': table or self.table, 'report': report or self.report}]

    def write_draw(self, people, rec=None):
        if os.path.lexists(self.repl_draw):
            shutil.rmtree(self.repl_draw)
        self.write(os.path.join(self.repl_draw, 'manifest.json'),
                   json.dumps({'block': self.BLOCK, 'people': [{'person_id': p} for p in people]}).encode())
        rec = rec if rec is not None else G.replacements_of(self.priors(), self.led(), self.BLOCK)
        self.write(os.path.join(self.repl_draw, G.REPLACEMENTS_FILE), G.canon(rec))

    def repl_stage(self, name='repl', replacing=None):
        out = os.path.join(self.tmp, name)
        return out, self.people_only(draw_dir=self.repl_draw, render_dirs=[self.repl_render], out=out,
                                     replacing=replacing or {'priors': self.priors(), 'ledger': self.led()})

    def test_the_record(self):
        rec = G.replacements_of(self.priors(), self.led(), self.BLOCK)
        sm = sha(open(os.path.join(self.rest, 'stage_manifest.json'), 'rb').read())
        self.assertEqual(rec, {'block': self.BLOCK, 'people': ['dev30603'], 'ledger_sha256': self.led()[1],
                               'map': {'dev30600': {'replacement': 'dev30603', 'stage': os.path.realpath(self.rest),
                                                    'stage_manifest_sha256': sm}},
                               'priors': [{'stage': os.path.realpath(self.rest), 'stage_manifest_sha256': sm,
                                           'table_sha256': self.table[1], 'report_sha256': self.report[1],
                                           'n_people': 2}]})

    def record_refused(self, want, priors, ledger=None, block=None):
        with self.assertRaises(Exception) as cm:
            G.replacements_of(priors, ledger or self.led(), block or self.BLOCK)
        self.assertIsInstance(cm.exception, G.G14Error, f'not refused but raised: {cm.exception!r}'[:300])
        self.assertIn(want, str(cm.exception))

    def test_record_refusals(self):
        self.record_refused('not a real pass of its table', self.priors(report=self.pass_files('a', {
            'dev30600': 'FAIL', 'dev30601': 'PASS'}, {'dry_run': True})[1]))
        self.record_refused('not a real pass of its table', self.priors(report=self.pass_files('b', {
            'dev30600': 'FAIL', 'dev30601': 'PASS'}, {'table_sha256': '0' * 64})[1]))
        t, r = self.pass_files('c', {'dev30600': 'FAIL'})
        self.record_refused('has no single row in its table', self.priors(table=t, report=r))
        self.record_refused('not at its sha256', self.priors(table=(self.table[0], '0' * 64)))
        self.record_refused('the ledger is not at its sha256', self.priors(), ledger=(self.ledger, '0' * 64))
        self.record_refused('not dev30000-dev30199', self.priors(), block='dev30000-dev30199')
        self.record_refused('each prior stage once', self.priors() + self.priors())
        t, r = self.pass_files('d', {'dev30600': 'FAIL', 'dev30601': 'FAIL'})      # dev30601 was never refused
        self.record_refused('dev30601: the ledger names no replacement', self.priors(table=t, report=r))
        t, r = self.pass_files('e', {'dev30600': 'PASS', 'dev30601': 'PASS'})
        self.record_refused('nothing to replace', self.priors(table=t, report=r))
        self.record_refused('has no stage manifest', self.priors(stage=os.path.join(self.tmp, 'renders', 'h1')))
        other = os.path.join(self.tmp, 'other_stage')
        self.write(os.path.join(other, 'stage_manifest.json'), json.dumps({'version': G.STAGE_VERSION}).encode())
        self.record_refused('is not a people-only stage', self.priors(stage=other))
        read = os.path.join(self.tmp, 'read_stage')                    # dev30603 was read already in another stage
        self.write(os.path.join(read, 'stage_manifest.json'), json.dumps(
            {'version': G.PEOPLE_STAGE_VERSION, 'block': self.BLOCK,
             'render_folders': [{'people': ['dev30603']}]}).encode())
        t, r = self.pass_files('f', {'dev30603': 'PASS'})
        self.record_refused('a replacement is not admitted now, or was read in a prior stage',
                            self.priors() + [{'stage': read, 'table': t, 'report': r}])

    def test_the_replacement_stage(self):
        self.write_draw(['dev30603'])
        out, sm = self.repl_stage()
        self.assertEqual((sm['n_people'], sm['replacement']['people'], sorted(sm['replacement']['map'])),
                         (1, ['dev30603'], ['dev30600']))
        self.assertEqual(sm['replacement']['draw_record_sha256'],
                         sha(open(os.path.join(self.repl_draw, G.REPLACEMENTS_FILE), 'rb').read()))
        self.assertNotIn('subset', sm)
        # the final stage: every admitted person once, dev30600 through the stage that failed it
        o, smf = self.staged('near', ['h2'], ['dev30602'], prior=['rest', 'repl'], final=True)
        self.assertEqual({k: smf['subset'][k] for k in ('n_covered', 'n_admitted', 'n_replaced', 'final')},
                         {'n_covered': 3, 'n_admitted': 3, 'n_replaced': 1, 'final': True})
        self.assertEqual([p.get('replacement', False) for p in smf['subset']['prior']], [False, True])

    def test_replacement_stage_refusals(self):
        def refused(want, **kw):
            out = os.path.join(self.tmp, 'repl_x')
            with self.assertRaises(Exception) as cm:
                self.people_only(draw_dir=self.repl_draw, render_dirs=[self.repl_render], out=out, **kw)
            self.assertIsInstance(cm.exception, G.G14Error, f'not refused but raised: {cm.exception!r}'[:300])
            self.assertIn(want, str(cm.exception))
            self.assertFalse(os.path.lexists(out))
        good = {'priors': self.priors(), 'ledger': self.led()}
        self.write_draw(['dev30604'])                                         # not the guard's replacement
        refused('does not hold exactly the replacements', replacing=good)
        self.write_draw(['dev30603'], rec={'forged': True})
        refused('replacement record is not the one at these priors', replacing=good)
        self.write_draw(['dev30603'])
        os.remove(os.path.join(self.repl_draw, G.REPLACEMENTS_FILE))
        refused('has no replacement record', replacing=good)
        self.write_draw(['dev30603'])
        refused('a replacement stage is {priors, ledger}', replacing={'priors': self.priors()})
        refused('of its whole replacement draw (no subset)', replacing=good, subset=self.sub(['dev30603']))

    def test_the_final_cover_with_replacements(self):
        self.write_draw(['dev30603'])
        self.repl_stage()
        o_r = os.path.join(self.tmp, 'repl')
        o_rest = os.path.join(self.tmp, 'rest')
        # without the replacement stage, dev30600 (refused) is not admitted and dev30603 is missing
        self.subset_refused('the stages cover 2 of the 3 people the ledger admits now', ['h2'],
                            self.sub(['dev30602'], [o_rest], final=True))
        # a map that names another stage as dev30600's: it is counted only through the stage that failed it
        fake = os.path.join(self.tmp, 'repl_fake')
        with open(os.path.join(o_r, 'stage_manifest.json'), 'rb') as f:
            fsm = json.loads(f.read())
        fsm['replacement']['map']['dev30600']['stage'] = os.path.join(self.tmp, 'elsewhere')
        self.write(os.path.join(fake, 'stage_manifest.json'), json.dumps(fsm).encode())
        self.subset_refused('dev30600 is counted only through the stage that failed it', ['h2'],
                            self.sub(['dev30602'], [o_rest, fake], final=True))
        # a replacement stage of another block is no prior
        fsm['block'] = 'dev30000-dev30199'
        fsm['replacement']['map']['dev30600']['stage'] = os.path.realpath(o_rest)
        fake2 = os.path.join(self.tmp, 'repl_fake2')
        self.write(os.path.join(fake2, 'stage_manifest.json'), json.dumps(fsm).encode())
        self.subset_refused('not a people-only replacement stage of this block', ['h2'],
                            self.sub(['dev30602'], [o_rest, fake2], final=True))
        # the replacement read twice: in two replacement stages
        twice = os.path.join(self.tmp, 'repl_twice')
        shutil.copytree(o_r, twice)
        self.subset_refused('a person is in two stages', ['h2'], self.sub(['dev30602'], [o_rest, o_r, twice],
                                                                          final=True))

    def test_draw_replacements_draws_exactly_them(self):
        seen = {}

        class FakeBuilder:
            def __init__(self, block, runid_file, ledger, out, reach=None, sampler=None):
                seen.update(block=block, runid_file=runid_file, ledger=ledger, out=out)
                self.out = out

            def people(self, first=None):
                raise AssertionError('the block list is never drawn')

            def draw_block(self, first=None, write=True):
                ids = self.people(first)
                os.makedirs(self.out)
                mfst = {'block': seen['block'], 'people': [{'person_id': p} for p in ids], 'reach': {'n_flagged': 0}}
                self.write_mfst(mfst)
                return mfst, []

            def write_mfst(self, mfst):
                with open(os.path.join(self.out, 'manifest.json'), 'w') as f:
                    json.dump(mfst, f)

        out = os.path.join(self.tmp, 'drawn')
        with unittest.mock.patch.object(T, 'Builder', FakeBuilder):
            mfst, rec = G.draw_replacements(self.priors(), self.led(), self.BLOCK, '/nowhere/runid', out)
        self.assertEqual(([r['person_id'] for r in mfst['people']], rec['people']), (['dev30603'], ['dev30603']))
        self.assertEqual((seen['block'], seen['ledger']), (self.BLOCK, os.path.realpath(self.ledger)))
        with open(os.path.join(out, G.REPLACEMENTS_FILE), 'rb') as f:
            self.assertEqual(f.read(), G.canon(rec))
        with unittest.mock.patch.object(T, 'Builder', FakeBuilder), self.assertRaises(G.G14Error) as cm:
            G.draw_replacements(self.priors(), self.led(), self.BLOCK, '/nowhere/runid', out)
        self.assertIn('written once', str(cm.exception))

    def test_the_replacement_cli(self):
        self.calls = []
        argv = ['stage', '--draw', self.repl_draw, '--renders', self.repl_render, '--people-only', '--out', self.out,
                '--run-id', 'g14-r3a-dev-a1', '--read-id', 'dev-repl']
        rp = ['--replacing', self.rest, self.table[0], self.table[1], self.report[0], self.report[1]]
        lg = ['--ledger', self.ledger, '--ledger-sha256', self.led()[1]]
        with unittest.mock.patch.object(G, 'stage', side_effect=lambda *a, **kw: self.calls.append(kw) or
                                        {'n_people': 1, 'n_people_shots': 2, 'n_pool_shots': 0, 'n_images': 2,
                                         'blocked_label_opens': 0}), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(G.main(argv + rp + lg), 0)
            self.assertEqual(self.calls.pop()['replacing'], {'priors': self.priors(), 'ledger': self.led()})
            for bad in (rp, lg, lg[:2]):
                self.assertEqual(G.main(argv + bad), 2, bad)
        self.assertEqual(self.calls, [])
        self.assertIn('--replacing needs --ledger', err.getvalue())
        out = os.path.join(self.tmp, 'drawn_cli')
        got = []

        def fake_draw(priors, ledger, block, runid_file, out_):
            got.append((priors, ledger, block, runid_file, out_))
            os.makedirs(out_)
            for n_ in ('manifest.json', G.REPLACEMENTS_FILE):
                self.write(os.path.join(out_, n_), b'{}')
            return {'reach': {'n_flagged': 0}}, {'people': ['dev30603'], 'map': {'dev30600': {}}}
        with unittest.mock.patch.object(G, 'draw_replacements', fake_draw), \
                contextlib.redirect_stdout(io.StringIO()) as so:
            self.assertEqual(G.main(['draw-replacements', '--block', self.BLOCK, '--runid-file', '/nowhere/runid']
                                    + lg + ['--prior'] + rp[1:] + ['--out', out]), 0)
        self.assertEqual(got, [(self.priors(), self.led(), self.BLOCK, '/nowhere/runid', out)])
        self.assertEqual(json.loads(so.getvalue())['people'], ['dev30603'])

    def test_replacements_of_spares_then_pass_only(self):
        """Amendment 19a: under list_rule spares_then_pass_only, FAIL people refused after spares ran out
        (replacement() is None) are recorded in unreplaced instead of refusing the replacement draw; on any other
        list_rule, replacement() None still fails closed."""
        with open(self.ledger) as f:
            led = json.load(f)
        for b in led['blocks']:
            if b['block'] == self.BLOCK:
                b['list_rule'] = 'spares_then_pass_only'
        self.write(self.ledger, json.dumps(led).encode())
        # Exhaust remaining spares dev30604..dev30624 so dev30601 gets replacement None (no BlockStop)
        for k in range(30604, 30625):
            self.assertIsNone(self.SG.refuse(f'dev{k}', 'adult_screen', 'G14 test pass', ledger_path=self.ledger))
        self.assertIsNone(self.SG.refuse('dev30601', 'adult_screen', 'G14 test pass', ledger_path=self.ledger))
        t, r = self.pass_files('spares_out', {'dev30600': 'FAIL', 'dev30601': 'FAIL'})
        try:
            rec = G.replacements_of(self.priors(table=t, report=r), self.led(), self.BLOCK)
        except G.G14Error as e:
            self.fail(f'spares_then_pass_only refused unreplaced FAIL: {e}')
        self.assertEqual(rec['people'], ['dev30603'])
        self.assertEqual(sorted(rec['map']), ['dev30600'])
        self.assertEqual(rec.get('unreplaced'), ['dev30601'])
        # If the last holder dev30603 is also refused, nobody is left to replace -> refused
        self.assertIsNone(self.SG.refuse('dev30603', 'adult_screen', 'G14 test pass', ledger_path=self.ledger))
        self.record_refused('nothing to replace', self.priors(table=t, report=r))
        # On a pass_only block (not spares_then_pass_only), replacement None still fails closed
        with open(self.ledger) as f:
            led2 = json.load(f)
        for b in led2['blocks']:
            if b['block'] == self.BLOCK:
                b['list_rule'] = 'pass_only'
        self.write(self.ledger, json.dumps(led2).encode())
        self.record_refused('nobody holds its place', self.priors(table=t, report=r))


class FakeReaderError(RuntimeError):
    pass


class FakeRound:
    def __init__(self, cfg, rid, run_id, role='judge'):
        self.cfg, self.round_id, self.run_id, self.role = cfg, rid, run_id, role
        self.tends, self.deleted = [], None

    def tend(self, ruling):
        self.tends.append(ruling)
        return self.cfg.tend.pop(0) if self.cfg.tend else ('ok', '')

    def last(self, ev):
        return self.deleted if ev == 'deleted' else None


class FakeConfig:
    def __init__(self):
        self.t = 0.0
        self.tend = []
        self.rounds = {}

    def clock(self):
        return self.t

    def sleep(self, s):
        self.t += s


class FakeReader:
    def __init__(self, test, script, launch_exc=None):
        self.test, self.script, self.launch_exc, self.launched, self.polls = test, list(script), launch_exc, [], 0

    def poll(self, spec):
        self.polls += 1
        st = self.script.pop(0) if len(self.script) > 1 else self.script[0]     # the last state repeats
        if st == 'err':
            raise FakeReaderError('ssh: connection reset')
        if st == 'done':
            return 'done', self.test.output
        return st, None

    def launch(self, spec):
        if self.launch_exc:
            raise self.launch_exc
        self.launched.append(dict(spec))
        return 4242


def fake_mods(test, reader, cfg):
    events = test.events

    class BoxRound:
        @staticmethod
        def open(c, run_id, role, ruling):
            events.append(('open', run_id, role, ruling))
            r = FakeRound(c, 'judge-1', run_id, role)
            c.rounds['judge-1'] = r
            return r

        @staticmethod
        def load(c, rid):
            return c.rounds[rid]

    class BR:
        pass
    BR.BoxRound, BR.Config = BoxRound, lambda: cfg

    class JudgeReader:
        @staticmethod
        def check_spec(spec):
            events.append(('check_spec', spec['attempt']))
            if spec['attempt'] not in (1, 2):
                raise FakeReaderError('attempt')
            return spec

    @contextlib.contextmanager
    def judge_session(rnd, ruling, rent=None):
        events.append(('session', rnd.round_id))
        try:
            yield reader
        finally:
            rnd.deleted = {'dph': 1.2, 'billed_min': 40, 'billed_usd': 0.8, 'confirmed': True}
            events.append(('teardown', rnd.round_id))

    class KR:
        pass
    KR.JudgeReader, KR.judge_session, KR.ReaderError = JudgeReader, judge_session, FakeReaderError
    return BR, KR


class FakeScreen:
    def __init__(self, refused=()):
        self.refused, self.paths = list(refused), []

    def load_reads(self, paths):
        self.paths.append(paths)
        return {}, self.refused, []


class TestRead(StageCase):
    def setUp(self):
        super().setUp()
        self.stage()
        self.spec_path = os.path.join(self.out, 'read_spec.json')
        with open(self.spec_path) as f:
            self.spec = json.load(f)
        self.output = os.path.join(self.tmp, 'fetched', 'adult_reads.json')
        self.write(self.output, json.dumps({'images': {n: h for n, h in self.spec['images'].items()},
                                            'rows': []}).encode())
        self.events, self.cfg = [], FakeConfig()

    def read(self, script, launch_exc=None, screen=None, **kw):
        self.reader = FakeReader(self, script, launch_exc)
        mods = fake_mods(self, self.reader, self.cfg)
        return G.read(self.spec_path, 'ruling 18 Nov AM', mods=mods, cfg=self.cfg, screen=screen or FakeScreen(),
                      poll_s=60, **kw)

    def test_a_fresh_round(self):
        res = self.read(['lost', 'running', 'running', 'done'])
        self.assertEqual(self.events[:3], [('check_spec', 1), ('open', 'g14-r3a-dev-a1', 'judge', 'ruling 18 Nov AM'),
                                           ('session', 'judge-1')])
        self.assertEqual(self.events[-1], ('teardown', 'judge-1'))
        self.assertEqual(len(self.reader.launched), 1)
        self.assertEqual(self.reader.launched[0]['images'], self.spec['images'])
        self.assertEqual(res['out'], self.output)
        self.assertEqual(res['sha256'], G.sha256_file(self.output))
        self.assertEqual(res['n_images'], 10)
        self.assertEqual(res['cost']['billed_usd'], 0.8)
        self.assertEqual(self.cfg.t, 180)                            # one wait before each poll after the launch

    def test_resume_polls_first(self):
        self.cfg.rounds['judge-1'] = FakeRound(self.cfg, 'judge-1', 'g14-r3a-dev-a1')
        self.read(['running', 'done'], round_id='judge-1')
        self.assertEqual(self.reader.launched, [])
        self.assertNotIn('open', [e[0] for e in self.events])
        self.cfg.rounds['judge-1'] = FakeRound(self.cfg, 'judge-1', 'another-run')
        with self.assertRaises(G.G14Error) as cm:
            self.read(['done'], round_id='judge-1')
        self.assertIn('not this read\'s judge round', str(cm.exception))
        self.cfg.rounds['judge-1'] = FakeRound(self.cfg, 'judge-1', 'g14-r3a-dev-a1', role='train')
        with self.assertRaises(G.G14Error):
            self.read(['done'], round_id='judge-1')

    def test_a_lost_attempt_names_attempt_2(self):
        self.cfg.rounds['judge-1'] = FakeRound(self.cfg, 'judge-1', 'g14-r3a-dev-a1')
        self.events.clear()
        with self.assertRaises(G.G14Error) as cm:
            self.read(['lost'], launch_exc=FakeReaderError('launched before'), round_id='judge-1')
        self.assertIn('--attempt 2', str(cm.exception))
        self.assertEqual(self.events[-1], ('teardown', 'judge-1'))
        self.read(['lost', 'done'], round_id='judge-1', attempt=2)
        self.assertEqual(self.reader.launched[0]['attempt'], 2)
        with self.assertRaises(Exception) as cm:
            self.read(['done'], attempt=3)
        self.assertIsInstance(cm.exception, G.G14Error)
        self.assertIn('--attempt is 1 or 2', str(cm.exception))

    def test_poll_errors_are_ridden_out(self):
        """SHOULD 4 (v2 review): up to POLL_ERRORS_MAX failed polls in a row, a pause each, counted; one more ends
        the read (and tears the box down)."""
        self.assertEqual(G.POLL_ERRORS_MAX, 3)
        try:
            res = self.read(['err', 'lost', 'err', 'err', 'err', 'running', 'err', 'done'])
        except G.G14Error as e:                                    # a good poll ends a run of failed ones
            self.fail(f'failed polls apart were counted as in a row: {e}')
        self.assertEqual(res['poll_errors'], 5)
        self.assertEqual(len(self.reader.launched), 1)
        self.assertEqual(self.cfg.t, 60 * 5 + 60 * 2)              # a pause per error, one wait per loop poll
        self.events.clear()
        with self.assertRaises(G.G14Error) as cm:
            self.read(['lost', 'err', 'err', 'err', 'err', 'done'])
        self.assertIn('4 polls in a row failed', str(cm.exception))
        self.assertIn('connection reset', str(cm.exception))
        self.assertEqual(self.events[-1], ('teardown', 'judge-1'))
        res = self.read(['lost', 'done'])
        self.assertEqual(res['poll_errors'], 0)

    def test_stops_tear_down(self):
        for script, tend, kw, want in (
                (['lost', 'running', 'lost'], [], {}, 'was lost'),
                (['lost', 'running', 'running'], [('stop', 'the ceiling')], {}, 'was stopped'),
                (['lost'] + ['running'] * 5, [], {'max_wait_s': 150}, 'did not end in 150')):
            with self.subTest(want=want):
                self.events.clear()
                self.cfg.t, self.cfg.tend = 0.0, list(tend)
                with self.assertRaises(G.G14Error) as cm:
                    self.read(script, **kw)
                self.assertIn(want, str(cm.exception))
                self.assertEqual(self.events[-1], ('teardown', 'judge-1'))

    def test_the_output_is_checked_after_teardown(self):
        self.write(self.output, json.dumps({'images': dict(list(self.spec['images'].items())[:-1]),
                                            'rows': []}).encode())
        with self.assertRaises(G.G14Error) as cm:
            self.read(['lost', 'done'])
        self.assertIn('exactly the staged images', str(cm.exception))
        self.assertEqual(self.events[-1], ('teardown', 'judge-1'))
        (n1, h1), (n2, h2) = list(self.spec['images'].items())[:2]
        swapped = dict(self.spec['images'], **{n1: h2, n2: h1})   # NIT 2: the same sha256 set under other names
        self.write(self.output, json.dumps({'images': swapped, 'rows': []}).encode())
        with self.assertRaises(G.G14Error) as cm:
            self.read(['lost', 'done'])
        self.assertIn('exactly the staged images', str(cm.exception))
        self.write(self.output, json.dumps({'images': self.spec['images'], 'rows': []}).encode())
        with self.assertRaises(G.G14Error) as cm:
            self.read(['lost', 'done'], screen=FakeScreen(refused=[('adult_reads.json', ['no self-check'])]))
        self.assertIn('no self-check', str(cm.exception))
        self.write(self.output, b'not json')
        with self.assertRaises(G.G14Error):
            self.read(['lost', 'done'])

    def test_a_changed_stage_file_refuses_before_any_box(self):
        p = os.path.join(self.out, 'people_r3a.json')
        with open(p, 'ab') as f:
            f.write(b' ')
        with self.assertRaises(G.G14Error):
            self.read(['done'])
        self.assertEqual(self.events, [])


class TestL1aContract(unittest.TestCase):
    """The names and signatures read() uses, against L1a's real modules when they are in this tree (skipped until
    then): keep_reader's own box_round (Config, BoxRound.open/load/tend/last), judge_session(rnd, rent=...),
    JudgeReader.check_spec/launch/poll and ReaderError."""

    def test_the_names_read_uses(self):
        if not all(os.path.isfile(os.path.join(ROOT, 'runner', n)) for n in ('box_round.py', 'keep_reader.py')):
            self.skipTest('runner/box_round.py or runner/keep_reader.py is not in this tree')
        import inspect
        BR, KR = G.l1a()
        self.assertIs(BR, KR.BR)
        for mod, names in ((KR, ('judge_session', 'JudgeReader', 'ReaderError')), (BR, ('Config', 'BoxRound'))):
            for n in names:
                self.assertTrue(hasattr(mod, n), f'L1a v2 has no {n} (this tree holds an older L1a)')
        self.assertTrue(issubclass(KR.ReaderError, Exception))
        self.assertEqual(list(inspect.signature(BR.BoxRound.open).parameters)[:4], ['cfg', 'run_id', 'role', 'ruling'])
        self.assertEqual(list(inspect.signature(BR.BoxRound.load).parameters)[:2], ['cfg', 'round_id'])
        for name, first in (('tend', ['self', 'ruling']), ('last', ['self', 'ev'])):
            self.assertEqual(list(inspect.signature(getattr(BR.BoxRound, name)).parameters)[:2], first)
        sig = inspect.signature(KR.judge_session).parameters
        self.assertEqual(list(sig)[:2], ['rnd', 'ruling'])
        self.assertIn('rent', sig)
        for name in ('launch', 'poll'):
            self.assertEqual(list(inspect.signature(getattr(KR.JudgeReader, name)).parameters), ['self', 'spec'])
        self.assertIsInstance(inspect.getattr_static(KR.JudgeReader, 'check_spec'), staticmethod)
        cfg = BR.Config.__init__
        self.assertIn('clock', inspect.signature(cfg).parameters)
        h = 'a' * 64
        spec = {'run_id': 'g14-r3a-dev-a1', 'read_id': 'dev-g14', 'out_name': G.OUT_NAME, 'attempt': 1,
                'images': {f'{h}.{G.EXT}': h}, 'stage_dir': '/x'}
        try:                                    # ruled (A): L1a patch 4 takes <sha256>.png
            KR.JudgeReader.check_spec(spec)
        except KR.ReaderError as e:
            self.skipTest(f'this tree\'s runner/keep_reader.py does not accept <sha256>.png image names: {str(e)[:80]}')


class TestRealD(unittest.TestCase):
    def test_the_real_d_is_accepted(self):
        """Addendum 1: the real constants accept a folder under /data/chargen_data on D: (stat only; skipped without
        D:)."""
        if not os.path.ismount(G.D_MOUNT):
            self.skipTest(f'needs the data drive: {G.D_MOUNT} is not a mount point')
        self.assertIsNone(G.d_problem(os.path.join(G.D_DATA, 'agent_tmp', 'p26b', 'never_made', 'x')))
        self.assertIsNotNone(G.d_problem('/var/tmp/x'))


class TestOther(unittest.TestCase):
    def test_screen_commands(self):
        a, b = G.screen_commands('/d/read', '/d/out.json', '/d/ledger.json', 'pin', 'g14:run', py='py')
        self.assertEqual(a[a.index('--people') + 1], '/d/read/people_r3a.json')
        self.assertEqual(b[b.index('--people') + 1], '/d/read/people_pool.json')
        for c, k in ((a, 'r3a'), (b, 'pool')):
            self.assertEqual(c[:4], ['py', '-I', '-B', G.SCREEN_PATH])
            self.assertEqual(c[c.index('--reads') + 1], '/d/out.json')
            self.assertEqual(c[c.index('--table') + 1], f'/d/read/screen_{k}/g14_table.jsonl')
            self.assertEqual(c[c.index('--source') + 1], f'g14:run:{k}')
            self.assertNotIn('--dry-run', c)

    def test_l1a_modules(self):
        have = all(os.path.isfile(os.path.join(ROOT, 'runner', n)) for n in ('box_round.py', 'keep_reader.py'))
        if have:
            self.skipTest('runner/box_round.py and runner/keep_reader.py are in this tree: this test covers a tree '
                          'without them')
        with self.assertRaises(G.G14Error) as cm:
            G.l1a()
        self.assertIn('not in this tree', str(cm.exception))

    def test_the_ledger_default_is_mains(self):
        """NIT 3: --ledger defaults to main's block ledger by its absolute path (the coordinator runs the screen
        passes from main)."""
        want = os.path.join(os.path.expanduser('~'), 'Documents', 'AI', 'chargen', 'photoreal', 'block_ledger.json')
        self.assertEqual(G.MAIN_LEDGER, want)
        self.assertTrue(os.path.isabs(G.MAIN_LEDGER))
        self.assertEqual(G.parser().parse_args(['read', 'spec.json', '--ruling', 'r']).ledger, want)

    def test_default_pool_record(self):
        """NIT 4: r3a_target.pool_record over F.PoolSampler(F.Inputs(), F.SharedMeshGuard(that inputs)); the record
        is returned, the state dropped (fakes: no library state is opened)."""
        calls = []

        class F:
            class Inputs:
                pass

            class SharedMeshGuard:
                def __init__(self, inputs):
                    calls.append(('guard', inputs))

            class PoolSampler:
                def __init__(self, inputs, guard):
                    calls.append(('sampler', inputs, guard))

        class FakeT:
            pass
        FakeT.F = F

        def pool_record(sampler):
            calls.append(('pool_record', sampler))
            return {'person_id': 'r3a_pool_mean'}, {'state': 'never returned'}
        FakeT.pool_record = staticmethod(pool_record)
        with unittest.mock.patch.object(G, '_mods', return_value=(None, FakeT)):
            self.assertEqual(G.default_pool_record(), {'person_id': 'r3a_pool_mean'})
        (g, gi), (s, si, sg), (p, ps) = calls
        self.assertEqual((g, s, p), ('guard', 'sampler', 'pool_record'))
        self.assertIs(gi, si)
        self.assertIsInstance(si, F.Inputs)
        self.assertIsInstance(sg, F.SharedMeshGuard)
        self.assertIsInstance(ps, F.PoolSampler)


if __name__ == '__main__':
    unittest.main()
