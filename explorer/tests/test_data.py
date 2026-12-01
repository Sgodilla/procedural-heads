"""The explorer's data layer on a synthetic tree (no D:, no network): python3 -m unittest discover -s explorer/tests -t ."""
import json
import os
import shutil
import tempfile
import time
import unittest

import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # run as a script

from explorer import data
from explorer.tests import fixtures as F


class Base(unittest.TestCase):
    ingest = True

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='explorer_test_')
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.cfg = data.load_config(F.build(self.tmp, ingest=self.ingest))
        self.st = data.Store(self.cfg)
        self.ov = self.st.overview()
        self.by_task = {e['task']: e for e in self.ov['episodes']}


class Guards(unittest.TestCase):
    def test_denied(self):
        for p in ('/data/other_private/x', '/data/other_private', '/srv/u/private/other_project/a', '/data/quarantine/x.jpg',
                  '/data/U9/x', '/data/u9_labels.json', '/data/run/_superseded/a', '/x/r3a_trn.runid',
                  '/srv/u/.config/vastai/key', '/srv/u/.local/state/chargen-vastbox/s', '/e2/pool_cache.npz', '', None):
            self.assertTrue(data.denied(p), p)
        for p in ('/data/chargen_data/agent_tmp/p26b/dry_19nov/ds', '/data/u90/x', '/data/menu9/x'):
            self.assertFalse(data.denied(p), p)

    def test_config_refuses(self):
        tmp = tempfile.mkdtemp(prefix='explorer_test_')
        self.addCleanup(shutil.rmtree, tmp, True)
        p = os.path.join(tmp, 'c.json')
        for cfg in ({'schema': 'other', 'datasets': []},
                    {'schema': data.SCHEMA, 'datasets': [{'name': 'x', 'dataset_root': '/data/other_private/ds'}]},
                    {'schema': data.SCHEMA, 'datasets': [{'name': 'x', 'dataset_root': '/ok', 'job_roots': ['/a/quarantine']}]},
                    {'schema': data.SCHEMA, 'cache_root': '/srv/u/other_project/c', 'datasets': []}):
            with open(p, 'w') as f:
                json.dump(cfg, f)
            with self.assertRaises(ValueError):
                data.load_config(p)

    def test_scrub(self):
        t = data.scrub('at /srv/someone/x.py and /data/chargen_data/a/b.json in r3a-ds250-prod1.b3, D:\\Otherproj\\x ok')
        for bad in ('/home', '/mnt', 'someone', 'r3a-ds250', 'prod1', 'Otherproj'):
            self.assertNotIn(bad, t)
        self.assertIn('ok', t)


class Parse(unittest.TestCase):
    def test_reply(self):
        rec, _ = F.record('t', 'p')
        text = rec['turns'][2]['calls'][0]['result']['text']
        p = data.parse_reply(text, [c for c in rec['server_calls'] if c['turn'] == 2])
        self.assertEqual((p['cell'], p['ok'], p['renders_used'], p['budget']), (2, True, 3, 24))
        self.assertIn('rendered in 4.0 s', p['notes'])
        col = [g for g in p['groups'] if g['kind'] == 'compare_colour']
        self.assertEqual([g['region'] for g in col], ['cheeks', 'sclera'])
        self.assertEqual(dict(col[0]['items'])['de2000'], 2.5)
        jaw, chin = p['shape']
        self.assertEqual((jaw['name'], jaw['delta'], jaw['z'], jaw['over']), ('jaw_width', 5.0, 2.5, True))
        self.assertFalse(chin['over'])
        self.assertIsNone(p['failure'])

    def test_none_values_and_pose(self):
        p = data.parse_reply('camera_pose ref1: yaw_deg=-0.1 pitch_deg=None roll_deg=0\n[cell 1 ok]')
        self.assertEqual(p['groups'][0]['items'], [['yaw_deg', -0.1], ['pitch_deg', None], ['roll_deg', 0.0]])

    def test_failure_forms(self):
        one = data.parse_failure('Traceback (your code): <cell 2> line 1: x = f(1) TypeError: bad thing [cell 2 failed]')
        self.assertEqual((one['cell'], one['line'], one['source'], one['error'], one['message']),
                         (2, 1, 'x = f(1)', 'TypeError', 'bad thing'))
        many = data.parse_failure('Traceback (your code):\n  <cell 3> line 2:\n    l1 = cg.measure.light(image="ref1")\n'
                                  'chargen.ChargenError: light: not measured\n[cell 3 failed]')
        self.assertEqual((many['cell'], many['line'], many['error']), (3, 2, 'ChargenError'))
        self.assertIsNone(data.parse_failure('[cell 1 ok]'))

    def test_face_sums_and_key(self):
        sums, why = data.face_sums([{'turn': -1, 'name': 'r3a_start_face', 'args': {}},
                                    {'turn': 2, 'name': 'face.adjust_jaw_width', 'args': {'delta_mm': 1.0}},
                                    {'turn': 3, 'name': 'face.adjust_jaw_width', 'args': {'delta_mm': -0.25}}])
        self.assertEqual((sums, why), ({'jaw_width': 0.75}, None))
        self.assertEqual(data.face_key(F.SHA_A, {}), F.SHA_A)
        self.assertEqual(data.face_key(F.SHA_A, {'jaw_width': 0.0}), F.SHA_A)
        k = data.face_key(F.SHA_A, sums)
        self.assertTrue(data.SHA_RE.match(k) and k != F.SHA_A and k == data.face_key(F.SHA_A, dict(sums)))
        move = {'turn': 1, 'name': 'face.adjust_jaw_width', 'args': {'delta_mm': 1}}
        for calls in ([{'turn': 1, 'name': 'face.mix_region', 'args': {}}],
                      [move, {'turn': 2, 'name': 'doc.restore', 'args': {}}],
                      [move, {'turn': 2, 'name': 'doc.undo', 'args': {'cells': 2}}],
                      [{'turn': 1, 'name': 'face.adjust_jaw_width', 'args': {}}]):
            sums, why = data.face_sums(calls)
            self.assertIsNone(sums)
            self.assertTrue(why)
        # an undo is replayed: the step it takes back is left out, a move in the undo's own step stays
        again = {'turn': 3, 'name': 'face.adjust_jaw_width', 'args': {'delta_mm': 9.6}}
        self.assertEqual(data.face_sums([move, {'turn': 3, 'name': 'doc.undo', 'args': {'cells': 1}}, again]),
                         ({'jaw_width': 9.6}, None))
        self.assertEqual(data.face_sums([move, {'turn': 2, 'name': 'doc.undo', 'args': {}}]), ({}, None))
        self.assertEqual(data.face_sums([{'turn': -1, 'name': 'face.adjust_jaw_width', 'args': {'delta_mm': 2}}, move,
                                         {'turn': 2, 'name': 'doc.undo', 'args': {}}]), ({'jaw_width': 2.0}, None))


class Overview(Base):
    def test_statuses_and_counts(self):
        got = {t: (e['status'], e['group'], e['stage'], e['source']) for t, e in self.by_task.items()}
        self.assertEqual(got, {
            't_full_000': ('kept', 'kept', 'job', 'ingested'),
            't_full_001': ('refused:rebuild', 'refused', 'keep', 'ingested'),
            't_full_002': ('refused:oracle_failed:cell_failed_twice', 'refused', 'job', 'ingested'),
            't_full_003': ('written', 'written', 'job', 'job folder'),
            't_full_004': ('started', 'started', 'job', 'job folder')})
        d = self.ov['datasets'][0]
        self.assertEqual(d['counts'], {'kept': 1, 'refused': 2, 'written': 1, 'started': 1})
        self.assertEqual(d['refused_by_reason'], {'rebuild': 1, 'oracle_failed:cell_failed_twice': 1})
        self.assertEqual((d['planned'], d['batches'], d['batches_ingested'], d['dry_run']), ({'full': 5}, 1, 1, True))
        e = self.by_task['t_full_000']
        self.assertEqual((e['turns'], e['units'], e['wall_s'], e['tokens'], e['kind'], e['family'], e['batch']),
                         (3, 3.0, 120.5, 9005, 'full', 'full_episode', 1))

    def test_nothing_private_leaves(self):
        blob = json.dumps(self.ov) + ''.join(json.dumps(self.st.episode(e['id'])) for e in self.ov['episodes'])
        for bad in (F.RUN, self.tmp, '/srv/', '/mnt/', 'someone', 'record_sha256', 'provenance'):
            self.assertNotIn(bad, blob)
        for e in self.ov['episodes']:
            self.assertTrue(data.EID_RE.match(e['id']), e['id'])

    def test_missing_dataset_is_empty_not_an_error(self):
        cfg = dict(self.cfg, datasets=[dict(self.cfg['datasets'][0], dataset_root=os.path.join(self.tmp, 'nope'), job_folders=[])])
        ov = data.Store(cfg).overview()
        self.assertEqual((ov['episodes'], ov['datasets'][0]['found']), ([], False))

    def test_cut_last_line_is_skipped(self):
        p = os.path.join(self.tmp, 'job_b2', 'job', 'outcomes.jsonl')
        with open(p, 'a') as f:
            f.write('{"attempt": 1, "task_id": "t_full_00')
        self.assertEqual(len(data.Store(self.cfg).overview()['episodes']), 5)


class NotIngested(Base):
    ingest = False

    def test_id_is_stable_through_ingest(self):
        before = {e['task']: e['id'] for e in self.ov['episodes']}
        tmp2 = tempfile.mkdtemp(prefix='explorer_test_')
        self.addCleanup(shutil.rmtree, tmp2, True)
        after = {e['task']: e['id'] for e in data.Store(data.load_config(F.build(tmp2))).overview()['episodes']}
        self.assertEqual({t: after[t] for t in before}, before)
        self.assertEqual(self.by_task['t_full_000']['source'], 'job folder')


class Episode(Base):
    def test_steps_images_series(self):
        ep = self.st.episode(self.by_task['t_full_000']['id'])
        self.assertEqual([(s['role'], s['name']) for s in ep['steps']],
                         [('user', None), ('assistant', 'python'), ('assistant', 'python'), ('assistant', 'submit')])
        self.assertEqual([(i['id'], i['kind'], i['step']) for i in ep['images']],
                         [('ref1', 'ref', 0), ('r2', 'render', 2), ('final front', 'final', 3)])
        self.assertTrue(all(i['url'].startswith(f'/img/{ep["summary"]["id"]}/') for i in ep['images']))
        self.assertEqual(ep['steps'][2]['renders'], 1)
        names = {s['name']: [p['value'] for p in s['points']] for s in ep['series']}
        self.assertEqual(names['colour ΔE2000 · cheeks'], [2.5])
        self.assertEqual(names['shape max |Δ| / se'], [2.5])
        self.assertEqual([c['name'] for c in ep['setup']], ['skin.set_tone'])
        self.assertIsNone(ep['failure'])

    def test_faces(self):
        ep = self.st.episode(self.by_task['t_full_000']['id'])
        f = ep['faces']
        self.assertEqual((f['start']['key'], f['target']['key'], f['final']['sums']), (F.SHA_A, F.SHA_B, {'brow_height': 2.0}))
        self.assertEqual(f['final']['key'], data.face_key(F.SHA_A, {'brow_height': 2.0}))
        self.assertFalse(f['start']['ready'])
        jobs = self.st.face_jobs()
        self.assertEqual(len({j['key'] for j in jobs}), len(jobs))
        self.assertTrue(all(j['state'].startswith(os.path.join(self.tmp, 'stage')) for j in jobs))
        self.assertEqual(self.st.episode(self.by_task['t_full_001']['id'])['faces']['final']['key'], F.SHA_A)

    def test_failures(self):
        no_rec = self.st.episode(self.by_task['t_full_002']['id'])
        f = no_rec['failure']
        self.assertEqual((f['cell'], f['line'], f['error'], f['step'], f['reason']),
                         (2, 1, 'TypeError', None, 'oracle_failed:cell_failed_twice'))
        self.assertNotIn('/mnt', json.dumps(f))
        self.assertEqual([(i['id'], i['url'][-8:]) for i in no_rec['images']], [('ref1', 'ref1.png')])
        self.assertEqual(len(no_rec['steps']), 1)
        cell = self.st.episode(self.by_task['t_full_003']['id'])
        self.assertEqual((cell['failure']['step'], cell['failure']['cell'], cell['failure']['error']), (2, 2, 'ChargenError'))
        self.assertFalse(cell['steps'][2]['ok'])
        keep = self.st.episode(self.by_task['t_full_001']['id'])['failure']
        self.assertEqual((keep['title'], keep['reason']), ('Dropped by the keep chain', 'rebuild'))

    def test_unknown_ids(self):
        for eid in ('d0-b1-nope-a1', 'd9-b1-t_full_000-a1', '../x', '', None, 'd0-b1-t_full_000-a1/..'):
            self.assertIsNone(self.st.episode(eid))


class Images(Base):
    def test_only_the_episodes_own_pictures(self):
        e0, e1, e2 = (self.by_task[f't_full_00{i}']['id'] for i in range(3))
        ep0, ep1 = self.st.episode(e0), self.st.episode(e1)
        name0, name1 = ep0['images'][1]['url'].rsplit('/', 1)[1], ep1['images'][1]['url'].rsplit('/', 1)[1]
        body, ctype, keep = self.st.image(e0, name0)
        self.assertEqual((body[:2], ctype, keep), (b'\xff\xd8', 'image/jpeg', True))
        self.assertIsNone(self.st.image(e0, name1))               # another episode's picture
        self.assertIsNone(self.st.image(e0, 'ref1.png'))          # a record's refs come from its images/, not the stage
        self.assertEqual(self.st.image(e2, 'ref1.png')[1:], ('image/png', False))
        for name in ('ref2.png', '../ref1.png', 'ref1.png/', f'{"f" * 64}.jpg', 'records.jsonl', ''):
            self.assertIsNone(self.st.image(e2, name), name)
        self.assertIsNone(self.st.image('nope', name0))

    def test_symlink_and_wrong_bytes_refused(self):
        e0 = self.by_task['t_full_000']['id']
        name = self.st.episode(e0)['images'][1]['url'].rsplit('/', 1)[1]
        path = os.path.join(self.tmp, 'ds', F.RUN + '.b1', 'images', name)
        os.rename(path, path + '.real')
        os.symlink(path + '.real', path)
        self.assertIsNone(self.st.image(e0, name))
        os.unlink(path)
        with open(path, 'wb') as f:
            f.write(b'not a jpeg')
        self.assertIsNone(self.st.image(e0, name))

    def test_mesh_names(self):
        os.makedirs(self.cfg['cache_root'])
        with open(os.path.join(self.cfg['cache_root'], 'topology.bin'), 'wb') as f:
            f.write(b'CGXT1')
        with open(os.path.join(self.cfg['cache_root'], f'face_{F.SHA_A}.bin'), 'wb') as f:
            f.write(b'CGXF1')
        self.assertEqual(self.st.mesh('topology'), b'CGXT1')
        self.assertEqual(self.st.mesh(F.SHA_A), b'CGXF1')
        for name in (F.SHA_B, '../topology', 'topology.bin', 'face_' + F.SHA_A, '', None):
            self.assertIsNone(self.st.mesh(name), name)
        self.assertTrue(data.Store(self.cfg).episode(self.by_task['t_full_001']['id'])['faces']['start']['ready'])


class Plain(unittest.TestCase):
    """The v2 answers: the gallery, the tallies, the story fields, the small pictures. One person has a staged scene
    and its environment id sits in a record's code, reply and call list."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='explorer_test_')
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.path = F.build(self.tmp)
        F.stage_person(self.tmp, 'dev90000')
        F.name_env_in_record(self.tmp)
        self.st = data.Store(data.load_config(self.path))
        self.g = self.st.gallery()
        self.rows = {r['task']: r for r in self.g['rows']}

    def test_gallery_rows(self):
        g = self.g
        self.assertEqual((g['title'], g['name'], len(g['rows']), g['n_people']), ('Test explorer', 'Synthetic set', 5, 5))
        self.assertEqual([r['n'] for r in g['rows']], [1, 2, 3, 4, 5])
        late = data.Store(data.load_config(F.build(tempfile.mkdtemp(prefix='explorer_test_', dir=self.tmp), ingest=False)))
        self.assertEqual({r['task']: r['n'] for r in late.gallery()['rows']},        # fewer made, the same numbers
                         {r['task']: r['n'] for r in g['rows'] if r['task'] < 't_full_003'})
        self.assertEqual([self.rows[f't_full_00{i}']['status'] for i in range(5)],
                         ['kept', 'dropped', 'again', 'waiting', 'running'])       # the journal says: make 002 again
        r = self.rows['t_full_000']
        self.assertEqual((r['type_label'], r['group'], r['person'], r['tone'], r['skin_set'], r['place'], r['setup'],
                          r['light_kinds'], r['angles'], r['features'], r['tokens'], r['made']),
                         ('Full build', 'full', 1, 'T4_deep', 41, 'home', 'place1', ['softbox'], ['front'],
                          ['brow_height'], 9005, True))
        self.assertIn(r['env'], range(1, 6))
        self.assertEqual(r['ask'], 'Build the person, then submit.')
        self.assertTrue(r['shot'].startswith(f'/thumb/m/{r["id"]}/') and r['shot'].endswith('.jpg'))
        self.assertEqual(r['photo'], f'/thumb/m/{r["id"]}/scene1.png')
        self.assertEqual((self.rows['t_full_002']['made'], self.rows['t_full_002']['shot']), (False, None))
        why = self.rows['t_full_002']['why']
        self.assertIn('twice', why)
        self.assertIn('made again', why)
        self.assertNotIn('thrown away', why)
        self.assertEqual(self.rows['t_full_002']['status_label'], 'To be made again')
        for r in g['rows']:                                         # no rule codes or error classes in plain words
            self.assertNotRegex(r['why'], r'Error|keep chain|oracle|\bG\d\b|_')
        self.assertFalse([k for r in g['rows'] for k in r if k.startswith('_')])      # no working field leaves

    def test_run_counts(self):
        run = self.g['run']
        self.assertEqual(run['total'], {'want': 5, 'made': 3, 'kept': 1, 'waiting': 1, 'running': 1, 'dropped': 1,
                                        'again': 1, 'failed': 0})
        t = run['types'][0]
        self.assertEqual((t['key'], t['want'], t['kept']), ('full_episode', 5, 1))
        # one mark per example in number order, the two that fell out included, then the two not started
        self.assertEqual([m['s'] for m in t['marks']], ['kept', 'dropped', 'again', 'waiting', 'running', 'todo', 'todo'])
        self.assertEqual([m.get('n') for m in t['marks']], [1, 2, 3, 4, 5, None, None])
        self.assertEqual([(d['n'], d['status'], d['replaced_by'], d['next_try']) for d in run['drops']],
                         [(2, 'dropped', None, None), (3, 'again', None, None)])
        self.assertTrue(run['solver'])

    def test_varies(self):
        v = self.st.varies()
        self.assertEqual((v['n'], v['planned'], v['people']['n']), (3, 5, 3))
        self.assertEqual([(t['key'], t['n']) for t in v['skin']['tones']], [('T4_deep', 1)])
        envs = v['light']['envs']
        self.assertEqual((envs['used'], envs['of'], envs['once'], envs['top'][0][1]), (1, 5, 1, 1))
        self.assertEqual([(p['key'], p['n']) for p in v['light']['places']], [('home', 1)])
        self.assertEqual([(k['key'], k['n']) for k in v['light']['kinds']], [('softbox', 1)])
        self.assertEqual(v['camera']['angles'][0]['ids'], [[self.rows['t_full_000']['id'], 1]])
        self.assertEqual(v['fixed']['lens'], {'distinct': [85.0], 'n': 1})
        self.assertEqual(v['fixed']['no_pictures'], 0)
        brow = [f for f in v['face']['features'] if f['key'] == 'brow_height']
        self.assertEqual(v['face']['n_edits'], 2)
        self.assertEqual(brow[0]['edits'] if brow else [1.5, 0.5], [1.5, 0.5])
        self.assertIs(self.st.varies(), v)                                         # cached until the data changes

    def test_story_fields(self):
        ep = self.st.episode(self.rows['t_full_000']['id'])
        p = ep['plain']
        self.assertEqual((p['kind'], p['person'], p['n_people'], p['start_neutral']), ('full', 1, 5, True))
        self.assertEqual([ln['area'] for ln in p['person_scene']], ['Skin', 'Eyes', 'Light', 'Camera'])
        self.assertEqual([(e['what'], e['value'], e['turn']) for e in p['edits'] if e['area'] == 'face'],
                         [('brow height', '+1.5 mm', 2), ('brow height', '+0.5 mm', 2)])
        self.assertEqual(p['photos'][0]['url'], f'/img/{ep["summary"]["id"]}/scene1.png')
        caps = [s.get('caption') for s in ep['steps']]
        self.assertIsNone(caps[0])                                                 # the instruction has no caption
        self.assertRegex(caps[1], r'place \d')
        self.assertIn('brow height +1.5 mm', caps[2])
        self.assertTrue(ep['raw'].startswith('<<system>>\nYou build one head.\n\n<<user>>\n'))
        self.assertRegex(ep['raw'], r'cg\.env\.set_hdri\(hdri_id="place_\d{3}"\)')
        gone = self.st.episode(self.rows['t_full_002']['id'])                      # refused by the job: no record
        self.assertIsNone(gone['raw'])
        self.assertEqual(gone['plain']['status'], 'again')
        self.assertEqual(set(gone['plain']['fell']), {'step', 'replaced_by', 'replaces', 'next_try'})
        self.assertIsNone(ep['plain']['fell']['replaced_by'])
        self.assertEqual(ep['plain']['fell']['step'], '')                          # a kept example has no failed step
        self.assertIsNone(self.st.episode('d0-b1-nope-a1'))
        # lengths in words; the answers in plain words, with the place already a number
        self.assertEqual(p['words'], len(ep['raw'].split()))
        self.assertEqual(p['words_standing'], len('You build one head.'.split()))
        said = [x['t'] for s in ep['steps'] for x in s.get('said') or []]
        self.assertTrue(said)
        self.assertNotIn(F.ENV_ID, json.dumps(said))
        self.assertFalse([t for t in said if 'place_other: place_' in t])        # a masked line is not masked twice
        self.assertTrue(all('net' in s and 'undone' in s for s in ep['steps']))

    def test_the_next_set_needs_no_code_change(self):
        """Hair, brows and eye colour calls, which this viewer has no section for: they show up in the change list,
        in What varies and in the search, and leave the "not in this run" strip."""
        F.next_set_calls(self.tmp)
        st = data.Store(data.load_config(self.path))
        g = st.gallery()
        rows = {r['task']: r for r in g['rows']}
        self.assertEqual([a['key'] for a in g['absent']][:3], ['lashes', 'beard', 'clothes'])
        r = rows['t_full_000']
        self.assertTrue({'hair', 'brows', 'eyes'} <= set(r['areas']), r['areas'])
        ep = st.episode(r['id'])
        net = {(e['area'], e['what']): e['value'] for e in ep['steps'][-1]['net']}
        self.assertEqual(net[('hair', 'hair grow style')], 'style short crop, length 12 mm')
        self.assertEqual(net[('hair', 'hair colour')], 'dark brown')
        self.assertEqual(net[('brows', 'brows thickness')], '0.4')
        self.assertIn(('eyes', 'eyes iris colour'), net)
        v = st.varies()
        other = {o['key']: o for o in v['other']}
        self.assertEqual(sorted(other), ['brows', 'eyes', 'hair'])
        grow = other['hair']['calls'][0]
        self.assertEqual((grow['name'], grow['n'], len(grow['ids'])), ('hair.grow_style', 2, 2))
        self.assertEqual({c['name'] for c in other['hair']['calls']}, {'hair.grow_style', 'hair.set_colour', 'hair.remove'})
        self.assertEqual([c['name'] for c in other['eyes']['calls']], ['eyes.set_iris_colour'])   # not the known eye call
        self.assertNotIn('skin', other)

    def test_answers_at_once_then_rebuilds_behind(self):
        """A page never waits for the run's files to be read again: the build in hand is returned and a newer one
        is made in the background."""
        first = self.st._plain()
        self.assertIs(self.st._plain(max_age=3600), first)
        self.st._pl = (self.st._pl[0] - 100, self.st._pl[1])                     # make it look old
        self.assertIs(self.st._plain(), first)                                    # still answers with the one in hand
        for _ in range(200):
            if not self.st._busy.get('plain') and self.st._pl[1] is not first:
                break
            time.sleep(0.02)
        self.assertIsNot(self.st._pl[1], first)                                   # and has a new one soon after
        self.assertEqual([r['id'] for r in self.st._pl[1][0]['rows']], [r['id'] for r in first[0]['rows']])
        self.assertIs(self.st.refresh(), self.st._plain(max_age=3600))            # refresh builds now, whatever the age

    def test_demo_heads(self):
        """The "one feature moved" heads of What varies: the neutral start with the two ends the code used."""
        v = self.st.varies()
        h = v['face']['heads']
        self.assertEqual(h['base'], F.SHA_A)
        self.assertEqual([(f['key'], f['n'], f['lo']['mm'], f['hi']['mm']) for f in h['features']],
                         [('brow_height', 2, 0.5, 1.5)])
        self.assertEqual(h['features'][0]['hi']['key'], data.face_key(F.SHA_A, {'brow_height': 1.5}))
        jobs = {j['key']: j for j in self.st.face_jobs()}
        for side in ('lo', 'hi'):
            j = jobs[h['features'][0][side]['key']]
            self.assertEqual((j['sha256'], j['sums']), (F.SHA_A, {'brow_height': h['features'][0][side]['mm']}))
        self.assertEqual(len(jobs), len(self.st.face_jobs()))                     # still one job per key
        self.assertEqual([a['key'] for a in v['absent']][:3], ['hair', 'brows', 'iris'])
        self.assertEqual(self.g['absent'][0]['key'], 'hair')
        self.assertEqual((self.g['n_tasks'], self.g['n_spares']), (5, 0))

    def test_environment_id_never_leaves(self):
        answers = [self.g, self.st.varies(), self.st.overview()] + [self.st.episode(r['id']) for r in self.g['rows']]
        for o in answers:
            blob = json.dumps(o)
            for name in (F.ENV_ID,) + F.CATALOGUE:                                 # a search lists the catalogue
                self.assertNotIn(name, blob.replace('quiet_kitchen_4k', '') if name == 'quiet_kitchen' else blob, name)
            self.assertNotIn('quiet_kitchen', blob)
        ep = answers[3]
        listing = [ln for ln in ep['steps'][1]['text'].splitlines() if ln.endswith('(env.set_hdri)')]
        self.assertEqual(len(listing), 5)
        for ln in listing:
            self.assertRegex(ln, r'^place_\d{3}: home HDRI \(env\.set_hdri\)$')
        self.assertEqual(len({ln.split(':')[0] for ln in listing}), 5)             # each place keeps its own number
        self.assertEqual(self.g['n_places'], 5)
        for ln in listing:
            self.assertIn(ln, ep['raw'])

    def test_fault_flag(self):
        """The colour test's small file next to a scene photo's copy turns into the row's fault flag."""
        r = self.rows['t_full_000']
        self.assertIsNone(r['fault'])                                              # the test has not run yet
        job = next(j for j in self.st.thumb_jobs() if 'check' in j)
        self.assertTrue(job['check'].endswith('.check.json') and job['check'][:-11] == job['dst'][:-4])
        os.makedirs(os.path.dirname(job['check']), exist_ok=True)
        for name, body, want in (('a', {'teal_px': 0, 'face_px': 9000}, False), ('b', {'teal_px': 3, 'face_px': 9000}, False),
                                 ('c', {'teal_px': 40, 'face_px': 9000}, 'teal'), ('d', {'teal_px': 5, 'face_px': 90000}, False),
                                 ('e', {'nonsense': 1}, None)):
            with open(job['check'], 'w') as f:
                json.dump(body, f)
            self.st._checks.clear()
            self.assertEqual(self.st._fault(job['src']), want, name)
        self.assertIsNone(self.st._fault(None))
        with open(job['check'], 'w') as f:
            json.dump({'teal_px': 40, 'face_px': 9000}, f)
        self.st._checks.clear()
        rows = {x['task']: x for x in self.st.refresh()[0]['rows']}                # a row not yet checked is rebuilt
        flagged = [t for t, x in rows.items() if x['fault'] == 'teal']
        self.assertEqual(len(flagged), 1)
        self.assertFalse([j for j in self.st.thumb_jobs() if j.get('check') == job['check'] and os.path.exists(j['dst'])])

    def test_thumbs(self):
        r = self.rows['t_full_000']
        sha = r['shot'].rsplit('/', 1)[1]
        jobs = self.st.thumb_jobs()
        self.assertTrue(jobs)
        scene = self.st._images(self.st._fresh()[1][r['id']])['scene1.png']
        self.assertEqual({j['src'] for j in jobs if 'check' in j} & {scene}, {scene})   # the front scene photo is tested
        self.assertFalse([j for j in jobs if 'check' in j and j['src'].endswith('.jpg')])   # a check shot is not
        thumbs = os.path.join(self.tmp, 'cache', 'thumbs')
        for j in jobs:
            self.assertIn(sorted(j), (['dst', 'src', 'w'], ['check', 'dst', 'src', 'w']))
            self.assertTrue('check' not in j or j['w'] == 400)                     # the test rides on the 400 px copy
            self.assertEqual(os.path.dirname(j['dst']), thumbs)
            self.assertIn(j['w'], (160, 400))
            self.assertTrue(os.path.isfile(j['src']))
        body, ctype, small = self.st.thumb(r['id'], sha, 'm')                      # not made yet: the picture itself
        self.assertEqual((body[:2], ctype, small), (b'\xff\xd8', 'image/jpeg', False))
        self.assertEqual(self.st.thumb(r['id'], 'scene1.png', 's')[1:], ('image/png', False))
        src = self.st._images(self.st._fresh()[1][r['id']])[sha]
        mine = [j for j in jobs if j['src'] == src and j['w'] == 400]
        self.assertEqual(len(mine), 1)
        os.makedirs(thumbs, exist_ok=True)
        with open(mine[0]['dst'], 'wb') as f:
            f.write(F.JPEG + b'small')
        self.assertEqual(self.st.thumb(r['id'], sha, 'm'), (F.JPEG + b'small', 'image/jpeg', True))
        self.assertNotIn(mine[0]['dst'], [j['dst'] for j in data.Store(data.load_config(self.path)).thumb_jobs()])
        for eid, name, size in ((r['id'], sha, 'x'), (r['id'], '0' * 64 + '.jpg', 'm'), ('nope', sha, 'm'),
                                (self.rows['t_full_001']['id'], sha, 'm'), (r['id'], '../' + sha, 'm')):
            self.assertIsNone(self.st.thumb(eid, name, size), (eid, name, size))

    def test_no_cache_root_no_jobs(self):
        with open(self.path) as f:
            cfg = json.load(f)
        del cfg['cache_root']
        with open(self.path, 'w') as f:
            json.dump(cfg, f)
        st = data.Store(data.load_config(self.path))
        self.assertEqual(st.thumb_jobs(), [])
        r = st.gallery()['rows'][0]
        self.assertEqual(st.thumb(r['id'], 'scene1.png', 'm')[2], False)


class ConfigExtras(unittest.TestCase):
    def cfg(self, **extra):
        tmp = tempfile.mkdtemp(prefix='explorer_test_')
        self.addCleanup(shutil.rmtree, tmp, True)
        p = os.path.join(tmp, 'c.json')
        with open(p, 'w') as f:
            json.dump(dict({'schema': data.SCHEMA, 'datasets': []}, **extra), f)
        return data.load_config(p)

    def test_numbers_url_is_local_only(self):
        self.assertEqual(self.cfg(numbers_url='http://localhost:6470/gen')['numbers_url'], 'http://localhost:6470/gen')
        self.assertEqual(self.cfg(numbers_url='http://127.0.0.1:6470/gen')['numbers_url'], 'http://127.0.0.1:6470/gen')
        for bad in ('http://example.com/gen', 'https://localhost.evil.example/', 'javascript:alert(1)', 'file:///x', 7):
            self.assertIsNone(self.cfg(numbers_url=bad).get('numbers_url'), bad)
        self.assertIsNone(self.cfg().get('numbers_url'))

    def test_thumb_python_expands_home(self):
        self.assertEqual(self.cfg(thumb_python='~/venv/bin/python')['thumb_python'],
                         os.path.expanduser('~/venv/bin/python'))
        self.assertIsNone(self.cfg().get('thumb_python'))


class JobOutFolder(unittest.TestCase):
    def test_fetched_batch_with_an_out_folder(self):
        """A batch fetched from a rented box sits one level down: <root>/<n>/out/job/outcomes.jsonl."""
        tmp = tempfile.mkdtemp(prefix='explorer_test_')
        self.addCleanup(shutil.rmtree, tmp, True)
        path = F.build(tmp)
        job, root = os.path.join(tmp, 'job_b2'), os.path.join(tmp, 'fetched')
        os.makedirs(os.path.join(root, 'batch-7'))
        shutil.move(job, os.path.join(root, 'batch-7', 'out'))
        with open(path) as f:
            cfg = json.load(f)
        cfg['datasets'][0].pop('job_folders')
        cfg['datasets'][0]['job_roots'] = [root]
        with open(path, 'w') as f:
            json.dump(cfg, f)
        rows = {r['task']: r['status'] for r in data.Store(data.load_config(path)).gallery()['rows']}
        self.assertEqual((rows['t_full_003'], rows['t_full_004']), ('waiting', 'running'))


if __name__ == '__main__':
    unittest.main()
