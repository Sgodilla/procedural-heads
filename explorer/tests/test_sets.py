"""The people sets (explorer/r3b.py and their routes): a made-up set in a temporary folder, nothing from D:.
What is checked: only people on the pass list exist for the reader; place ids never leave it; the one write
(a review flag) needs the same page on the same machine; a set is added by editing the config, with no restart."""
import http.client
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # run as a script

from explorer import data, r3b, server
from explorer.tests import fixtures as F

ON_LIST, OFF_LIST = ('dev40001', 'dev40002'), 'dev40003'
PLACE, NEAR = 'madeup_hall_4k', 'other_road_2k'            # made-up place ids
HDRI_CODE = f'cg.env.set_hdri(hdri_id="{PLACE}", rotation_deg=10.0, strength=1.0)'
HDRI_ERR = (f'chargen.ChargenError: hdri: unknown id "cellar" (nearest: {PLACE}, {NEAR})\n[cell 2 failed]')


def build(tmp, people=ON_LIST + (OFF_LIST,)):
    """One set 't1' with one block; -> the config file's path."""
    recs, k = [], 0
    for pid in people:
        for kind, fam in (('full', 'full_episode'), ('edit', 'hair_edit')):
            k += 1
            task = f'syn_{kind}_{k:03d}'
            rec, pics = F.record(task, pid, kind=kind, family=fam)
            rec['turns'][0]['content'][0]['text'] = 'Build the person in studio light, then submit.'
            call = rec['turns'][1]['calls'][0]
            call['args']['code'] = HDRI_CODE
            call['result']['text'] = HDRI_ERR
            rec['server_calls'].append({'turn': 1, 'name': 'env.set_hdri', 'args': {'hdri_id': PLACE, 'rotation_deg': 10.0}})
            recs.append(rec)
            for sha, raw in pics.items():
                path = os.path.join(tmp, 'jobs', 'b01', 'run1', 'images', sha + '.jpg')
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, 'wb') as f:
                    f.write(raw)
        for n in (1, 2):
            path = os.path.join(tmp, 'refs', 'part0', pid, f'ref{n}.png')
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, 'wb') as f:
                f.write(F.PNG + pid.encode())
    F.jl(os.path.join(tmp, 'jobs', 'b01', 'run1', 'records.jsonl'), recs)
    with open(os.path.join(tmp, 'pass.txt'), 'w') as f:
        f.write('\n'.join(ON_LIST) + '\n')
    cfg = {'schema': 'chargen-explorer/1', 'cache_root': os.path.join(tmp, 'cache'), 'flags_root': os.path.join(tmp, 'flags'),
           'old_name': 'Old (made up)', 'old_note': 'A made-up old set <with> a known defect',
           'sets': [one_set(tmp, 't1')], 'datasets': []}
    path = os.path.join(tmp, 'sets.json')
    with open(path, 'w') as f:
        json.dump(cfg, f)
    return path


def one_set(tmp, key):
    return {'key': key, 'name': 'Made-up set ' + key, 'note': 'for tests',
            'blocks': [{'key': 'dev', 'jobs': [os.path.join(tmp, 'jobs')], 'refs': os.path.join(tmp, 'refs'),
                        'pass': os.path.join(tmp, 'pass.txt')}]}


class PlacesTest(unittest.TestCase):
    def test_ids_are_replaced_where_an_id_stands(self):
        p = r3b.Places([PLACE, 'studio'])                       # one id is a plain word
        out = p.mask(f'{HDRI_CODE}\n{HDRI_ERR}\nBuild the person in studio light. cg.env.set_hdri(hdri_id="studio")')
        self.assertNotIn(PLACE, out)
        self.assertNotIn(NEAR, out)                             # a nearest list is replaced whole, known id or not
        self.assertIn('place_other', out)
        self.assertIn('in studio light', out)                   # the same word in a sentence stays
        self.assertNotIn('hdri_id="studio"', out)
        self.assertEqual(p.mask('a home with a studio'), 'a home with a studio')

    def test_an_id_without_quotes_in_the_capture_notes_is_replaced(self):
        p = r3b.Places([PLACE, 'studio'])
        out = p.mask(f'ref1 settings | hdri_id studio, rotation_deg 96.8 | Shoot sheet | hdri_id {PLACE}, strength 1 | hdri_id cellar, x')
        self.assertNotIn('hdri_id studio', out)
        self.assertNotIn(PLACE, out)
        self.assertIn('hdri_id place_other, x', out)                # unknown ids too: fail closed
        self.assertEqual(out.count('hdri_id place_'), 3)
        out = p.mask('Capture notes: The place is studio, turned by 96.8 degrees at strength 1.\n- place: studio, turned 96.8, strength 1\n'
                     '- place: a night scene (its name was not noted), turned 96.8\nThe place is a night scene whose name was not noted, turned by 5.')
        self.assertNotIn('studio', out)
        self.assertEqual(out.count('place_0'), 2)
        self.assertEqual(out.count('a night scene'), 2)             # the class wording stays as it is

    def test_a_listing_line_in_a_trace_is_replaced(self):
        p = r3b.Places([PLACE, 'studio'])                       # 26 Nov: a trace marks the tool's reply with '  > '
        text = ('print(h2)\n  > place 1: beach_mountain HDRI (env.set_hdri)\n  > studio: beach_mountain HDRI (env.set_hdri)\n'
                '  > studio: indoor HDRI\n> studio: indoor HDRI\nThe studio: a room built for the shoot')
        out = p.mask(text)
        self.assertNotIn('> studio', out)
        self.assertEqual(out.count('> place_0'), 3)
        self.assertIn('  > place 1: beach_mountain HDRI (env.set_hdri)\n', out)   # what the trace masked already stays
        self.assertIn('The studio: a room built for the shoot', out)             # not a listing line
        self.assertEqual(p.mask('  > notes: a plain line'), '  > notes: a plain line')

    def test_class_words_are_never_ids(self):
        p = r3b.Places(['none', 'hdri', 'place_012', PLACE])
        self.assertEqual(p.ids, [PLACE])

    def test_a_refused_word_gets_no_number(self):
        err = "ChargenError: env.set_hdri: hdri_id=\\'kitchen\\' is not in the catalogue (nearest: " + NEAR + ")"
        self.assertIn('!kitchen', r3b.Places.ids_in(err))
        p = r3b.Places([PLACE], rejected=['kitchen', 'bad_name_2k'])
        self.assertEqual(p.ids, [PLACE])
        out = p.mask('cg.env.set_hdri(hdri_id="kitchen")\n' + err + "\nhdri 'bad_name_2k' and a kitchen as the surroundings")
        self.assertIn('hdri_id="not_a_place"', out)
        self.assertIn("hdri_id=\\'not_a_place\\' is not in the catalogue", out)
        self.assertNotIn('bad_name_2k', out)
        self.assertNotIn(NEAR, out)
        self.assertIn('a kitchen as the surroundings', out)        # the word in a sentence stays

    def test_a_lamp_kind_that_is_also_an_id_stays_a_word(self):
        p = r3b.Places([PLACE, 'street_lamp'])
        text = 'Add a street_lamp light of 100 W. cg.env.add_light(kind="street_lamp") near the HDRI.'
        self.assertEqual(p.mask(text), text)                    # the lamp's name stays readable
        self.assertNotIn('street_lamp', p.mask('cg.env.set_hdri(hdri_id="street_lamp")'))   # the id position does not


class PlantedTest(unittest.TestCase):
    """Faults planted on purpose in a look-and-fix build, as the job's outcomes file names them."""
    CELLS = [{'pics': [], 'say': None, 'code': 'p1 = cg.measure.camera_pose(image="ref1")'},
             {'pics': ['a' * 64], 'say': None, 'code': 'cg.hair.remove()'},
             {'pics': ['b' * 64], 'say': 'The hair is missing.', 'code': 'cg.hair.grow_style(style="x")'},
             {'pics': ['c' * 64], 'say': None, 'code': 'cg.skin.set_tone(tone="T3_tan")'},
             {'pics': ['d' * 64], 'say': None, 'code': 'c1 = cg.measure.compare_colour(ref="ref1")'},
             {'pics': ['e' * 64], 'say': None, 'code': 'cg.skin.set_tone(tone="T2_medium")'}]

    def test_a_fault_and_a_slip_become_pairs(self):
        oracle = {'faults': [{'stage': 'looks', 'kind': 'hair_missing', 'call': 'hair.grow_style', 'cells': [1], 'fix_cell': 2}],
                  'slip': {'arg': 'tone', 'call': 'skin.set_tone', 'cell': 3, 'fixed': True, 'wrong': 'T3_tan'},
                  'reactive': {'skin_gaps': [11.06, 3.66]}}
        got = r3b.SetStore._planted(oracle, self.CELLS)
        self.assertEqual([(x['type'], x['wrong_cell'], x['fix_cell'], x['wrong_pic'][0], x['fixed_pic'][0]) for x in got],
                         [('fault', 2, 3, 'a', 'b'), ('slip', 4, 6, 'd', 'e')])     # the last picture before the fix
        self.assertEqual(got[0]['say'], 'The hair is missing.')
        self.assertEqual((got[1]['wrong_value'], got[1]['gaps'], got[1]['unfixed']), ('T3_tan', [11.06, 3.66], False))

    def test_a_slip_no_cell_sets_again_is_told_as_kept(self):
        oracle = {'slip': {'arg': 'tone', 'call': 'skin.set_tone', 'cell': 3, 'fixed': True, 'wrong': 'T3_tan'}}
        got = r3b.SetStore._planted(oracle, self.CELLS[:5])
        self.assertEqual([(x['unfixed'], x['fix_cell'], x['wrong_pic'][0], x['fixed_pic'][0]) for x in got], [(True, None, 'c', 'd')])
        self.assertEqual(r3b.SetStore._planted({}, self.CELLS), [])

    def test_a_slip_the_job_says_it_did_not_fix_counts_as_planted(self):
        # the outcomes file says fixed: false; a later cell with the same call is not taken as its fix
        oracle = {'slip': {'arg': 'tone', 'call': 'skin.set_tone', 'cell': 3, 'fixed': False, 'wrong': 'T3_tan'}}
        got = r3b.SetStore._planted(oracle, self.CELLS)
        self.assertEqual([(x['type'], x['kind'], x['unfixed'], x['fix_cell'], x['fixed_pic'][0]) for x in got],
                         [('slip', 'tone', True, None, 'e')])                 # shown with the end of the build
        self.assertEqual(r3b.FAULT_STAGES['tone'], 'Planted skin tone')       # one name for it


class SetStoreTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='explorer_sets_test_')
        cls.sets = r3b.Sets(r3b.load_config(build(cls.tmp)))
        cls.st = cls.sets.get('t1')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, True)

    def test_only_people_on_the_pass_list_exist(self):
        wall = self.st.wall()
        self.assertEqual(sorted(r['id'] for r in wall['rows']), list(ON_LIST))
        self.assertEqual({r['person'] for r in wall['recs']}, set(ON_LIST))
        everything = json.dumps([wall, self.st.model(), [self.st.person(p) for p in ON_LIST],
                                 [self.st.trace(r['id']) for r in wall['recs']]])
        self.assertNotIn(OFF_LIST, everything)
        self.assertIsNone(self.st.person(OFF_LIST))
        self.assertIsNone(self.st.image(f'ref.{OFF_LIST}.1'))
        self.assertIsNone(self.st.thumb(f'ref.{OFF_LIST}.1', 's'))
        self.assertNotIn(OFF_LIST, json.dumps(self.st.thumb_jobs()))
        self.assertNotIn(OFF_LIST, json.dumps(self.st.index()['images']))
        self.assertIsNotNone(self.st.image(f'ref.{ON_LIST[0]}.1'))

    def test_a_person_has_photos_and_both_examples(self):
        p = self.st.person(ON_LIST[0])
        self.assertEqual([r['key'] for r in p['refs']], [f'ref.{ON_LIST[0]}.1', f'ref.{ON_LIST[0]}.2'])
        self.assertEqual((p['full']['kind'], p['short']['kind']), ('full', 'short'))
        row = next(r for r in self.st.wall()['rows'] if r['id'] == ON_LIST[0])
        self.assertEqual(row['refs'], [r['key'] for r in p['refs']])
        self.assertTrue(self.st.image(row['built'])[0].startswith(b'\xff\xd8'))

    def test_place_ids_never_leave_the_reader(self):
        wall = self.st.wall()
        out = json.dumps([wall, [self.st.person(p) for p in ON_LIST], [self.st.trace(r['id']) for r in wall['recs']]])
        self.assertNotIn(PLACE, out)
        self.assertNotIn(NEAR, out)
        self.assertIn('place_', out)
        self.assertIn('studio light', out)

    def test_no_home_path_or_run_id_in_answers(self):
        out = json.dumps([self.st.wall(), self.st.person(ON_LIST[0])])
        for bad in (self.tmp, F.RUN, '/srv/'):
            self.assertNotIn(bad, out)

    def test_flags_are_stored_and_removed(self):
        pid = ON_LIST[1]
        self.assertIsNone(self.sets.flag('t1', {'person': OFF_LIST, 'on': True}))
        self.assertIsNone(self.sets.flag('t1', {'person': pid, 'picture': 'f' * 64, 'on': True}))
        self.assertIsNone(self.sets.flag('nope', {'person': pid, 'on': True}))
        got = self.sets.flag('t1', {'person': pid, 'on': True, 'note': 'pink box on the temple\x00'})
        self.assertEqual(got['flags'][pid]['note'], 'pink box on the temple')
        got = self.sets.flag('t1', {'person': pid, 'picture': f'ref.{pid}.2', 'on': True, 'note': 'x' * 5000})
        self.assertEqual(len(got['flags'][f'{pid}|ref.{pid}.2']['note']), r3b.NOTE_MAX)
        with open(os.path.join(self.tmp, 'flags', 'flags_t1.json')) as f:
            self.assertEqual(sorted(json.load(f)['flags']), sorted([pid, f'{pid}|ref.{pid}.2']))
        self.sets.flag('t1', {'person': pid, 'on': False})
        got = self.sets.flag('t1', {'person': pid, 'picture': f'ref.{pid}.2', 'on': False})
        self.assertEqual(got['flags'], {})
        with open(os.path.join(self.tmp, 'flags', 'flags_t1.log.jsonl')) as f:
            self.assertEqual(len(f.read().splitlines()), 4)     # the log keeps every change


def build_kept(tmp):
    """The made-up set again, as a finished set shown by its export: batch folder p01b02, an export that kept
    A's full build and B's short task (and names a person who is not on the pass list), an adult-read file that
    fails B's full build although the export lists it, and one picture of a kept row."""
    build(tmp)
    os.rename(os.path.join(tmp, 'jobs', 'b01'), os.path.join(tmp, 'jobs', 'p01b02'))
    rdir = os.path.join(tmp, 'jobs', 'p01b02', 'run1')
    with open(os.path.join(rdir, 'records.jsonl')) as f:
        recs = [json.loads(ln) for ln in f]
    by = {(r['meta']['person_id'], r['task']['kind']): r for r in recs}
    a, b = ON_LIST
    exported = [by[a, 'full'], by[b, 'edit'], by[b, 'full'], by[OFF_LIST, 'full']]
    rows, keep = [], {}
    for r in exported:
        tid = r['meta']['runner']['task_id']
        rows.append({'id': tid, 'run': 'run1', 'kind': r['task']['kind'], 'family': r['task']['family'], 'recovery': None,
                     'person_id': r['meta']['person_id'], 'turns': r['turns'], 'n_tokens': 900, 'n_loss_tokens': 90})
        keep[f'run1|{tid}'] = {'verdict': 'PASS', 'picture': r['meta']['runner']['final_front']['sha256']}
        for t in r['turns']:
            shas = [it['sha256'] for it in (t['content'] if isinstance(t['content'], list) else []) if it.get('type') == 'image']
            for sha in shas + [im['sha256'] for c in t.get('calls') or [] for im in c['result']['images']]:
                dst = os.path.join(tmp, 'export', 'images', sha + '.jpg')
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy(os.path.join(rdir, 'images', sha + '.jpg'), dst)
    keep[f'run1|{by[b, "full"]["meta"]["runner"]["task_id"]}']['verdict'] = 'FAIL'          # the second lock
    shown = by[b, 'edit']['turns'][2]['calls'][0]['result']['images'][0]['sha256']
    keep['run1|another'] = {'verdict': 'FAIL', 'picture': shown}                    # a failed picture a kept row names
    F.jl(os.path.join(tmp, 'export', 'train.jsonl'), rows)
    with open(os.path.join(tmp, 'export', 'final_stats.json'), 'w') as f:
        json.dump({'split': 'train', 'read': {'full': 3, 'short': 3}, 'kept': {'all': 2, 'full': 1, 'short': 1}, 'people': 2,
                   'dropped': {'dropped_adult_read': 4, 'dropped_adult_read.full': 2, 'dropped_adult_read.short': 2}}, f)
    with open(os.path.join(tmp, 'keep.json'), 'w') as f:
        json.dump({'examples': keep}, f)
    for pid in (a, OFF_LIST):
        os.makedirs(os.path.join(tmp, 'draw', pid))
        with open(os.path.join(tmp, 'draw', pid, 'state.json'), 'w') as f:
            json.dump({'base': {'presets': ['Zora', 'Abel'], 'weights': [0.7, 0.3]}, 'nearest_preset': 'Zora',
                       'offset': {'basis_presets': ['Abel', 'Mira', 'Zora']}}, f)
        with open(os.path.join(tmp, 'draw', pid, 'target.json'), 'w') as f:
            json.dump({'seed': 7, 'shots': []}, f)
    one = one_set(tmp, 'k1')
    one['kept_only'] = True
    one['blocks'][0].update(key='trn_a', export=os.path.join(tmp, 'export'), keep=[os.path.join(tmp, 'keep.json')],
                            draw=os.path.join(tmp, 'draw'))
    path = os.path.join(tmp, 'kept.json')
    with open(path, 'w') as f:
        json.dump({'schema': 'chargen-explorer/1', 'cache_root': os.path.join(tmp, 'cache'), 'sets': [one], 'datasets': []}, f)
    return path, by, shown


class KeptOnlyTest(unittest.TestCase):
    """A finished set shown as its export: nothing the export dropped exists for the reader."""
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='explorer_sets_test_')
        path, cls.by, cls.shown = build_kept(cls.tmp)
        cls.st = r3b.Sets(r3b.load_config(path)).get('k1')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, True)

    def test_only_kept_examples_of_people_on_the_list_exist(self):
        a, b = ON_LIST
        wall = self.st.wall()
        self.assertEqual(sorted((r['person'], r['kind']) for r in wall['recs']), [(a, 'full'), (b, 'short')])
        self.assertEqual(sorted(r['id'] for r in wall['rows']), [a, b])
        self.assertEqual({r['id']: r['block'] for r in wall['rows']}, {a: 'train', b: 'train'})
        self.assertEqual(self.st.index()['evidence']['lock_fail'], 1)          # B's full build: in the export, read FAIL
        out = json.dumps([wall, [self.st.person(p) for p in ON_LIST], [self.st.trace(r['id']) for r in wall['recs']]])
        self.assertNotIn(OFF_LIST, out)
        self.assertIsNone(self.st.person(OFF_LIST))
        for pid, kind in ((a, 'edit'), (b, 'full'), (OFF_LIST, 'full')):          # dropped: no address answers
            tid = self.by[pid, kind]['meta']['runner']['task_id']
            self.assertIsNone(self.st.trace(f'trn_a.0.p01b02.{tid}'))
            self.assertNotIn(tid, out)
            for t in self.by[pid, kind]['turns']:
                for c in t.get('calls') or []:
                    for im in c['result']['images']:
                        self.assertIsNone(self.st.image(im['sha256']))
                        self.assertIsNone(self.st.thumb(im['sha256'], 's'))
            self.assertIsNone(self.st.image(self.by[pid, kind]['meta']['runner']['final_front']['sha256']))

    def test_pictures_come_from_the_export_and_pass_the_adult_read(self):
        a, b = ON_LIST
        images = self.st.index()['images']
        ren = self.by[a, 'full']['turns'][2]['calls'][0]['result']['images'][0]['sha256']
        self.assertEqual(images[ren], os.path.join(self.tmp, 'export', 'images', ren + '.jpg'))
        self.assertIn(self.by[a, 'full']['meta']['runner']['final_front']['sha256'], images)      # read PASS, exactly it
        self.assertNotIn(self.by[b, 'edit']['meta']['runner']['final_front']['sha256'], images)   # a short task's: unread
        self.assertNotIn(self.shown, images)             # the adult read failed this picture in another example
        self.assertEqual(self.st.index()['evidence']['fail_pics_hidden'], 1)
        self.assertNotIn(self.shown, json.dumps([self.st.wall(), self.st.person(b)]))
        row = next(r for r in self.st.wall()['rows'] if r['id'] == b)
        self.assertEqual((row['built'], row['built_kind']), (None, None))     # short tasks only, nothing to show: a text tile
        self.assertFalse(any(self.shown in j['src'] for j in self.st.thumb_jobs()))

    def test_the_counts_of_what_was_left_out_and_no_preset_names(self):
        wall = self.st.wall()
        d = wall['evidence']['dropped']
        self.assertEqual((d[0]['part'], d[0]['kept']['all'], d[0]['dropped']['dropped_adult_read']), ('train', 2, 4))
        row = next(r for r in wall['rows'] if r['id'] == ON_LIST[0])
        self.assertEqual(row['bases'], [[3, 0.7], [1, 0.3]])                  # numbers in name order: Abel, Mira, Zora
        out = json.dumps([wall, self.st.person(ON_LIST[0])])
        for name in ('Zora', 'Abel', 'Mira'):
            self.assertNotIn(name, out)
        self.assertEqual(self.st.person(ON_LIST[0])['face']['nearest'], 3)


class OtherPlaceTest(unittest.TestCase):
    """A kept full build that stands in another place than its photo is shown and marked, never hidden; a person
    with short tasks only is shown by the head a short task starts from."""
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='explorer_sets_test_')
        path, cls.by, cls.shown = build_kept(cls.tmp)
        with open(os.path.join(cls.tmp, 'draw', ON_LIST[0], 'target.json'), 'w') as f:        # the photo's place
            json.dump({'seed': 7, 'shots': [], 'env': {'record': {'hdri_id': NEAR}}}, f)
        with open(os.path.join(cls.tmp, 'keep.json')) as f:
            keep = json.load(f)
        del keep['examples']['run1|another']                    # here the short task's picture passed its read
        with open(os.path.join(cls.tmp, 'keep.json'), 'w') as f:
            json.dump(keep, f)
        cls.st = r3b.Sets(r3b.load_config(path)).get('k1')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, True)

    def test_the_build_in_another_place_is_marked_not_trained_on(self):
        a, b = ON_LIST
        wall = self.st.wall()
        rows = {r['id']: r for r in wall['rows']}
        self.assertEqual((rows[a]['out'], rows[b]['out']), ('place_other', None))
        self.assertNotEqual(rows[a]['place_end'], rows[a]['place'])           # two place numbers, no ids
        self.assertIsNone(rows[b]['place_end'])
        self.assertEqual(sorted((r['kind'], r['out']) for r in wall['recs']), [('full', 'place_other'), ('short', None)])
        self.assertIn('did not name the place', wall['out_words']['place_other'])
        full = next(r for r in wall['recs'] if r['kind'] == 'full')
        self.assertEqual(self.st.trace(full['id'])['out'], 'place_other')     # still viewable
        self.assertEqual(self.st.person(a)['light']['place_end'], rows[a]['place_end'])
        out = json.dumps([wall, self.st.person(a), self.st.trace(full['id'])])
        self.assertNotIn(PLACE, out)
        self.assertNotIn(NEAR, out)

    def test_a_person_with_short_tasks_only_is_shown_by_a_start_head(self):
        b = ON_LIST[1]
        row = next(r for r in self.st.wall()['rows'] if r['id'] == b)
        self.assertEqual((bool(row['full']), row['built_kind'], row['built']), (False, 'start', self.shown))
        self.assertIsNotNone(self.st.image(row['built']))


RA_LIGHT_NO = ('not_measured l1\nlight: the face shading in ref1 does not fit one key light well enough to read it; '
               'the light is not measured in this image\n')
RA_SAY = 'The light here is harder than in the photo.'
RA_PHASES = ['look', 'shot', 'place_next', 'face_measure', 'face_edit', 'expr', 'last_look']


def build_round_a(tmp, trace=True):
    """A made-up Round A set: one person, no pass list (the adult check ended on 23 Nov), a full build whose task
    left framing, light and the place out, with a refused light measure, a place look-up page, a place-fit cell, a
    shape compare without rows, a refused colour compare, an expression cell and a last look in its own scene."""
    pid, task, run = 'dev50007', 'ra_full_000', 'run-ra.b01'
    pic = lambda n: F.sha(F.JPEG + n.encode())
    cells = [
        (None, 'p1 = cg.measure.camera_pose(image="ref1")\ntry:\n    l1 = cg.measure.light(image="ref1")\nexcept cg.ChargenError as e:\n'
               '    l1 = None\n    print(\'not_measured\', \'l1\')\n    print(e)\nh = cg.find(kind="hdri", query="park nature")\nprint(h)',
         RA_LIGHT_NO + f'{PLACE}: park_nature HDRI (env.set_hdri)\n{NEAR}: park_nature HDRI (env.set_hdri)\n'
         '...: 12 more; the next ones: cg.find(kind="hdri", query="park nature", page=2)\n[cell 1 ok]', None),
        (None, 'cg.camera.set_view(pitch_deg=1.0, yaw_deg=p1["yaw_deg"])\ncg.camera.set_framing(face_frac=min(0.7, p1["face_frac"]))\n'
               f'cg.env.set_hdri(hdri_id="{PLACE}")\nrh = cg.render(views=["front"], tier="P1")\ncg.show(*rh)', '[cell 2 ok]', ('front', 'own1')),
        (RA_SAY, f'cg.env.set_hdri(hdri_id="{NEAR}")\nrn0 = cg.render(views=["front"], tier="P1")\ncg.show(*rn0)', '[cell 3 ok]', ('front', 'own2')),
        (None, 'rf = cg.render(views=["match:ref1"], tier="P1")\ns = cg.measure.compare_shape(refs=["ref1"], renders=rf)\nprint(s)',
         'compare_shape ref1 vs r3: no row\nnot measured on this reference (the lips are apart): chin_height, philtrum_length; '
         'these rows need a reference with the mouth at rest\n[cell 4 ok]', ('match:ref1', 'm1')),
        (None, 'cg.face.adjust_jaw_width(delta_mm=1.0)\nrf1 = cg.render(views=["match:ref1"], tier="P1")\ntry:\n'
               '    c1 = cg.measure.compare_colour(ref="ref1", render=rf1[0], region="cheeks")\nexcept cg.ChargenError as e:\n    c1 = None',
         'not_measured c1\ncompare_colour: the light of ref1 was not noted, so its colours cannot be compared with a render; '
         'nothing was measured\n[cell 5 ok]', ('match:ref1', 'm2')),
        (None, 'cg.expr.set(name="smile_teeth", intensity=0.6)\nrx = cg.render(views=["match:ref1"], tier="P1")\ncg.show(*rx)',
         '[cell 6 ok]', ('match:ref1', 'm3')),
        (None, 'rz = cg.render(views=["front"], tier="P1")\ncg.show(*rz)', '[cell 7 ok]', ('front', 'own3'))]
    refs = [pic('ref1'), pic('ref2')]
    turns = [{'role': 'user', 'content': [
        {'type': 'text', 'text': f'Build the person.\nCapture notes: The place was not noted. The framing was not noted.\nBudget: 24.'},
        {'type': 'image', 'size': [768, 1024], 'sha256': refs[0]}, {'type': 'image', 'size': [768, 1024], 'sha256': refs[1]}]}]
    for say, code, reply, im in cells:
        turns.append({'role': 'assistant', 'content': say or '', 'calls': [{'name': 'python', 'args': {'code': code}, 'result': {
            'text': reply, 'ok': True, 'images': [{'image_id': im[1], 'size': [384, 512], 'view': im[0], 'tier': 'P1', 'sha256': pic(im[1])}] if im else []}}]})
    turns.append({'role': 'assistant', 'content': '', 'calls': [{'name': 'submit', 'args': {}, 'result': {'text': 'submit: over.', 'images': [], 'ok': True}}]})
    rec, _ = F.record(task, pid)
    rec['turns'] = turns
    rdir = os.path.join(tmp, 'jobs', 'b01', run)
    F.jl(os.path.join(rdir, 'records.jsonl'), [rec])
    reactive = {'unknown': ['framing', 'light'], 'place_mode': 'kind', 'place_light': 'agree', 'place_tries': 1, 'place_turns': 0,
                'shape': 'none', 'face_unmeasured': ['chin_height', 'philtrum_length'], 'colour_refused': 1}
    F.jl(os.path.join(tmp, 'jobs', 'b01', 'job', 'outcomes.jsonl'), [{'task_id': task, 'outcome': 'written', 'oracle': {'reactive': reactive}}])
    if trace:
        F.jl(os.path.join(tmp, 'jobs', 'b01.trace.jsonl'), [x for ph, c in zip(RA_PHASES, cells) for x in (
            {'cell': 0, 'phase': ph, 'retry': False, 'code': c[1]}, {'answer': True, 'text': c[2]})])
    os.makedirs(os.path.join(tmp, 'export', 'images'))
    for n in ['ref1', 'ref2'] + [c[3][1] for c in cells if c[3]]:
        with open(os.path.join(tmp, 'export', 'images', pic(n) + '.jpg'), 'wb') as f:
            f.write(F.JPEG + n.encode())
    F.jl(os.path.join(tmp, 'export', 'val.jsonl'), [{'id': task, 'run': run, 'kind': 'full', 'family': 'full_episode', 'recovery': None,
                                                     'person_id': pid, 'turns': turns, 'n_tokens': 900, 'n_loss_tokens': 90}])
    with open(os.path.join(tmp, 'export', 'export_stats.json'), 'w') as f:
        json.dump({'r3b': {'ra.full_read': 1, 'ra.unknown.framing': 1, 'ra.unknown.light': 1, 'ra.place.kind': 1,
                           'ra.place_light.agree': 1, 'ra.place_tried_another': 1, 'ra.place_kind_other_place': 1,
                           'ra.face_rows_from.none': 1, 'ra.colour_compare_refused': 1, 'ra.kept_without_cheek_reading': 1,
                           'ra.kept_not_measured.light': 1, 'ra.kept_not_measured.compare_colour': 2, 'adult_keep_files': 0},
                   'limits': ['In builds with framing not noted the looks use the match view.']}, f)
    os.makedirs(os.path.join(tmp, 'draw', pid))
    with open(os.path.join(tmp, 'draw', pid, 'target.json'), 'w') as f:
        json.dump({'seed': 7, 'env': {'class': 'park_nature', 'source': 'hdri', 'record': {'hdri_id': PLACE}}, 'shots': [
            {'ref': 'ref1', 'pilot_name': 's1_front_x', 'expression': 'jaw_8mm', 'slots': {
                'camera.set_view': {'yaw_deg': 28.5, 'pitch_deg': 1.0, 'roll_deg': 3.0}, 'camera.set_lens': {'focal_mm': 65.0},
                'camera.set_framing': {'face_frac': 0.3, 'face_y': 0.45, 'offset_x': -0.2}}},
            {'ref': 'ref2', 'pilot_name': 's4_front2_x', 'expression': 'smile_teeth', 'expr': {'calls': [['expr.set', {'name': 'smile_teeth', 'intensity': 0.6}]]},
             'slots': {'camera.set_view': {'yaw_deg': 0.0, 'pitch_deg': 0.0, 'roll_deg': 0.0}}}]}, f)
    for n in (1, 2):
        path = os.path.join(tmp, 'refs', pid, f'ref{n}.png')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            f.write(F.PNG + pid.encode())
    one = {'key': 'ra1', 'name': 'Made-up Round A set', 'kept_only': True, 'format': 'round_a', 'blocks': [{
        'key': 'dev', 'jobs': [os.path.join(tmp, 'jobs')], 'refs': os.path.join(tmp, 'refs'), 'draw': os.path.join(tmp, 'draw'),
        'export': os.path.join(tmp, 'export')}]}
    path = os.path.join(tmp, 'ra.json')
    with open(path, 'w') as f:
        json.dump({'schema': 'chargen-explorer/1', 'cache_root': os.path.join(tmp, 'cache'), 'sets': [one], 'datasets': []}, f)
    return path, pid, pic


class RoundATest(unittest.TestCase):
    """A Round A set (config "format": "round_a", no pass list): the build's own last view is the headline, a match
    view is never it; what the task left out, the refusals and what the script did next, the place look-up and fit
    and the expression cells are read from the job's notes and the cells' replies; place ids stay hidden."""
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='explorer_sets_test_')
        cls.path, cls.pid, pic = build_round_a(cls.tmp)
        cls.pic = staticmethod(pic)
        cls.st = r3b.Sets(r3b.load_config(cls.path)).get('ra1')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, True)

    def test_a_set_without_a_pass_list_needs_its_export(self):
        with open(self.path) as f:
            cfg = json.load(f)
        self.assertEqual(r3b.load_config(self.path)['sets'][0]['format'], 'round_a')
        cfg['sets'][0]['kept_only'] = False
        bad = os.path.join(self.tmp, 'bad.json')
        with open(bad, 'w') as f:
            json.dump(cfg, f)
        self.assertRaises(ValueError, r3b.load_config, bad)
        wall = self.st.wall()
        self.assertEqual((wall['format'], wall['adult_check'], [r['id'] for r in wall['rows']]), ('round_a', False, [self.pid]))

    def test_the_seen_face_gap_table_and_photos_from_a_second_folder(self):
        tmp = tempfile.mkdtemp(prefix='explorer_sets_test_')
        self.addCleanup(shutil.rmtree, tmp, True)
        path, pid, _ = build_round_a(tmp)
        st = r3b.Sets(r3b.load_config(path)).get('ra1')
        self.assertEqual((st.wall()['rows'][0]['seen_end'], st.person(pid)['seen']), (None, None))    # no table: nothing shown
        with open(path) as f:
            cfg = json.load(f)
        os.makedirs(os.path.join(tmp, 'refs_start'))
        os.rename(os.path.join(tmp, 'refs', pid), os.path.join(tmp, 'refs_start', pid))
        cfg['sets'][0]['blocks'][0]['refs_more'] = [os.path.join(tmp, 'refs_start')]
        with open(path, 'w') as f:
            json.dump(cfg, f)
        with open(os.path.join(tmp, 'export', 'seen_face_gap.json'), 'w') as f:
            json.dump({'schema': 'seen-face-gap/1', 'block': 'dev', 'points': 12851, 'unit': 'mm', 'people': {
                pid: {'task_id': 'ra_full_000', 'start_front': 1.2094, 'built_front': 0.851, 'start_3d': 1.591, 'built_3d': 'x',
                      'face_edits': 20}, 'dev59999': {'start_front': 1.0, 'built_front': 0.5}}}, f)
        st = r3b.Sets(r3b.load_config(path)).get('ra1')
        row, one = st.wall()['rows'][0], st.person(pid)
        self.assertEqual((row['seen_start'], row['seen_end'], row['n_refs']), (1.209, 0.851, 2))     # photos from the second folder
        self.assertEqual(one['seen'], {'start_front': 1.209, 'built_front': 0.851, 'start_3d': 1.591, 'built_3d': None,
                                       'face_edits': 20, 'points': 12851})
        self.assertEqual(len(st.wall()['rows']), 1)                                                  # a row of the table adds no person

    def test_a_person_whose_only_example_was_dropped_is_shown_marked(self):
        tmp = tempfile.mkdtemp(prefix='explorer_sets_test_')
        self.addCleanup(shutil.rmtree, tmp, True)
        path, pid, _ = build_round_a(tmp)
        os.makedirs(os.path.join(tmp, 'draw', 'dev50008'))              # drawn, never built: does not appear
        with open(os.path.join(tmp, 'export', 'val.jsonl'), 'w') as f:  # the export kept nothing of this person
            f.write('')
        st = r3b.Sets(r3b.load_config(path)).get('ra1')
        rows = st.wall()['rows']
        self.assertEqual([(r['id'], bool(r['dropped']), r['full']) for r in rows], [(pid, True, None)])
        self.assertEqual(sum(1 for r in st.index()['recs'].values() if not r.get('dropped')), 0)

    def test_the_headline_is_the_last_own_view(self):
        row = self.st.wall()['rows'][0]
        self.assertEqual((row['built_kind'], row['built']), ('own', self.pic('own3')))
        self.assertEqual((row['out'], row['cam']), (None, None))               # a place not noted is no reason to set aside
        self.assertNotEqual(row['place_end'], row['place'])
        ra = row['ra']
        self.assertEqual((ra['unknown'], ra['place'], ra['same_place'], ra['place_tries']), (['framing', 'light', 'place'], 'kind', False, 1))
        self.assertEqual((ra['n_own'], ra['n_match'], ra['photo_expr']), (3, 3, ['jaw open 8 mm', 'smile showing teeth']))
        self.assertEqual(ra['refused'], ['colour_light_unknown', 'light_no_key', 'shape_mouth'])

    def test_cells_say_their_phase_refusals_and_what_came_next(self):
        p = self.st.person(self.pid)
        calls = [c for s in p['full']['steps'] for c in s['calls'] if c['tool'] == 'python']
        self.assertEqual([c['ra']['phase'] for c in calls], RA_PHASES)
        self.assertEqual(calls[0]['ra']['lookup'], {'cell': 1, 'query': 'park nature', 'page': 1, 'listed': 2, 'more': 12})
        light, shape, colour = calls[0]['ra']['refused'][0], calls[3]['ra']['refused'][0], calls[4]['ra']['refused'][0]
        self.assertEqual((light['measure'], light['on'], light['key']), ('light', 1, 'light_no_key'))
        self.assertIn('No later cell uses a number', light['next'])
        self.assertEqual((shape['key'], shape['rows']), ('shape_mouth', ['chin_height', 'philtrum_length']))
        self.assertIn('not edited', shape['next'])
        self.assertIn('writes no colour fix', colour['next'])
        self.assertEqual(calls[5]['ra']['expr'], [{'cell': 6, 'call': 'set', 'args': 'name="smile_teeth", intensity=0.6'}])
        self.assertEqual(p['shots'][0]['roll'], 3.0)
        self.assertEqual(p['shots'][1]['expr'], {'name': 'smile_teeth', 'words': 'smile showing teeth', 'strength': 0.6})
        self.assertIsNone(p['full']['out'])
        out = json.dumps([self.st.wall(), p, self.st.trace(p['full']['id'])])
        self.assertNotIn(PLACE, out)
        self.assertNotIn(NEAR, out)
        self.assertIn('place_00', out)

    def test_phases_are_read_from_the_code_when_no_trace_file_exists(self):
        row = next(r for r in self.st.index()['recs'].values() if r['kind'] == 'full')
        raw = self.st._raw(row)
        cells = [{'code': c['args']['code'], 'say': t['content'] or None} for t in raw['turns'][1:] for c in t['calls'] if c['name'] == 'python']
        self.assertEqual(r3b.ra_phases([], cells), RA_PHASES)
        self.assertEqual(r3b.ra_phases([{'phase': 'skin', 'code': cells[0]['code']}], cells)[0], 'skin')     # the trace wins

    def test_the_set_summary_counts_the_builds_and_compares_the_stats_file(self):
        a = self.st.wall()['evidence']['ra']
        self.assertEqual((a['builds'], a['unknown']), (1, {'framing': 1, 'lens': 0, 'light': 1, 'pitch': 0, 'place': 1, 'none': 0, 'nothing': 0}))
        self.assertEqual(a['place'], {'given': 0, 'studio': 0, 'words': 0, 'kind': 1})
        self.assertEqual((a['fit']['light'], a['fit']['another'], a['fit']['other_place']), ({'agree': 1}, 1, 1))
        self.assertEqual(sorted(x['key'] for x in a['refusals']), ['colour_light_unknown', 'light_no_key', 'shape_mouth'])
        self.assertEqual((a['shape'], a['colour']), ({'none': 1}, {'refused': 1, 'no_cheek': 1}))
        self.assertEqual(a['expr']['photos'][0], {'photo': 1, 'n': 1, 'rest': 0, 'by': {'jaw open 8 mm': 1}})
        self.assertEqual((a['expr']['cells'], a['pictures'], a['limit_builds']), (1, {'own': 3, 'match': 3}, 1))
        self.assertEqual(a['limits'], ['In builds with framing not noted the looks use the match view.'])
        self.assertEqual(a['differs'], [{'key': 'ra.kept_not_measured.compare_colour', 'here': 1, 'file': 2}])   # the file's own slip

RB_PHASES = ['look', 'shot', 'face_read', 'face_read2', 'face_set', 'face_measure', 'expr', 'last_look']
RB_TRY = 'try:\n    {v} = cg.measure.face_points(image="{r}")\n    print({v})\nexcept cg.ChargenError as e:\n    {v} = None\n' \
         "    print('not_measured', '{v}')\n    print(e)"


def build_round_b(tmp):
    """A made-up Round A set with the Round B parts: person A's kept full build (the camera tilt and the lamps not
    noted, a light reading that gives a side only, the face read-out refused on photo 1 and answered on photo 2,
    the controls set, photo 2's expression in the last picture) and person B's full build that the export dropped
    (no place noted and a light unlike the photo's), beside B's kept short task."""
    a, b, run = 'dev50008', 'dev50009', 'run-rb.b01'
    pic = lambda n: F.sha(F.JPEG + n.encode())
    cells_a = [
        (None, 'p1 = cg.measure.camera_pose(image="ref1")\ntry:\n    l1 = cg.measure.light(image="ref1")\n    print(l1)\n'
               'except cg.ChargenError as e:\n    l1 = None\nprint(p1)',
         'light ref1: key_az_deg=None key_el_deg=None key_fill_ratio=None fit_r2=0.41 key_side=left\n'
         'camera_pose ref1: yaw_deg=3 pitch_deg=7.5 roll_deg=0\n[cell 1 ok]', None),
        (None, 'cg.camera.set_view(pitch_deg=min(30.0, max(-30.0, p1["pitch_deg"])), yaw_deg=p1["yaw_deg"])\ncg.env.clear_lights()\n'
               'cg.env.add_light(kind="softbox", azimuth_deg=45.0, power_w=100.0)\nrh = cg.render(views=["front"], tier="P1")\ncg.show(*rh)',
         '[cell 2 ok]', ('front', 'b_own1')),
        (None, RB_TRY.format(v='fp', r='ref1'), 'not_measured fp\nface_points: the face in ref1 is not at rest (lips apart, a smile or '
         'lowered lids); the read-out was fitted on faces at rest\n[cell 3 ok]', None),
        (None, RB_TRY.format(v='fp2', r='ref2'), 'face_points ref2: d[name][key]; numbers: edit_mm se_mm\nchin_width: 1.09 1.07\n'
         'nose_width: -0.45 0.32\n[cell 4 ok]', None),
        (None, 'cg.face.adjust_chin_width(delta_mm=fp2["chin_width"]["edit_mm"])\ncg.face.adjust_nose_width(delta_mm=fp2["nose_width"]["edit_mm"])',
         '[cell 5 ok; 2 calls logged (face 2)]', None),
        (None, 'rf = cg.render(views=["match:ref1"], tier="P2")\ns = cg.measure.compare_shape(refs=["ref1"], renders=rf)\nprint(s)\ncg.show(*rf)',
         'compare_shape ref1 vs r2: d[name][key]; numbers: target_mm se_mm current_mm form\nchin_height: 36 4 36.5 pair\n[cell 6 ok]',
         ('match:ref1', 'b_m1')),
        (None, 'cg.expr.set(name="smile", intensity=0.8)\nrx = cg.render(views=["match:ref2"], tier="P1")\ncg.show(*rx)', '[cell 7 ok]',
         ('match:ref2', 'b_m2')),
        (None, 'rz = cg.render(views=["front"], tier="P1")\ncg.show(*rz)', '[cell 8 ok]', ('front', 'b_own2'))]
    cells_b = [
        (None, 'p1 = cg.measure.camera_pose(image="ref1")\nh = cg.find(kind="hdri", query="park nature")\nprint(h)',
         f'{PLACE}: park_nature HDRI (env.set_hdri)\n{NEAR}: park_nature HDRI (env.set_hdri)\n[cell 1 ok]', None),
        (None, f'cg.camera.set_view(pitch_deg=1.0, yaw_deg=p1["yaw_deg"])\ncg.env.set_hdri(hdri_id="{NEAR}")\n'
               'rh = cg.render(views=["front"], tier="P1")\ncg.show(*rh)', '[cell 2 ok]', ('front', 'd_own1')),
        (None, 'rz = cg.render(views=["front"], tier="P1")\ncg.show(*rz)', '[cell 3 ok]', ('front', 'd_own2'))]

    def turns_of(cells, note):
        refs = [pic('ref1'), pic('ref2')]
        out = [{'role': 'user', 'content': [{'type': 'text', 'text': f'Build the person.\nCapture notes: {note}\nBudget: 24.'},
                                            {'type': 'image', 'size': [768, 1024], 'sha256': refs[0]},
                                            {'type': 'image', 'size': [768, 1024], 'sha256': refs[1]}]}]
        for say, code, reply, im in cells:
            out.append({'role': 'assistant', 'content': say or '', 'calls': [{'name': 'python', 'args': {'code': code}, 'result': {
                'text': reply, 'ok': True, 'images': [{'image_id': im[1], 'size': [384, 512], 'view': im[0], 'tier': 'P1',
                                                       'sha256': pic(im[1])}] if im else []}}]})
        out.append({'role': 'assistant', 'content': '', 'calls': [{'name': 'submit', 'args': {}, 'result': {'text': 'submit: over.', 'images': [], 'ok': True}}]})
        return out
    rec_a, _ = F.record('rb_full_000', a)
    rec_a['turns'] = turns_of(cells_a, 'camera pitch: not noted. lights: not noted.')
    rec_b, _ = F.record('rb_full_001', b)
    rec_b['turns'] = turns_of(cells_b, 'The place was not noted.')
    rec_s, pics_s = F.record('rb_short_000', b, kind='small', family='plain_words')
    rdir = os.path.join(tmp, 'jobs', 'b01', run)
    F.jl(os.path.join(rdir, 'records.jsonl'), [rec_a, rec_b, rec_s])
    os.makedirs(os.path.join(rdir, 'images'))
    for n in ('d_own1', 'd_own2'):                       # the dropped build's pictures exist in the job folder only
        with open(os.path.join(rdir, 'images', pic(n) + '.jpg'), 'wb') as f:
            f.write(F.JPEG + n.encode())
    F.jl(os.path.join(tmp, 'jobs', 'b01', 'job', 'outcomes.jsonl'), [
        {'task_id': 'rb_full_000', 'outcome': 'written', 'oracle': {'reactive': {
            'unknown': ['light', 'pitch'], 'place_mode': 'given', 'pitch': 'read', 'key_light': True, 'key_light_by': 'side',
            'readout': 'ref2', 'readout_rows': 2, 'shape': 'ref1', 'colour_refused': 0}}},
        {'task_id': 'rb_full_001', 'outcome': 'written', 'oracle': {'reactive': {
            'unknown': [], 'place_mode': 'kind', 'place_light': 'differ', 'place_tries': 0, 'place_turns': 0, 'pitch': None,
            'key_light': None, 'key_light_by': None, 'readout': 'none', 'readout_rows': 0, 'shape': 'ref1', 'colour_refused': 0}}}])
    os.makedirs(os.path.join(tmp, 'export', 'images'))
    for n in ['ref1', 'ref2'] + [c[3][1] for c in cells_a if c[3]]:
        with open(os.path.join(tmp, 'export', 'images', pic(n) + '.jpg'), 'wb') as f:
            f.write(F.JPEG + n.encode())
    for k, v in pics_s.items():
        with open(os.path.join(tmp, 'export', 'images', k + '.jpg'), 'wb') as f:
            f.write(v)
    F.jl(os.path.join(tmp, 'export', 'val.jsonl'), [
        {'id': 'rb_full_000', 'run': run, 'kind': 'full', 'family': 'full_episode', 'recovery': None, 'person_id': a,
         'turns': rec_a['turns'], 'n_tokens': 900, 'n_loss_tokens': 90},
        {'id': 'rb_short_000', 'run': run, 'kind': 'small', 'family': 'plain_words', 'recovery': None, 'person_id': b,
         'turns': rec_s['turns'], 'n_tokens': 300, 'n_loss_tokens': 30}])
    ctl = lambda name, err: {'control': name, 'held_out_error_sd_mm': err, 'held_out_bias_mm': 0.0, 'spread_sd_mm': 2 * err, 'fit_r2': 0.5}
    with open(os.path.join(tmp, 'export', 'export_stats.json'), 'w') as f:
        json.dump({'r3b': {'ra.full_read': 2, 'ra.unknown.light': 1, 'ra.unknown.pitch': 1, 'ra.unknown.none': 1, 'ra.place.given': 1,
                           'ra.place.kind': 1, 'ra.place_light.differ': 1, 'ra.place_kind_other_place': 1, 'ra.face_rows_from.ref1': 2,
                           'ra.face_edit_from.ref2': 1, 'ra.face_edit_from.none': 1, 'ra.kept_not_measured.face_points': 1,
                           'ra.kept_without_cheek_reading': 2, 'full_dropped_place_light_differs': 1},
                   'face_edits': {'fitted_on_people': 20, 'held_out_people': 5, 'kept_full_builds_by_photo_read': {'ref2': 1},
                                  'edited_from_the_photo': [ctl('chin_width', 1.01), ctl('nose_width', 0.3)],
                                  'left_at_the_start': [ctl('jaw_width', 0.11)], 'kept_full_builds_without_a_face_edit': 0}}, f)
    with open(os.path.join(tmp, 'export', 'final_stats.json'), 'w') as f:
        json.dump({'split': 'dev', 'read': {'full': 2, 'short': 1}, 'kept': {'all': 2, 'full': 1, 'short': 1}, 'people': 2,
                   'dropped': {'full_dropped_place_light_differs': 1, 'full_dropped_measure_or_cell': 1}}, f)
    for pid in (a, b):
        os.makedirs(os.path.join(tmp, 'draw', pid))
        with open(os.path.join(tmp, 'draw', pid, 'target.json'), 'w') as f:
            json.dump({'seed': 7, 'env': {'class': 'park_nature', 'source': 'hdri', 'record': {'hdri_id': PLACE}}, 'shots': [
                {'ref': 'ref1', 'pilot_name': 's1_front_x', 'expression': 'neutral', 'slots': {
                    'camera.set_view': {'yaw_deg': 3.0, 'pitch_deg': 7.0, 'roll_deg': 0.0}, 'camera.set_lens': {'focal_mm': 65.0},
                    'camera.set_framing': {'face_frac': 0.3, 'face_y': 0.45, 'offset_x': 0.0}}},
                {'ref': 'ref2', 'pilot_name': 's4_front2_x', 'expression': 'smile', 'expr': {'calls': [['expr.set', {'name': 'smile', 'intensity': 0.8}]]},
                 'slots': {'camera.set_view': {'yaw_deg': 0.0, 'pitch_deg': 0.0, 'roll_deg': 0.0}}}]}, f)
        for n in (1, 2):
            path = os.path.join(tmp, 'refs', pid, f'ref{n}.png')
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, 'wb') as f:
                f.write(F.PNG + pid.encode())
    one = {'key': 'rb1', 'name': 'Made-up Round B set', 'note': 'x' * 500, 'kept_only': True, 'format': 'round_a', 'blocks': [{
        'key': 'dev', 'jobs': [os.path.join(tmp, 'jobs')], 'refs': os.path.join(tmp, 'refs'), 'draw': os.path.join(tmp, 'draw'),
        'export': os.path.join(tmp, 'export')}]}
    path = os.path.join(tmp, 'rb.json')
    with open(path, 'w') as f:
        json.dump({'schema': 'chargen-explorer/1', 'cache_root': os.path.join(tmp, 'cache'), 'sets': [one], 'datasets': []}, f)
    return path, a, b, pic


class RoundBTest(unittest.TestCase):
    """The Round B parts of a Round A set (the camera tilt not noted, the face read-out, a light reading that gives a
    side only) and a full build its export dropped: shown marked with the export's reason, counted as no example."""
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='explorer_sets_test_')
        cls.path, cls.a, cls.b, pic = build_round_b(cls.tmp)
        cls.pic = staticmethod(pic)
        cls.sets = r3b.Sets(r3b.load_config(cls.path))
        cls.st = cls.sets.get('rb1')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, True)

    def row(self, pid):
        return next(r for r in self.st.wall()['rows'] if r['id'] == pid)

    def test_the_face_is_read_from_the_second_photo_and_set(self):
        ra = self.row(self.a)['ra']
        self.assertEqual((ra['unknown'], ra['pitch'], ra['key_by'], ra['readout'], ra['readout_rows']), (['light', 'pitch'], 'read', 'side', 'ref2', 2))
        self.assertEqual((ra['refused'], ra['ends_posed']), (['face_not_rest'], True))
        full = self.st.person(self.a)['full']
        calls = [c for s in full['steps'] for c in s['calls'] if c['tool'] == 'python']
        self.assertEqual([c['ra']['phase'] for c in calls], RB_PHASES)           # no trace file: read from the code
        self.assertEqual(calls[0]['ra']['light'], [{'on': 1, 'az': None, 'side': 'left'}])
        no = calls[2]['ra']['refused'][0]
        self.assertEqual((no['measure'], no['on'], no['key'], no['next']), ('face_points', 1, 'face_not_rest', 'Cell 4 asks photo 2 instead.'))
        self.assertEqual(calls[3]['ra']['read'], {'cell': 4, 'photo': 2, 'rows': [['chin_width', 1.09, 1.07], ['nose_width', -0.45, 0.32]]})
        self.assertEqual((calls[4]['ra']['set_from_read'], calls[4]['ra']['label']), (2, r3b.RA_PHASES['face_set']))
        self.assertEqual((full['ra']['read_asked'], full['ra']['own_cell']), ([1, 2], 8))
        end = full['ra']['expr_end']
        self.assertEqual((end['cell'], end['photos'], end['main_rest'], end['rest']), (7, [2], True, False))
        self.assertTrue(all(s['trained'] for s in full['steps'] if s['role'] == 'assistant'))
        self.assertIsNone(full['dropped'])

    def test_a_dropped_build_is_shown_marked_and_is_no_example(self):
        self.assertEqual([(x['people'], x['examples']) for x in self.sets.listing()], [(2, 2)])
        wall = self.st.wall()
        self.assertEqual(sorted(x['kind'] for x in wall['recs']), ['full', 'short'])
        self.assertEqual(len(wall['note']), 500)                                 # a longer set note is kept whole
        row = self.row(self.b)
        self.assertEqual((row['full'], row['planted'], row['tokens'], row['check']), (None, [], None, None))
        self.assertEqual((row['dropped']['why'], row['dropped']['place_light']), (['place_light_differs'], 'differ'))
        self.assertEqual((row['built_kind'], row['built']), ('own', self.pic('d_own2')))
        self.assertEqual(row['ra'], {'photo_expr': [None, 'closed smile']})       # in no filter of the kept builds
        self.assertIsNone(self.row(self.a)['dropped'])
        p = self.st.person(self.b)
        full = p['full']
        self.assertEqual((full['dropped'], full['split'], full['n_tokens']), (['place_light_differs'], None, None))
        self.assertEqual({(s['trained'], s['no_loss']) for s in full['steps'] if s['role'] == 'assistant'}, {(False, 'dropped')})
        self.assertEqual(len(p['shorts']), 1)
        self.assertTrue(os.path.isfile(self.st.index()['images'][self.pic('d_own2')]))
        self.assertEqual(self.st.trace(full['id'])['dropped'], ['place_light_differs'])
        out = json.dumps([wall, p])
        self.assertNotIn(PLACE, out)
        self.assertNotIn(NEAR, out)

    def test_the_summary_counts_kept_builds_and_compares_the_files_over_all_made(self):
        a = self.st.wall()['evidence']['ra']
        self.assertEqual((a['builds'], a['made'], a['unknown']['pitch'], a['unknown']['place']), (1, 2, 1, 0))
        self.assertEqual({k: v for k, v in a['dropped'].items() if v}, {'place_light_differs': 1})
        self.assertEqual((a['fit']['builds'], a['fit_made']['builds'], a['fit_made']['light'], a['fit_made']['other_place']), (0, 1, {'differ': 1}, 1))
        self.assertEqual((a['readout'], a['pitch'], a['key']), ({'ref2': 1}, {'read': 1}, {'side': 1}))
        self.assertEqual(([x['control'] for x in a['face']['set']], [x['control'] for x in a['face']['left']], a['face']['held_out']),
                         (['chin_width', 'nose_width'], ['jaw_width'], 5))
        self.assertEqual((a['expr']['ends_posed'], a['ends_posed_made'], a['pictures']), (1, 1, {'own': 2, 'match': 2}))
        self.assertEqual([x['key'] for x in a['refusals']], ['face_not_rest'])
        self.assertEqual(a['differs'], [])

    def test_why_a_build_was_dropped_follows_the_exports_rules(self):
        why = r3b.SetStore._why_dropped
        ok = [{'role': 'assistant', 'calls': [{'result': {'ok': True}}]}]
        self.assertEqual(why({'reactive': {'place_mode': 'kind', 'place_light': 'agree'}}, ok, 3.2), ['final_cheek_gap'])
        self.assertEqual(why({'reactive': {'place_mode': 'kind', 'place_light': 'unread'}, 'faults': [{'kind': 'yaw'}]}, ok, 2.9), ['invisible_fault'])
        self.assertEqual(why({'reactive': {'place_mode': 'kind', 'place_light': None}, 'faults': [{'kind': 'yaw'}]}, ok, None), ['place_light_differs'])
        self.assertEqual(why({'slip': {'arg': 'tone', 'fixed': False}}, [{'role': 'assistant', 'calls': [{'result': {'ok': False}}]}], None),
                         ['failed_cell', 'tone_not_set_back'])
        self.assertEqual(why({}, ok, None), ['other'])

    def test_a_face_read_cell_is_told_from_a_face_edit_cell(self):
        self.assertEqual(r3b.ra_phase('rf1 = cg.render(views=["match:ref1"], tier="P1")\ncg.show(*rf1)', None, 'face_measure'), 'face_edit')
        self.assertEqual(r3b.ra_phase('cg.env.set_hdri(hdri_id="x")\nrh2 = cg.render(views=["front"])', 'The background does not match the photo.', 'shot'),
                         'fault_fix')
        self.assertEqual(r3b.ra_phase('cg.env.set_hdri(hdri_id="x", rotation_deg=90.0)', 'The key light is on another side than in the photo.', 'shot'),
                         'place_turn')
        self.assertEqual(r3b.ra_phase('cg.env.set_hdri(hdri_id="x")', 'The light here is softer than in the photo.', 'shot'), 'place_next')



class WordsTest(unittest.TestCase):
    def test_a_three_quarter_photo_has_its_own_name(self):
        from explorer import views as V
        tgt = {'shots': [{'ref': 'ref1', 'pilot_name': 's1_front_neutral_x'}, {'ref': 'ref2', 'pilot_name': 's4_threequarter_neutral_x'}]}
        self.assertEqual([a['key'] for a in V.angles_of(tgt)], ['front', 'threequarter'])
        self.assertIn('threequarter', V.ANGLES)

    def test_a_planted_wrong_cell_is_named_in_the_training_text(self):
        from explorer import views as V
        turns = [{'role': 'user', 'content': 'Build.'}, {'role': 'assistant_context', 'no_loss': 'fault', 'content': 'wrong'},
                 {'role': 'assistant_context', 'no_loss': 'history', 'content': 'old'}, {'role': 'assistant', 'content': 'fix'}]
        text = V.training_text('', turns)
        self.assertEqual(text.count('written wrong on purpose'), 1)
        self.assertEqual(text.count('history: read, not scored'), 1)


class SetServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        server.QUIET = True
        cls.tmp = tempfile.mkdtemp(prefix='explorer_sets_test_')
        cls.config = build(cls.tmp)
        cls.holder = server.SetsHolder(cls.config)
        cls.store = data.Store(data.load_config(cls.config))
        cls.srv = server.make_server(cls.store, port=0, sets=cls.holder)
        cls.port = cls.srv.server_address[1]
        cls.thread = threading.Thread(target=cls.srv.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        shutil.rmtree(cls.tmp, True)

    def call(self, path, method='GET', headers=None, body=None):
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=10)
        try:
            c.request(method, path, body=body, headers=headers or {})
            r = c.getresponse()
            return r.status, dict(r.getheaders()), r.read()
        finally:
            c.close()

    def post(self, body, **over):
        h = {'Content-Type': 'application/json', 'X-Explorer': 'flag', 'Origin': f'http://127.0.0.1:{self.port}'}
        h.update(over)
        h = {k: v for k, v in h.items() if v is not None}
        return self.call('/api/s/t1/flag', 'POST', h, body if isinstance(body, bytes) else json.dumps(body).encode())

    def test_pages(self):
        code, _, body = self.call('/')
        self.assertEqual(code, 200)
        self.assertIn(b'/sets.js', body)
        code, _, body = self.call('/r3a')                       # the old set says that it is old
        self.assertEqual(code, 200)
        self.assertIn(b'/app.js', body)
        self.assertIn(b'id="oldset"', body)
        self.assertIn(b'A made-up old set &lt;with&gt; a known defect', body)
        for path in ('/sets.js', '/sets.css'):
            self.assertEqual(self.call(path)[0], 200)

    def test_set_routes(self):
        code, _, body = self.call('/api/sets')
        got = json.loads(body)
        self.assertEqual((code, got['sets'][0]['key'], got['sets'][0]['people']), (200, 't1', 2))    # 't2' may be there too
        code, _, body = self.call('/api/s/t1/wall')
        self.assertEqual(code, 200)
        self.assertNotIn(OFF_LIST.encode(), body)
        self.assertNotIn(PLACE.encode(), body)
        self.assertEqual(self.call(f'/api/s/t1/person/{ON_LIST[0]}')[0], 200)
        self.assertEqual(self.call(f'/api/s/t1/person/{OFF_LIST}')[0], 404)
        self.assertEqual(self.call('/api/s/nope/wall')[0], 404)
        code, h, body = self.call(f'/s/t1/img/ref.{ON_LIST[0]}.1')
        self.assertEqual((code, h['Content-Type']), (200, 'image/png'))
        self.assertEqual(self.call(f'/s/t1/img/ref.{OFF_LIST}.1')[0], 404)
        self.assertEqual(self.call('/s/t1/img/..%2Fpass.txt')[0], 404)
        self.assertEqual(self.call('/api/s/t1/wall', headers={'Sec-Fetch-Site': 'cross-site'})[0], 403)

    def test_the_flag_write_needs_the_same_page(self):
        pid = ON_LIST[0]
        ok = {'person': pid, 'on': True, 'note': 'ear is cut'}
        self.assertEqual(self.post(ok, **{'X-Explorer': None})[0], 403)
        self.assertEqual(self.post(ok, Origin='http://evil.example')[0], 403)
        self.assertEqual(self.post(ok, Origin=None)[0], 403)
        self.assertEqual(self.post(ok, **{'Sec-Fetch-Site': 'cross-site'})[0], 403)
        self.assertEqual(self.post(ok, Host='evil.example')[0], 403)
        self.assertEqual(self.post(ok, **{'Content-Type': 'text/plain'})[0], 400)
        self.assertEqual(self.post(b'{' + b' ' * 5000 + b'}')[0], 400)
        self.assertEqual(self.post(b'not json')[0], 400)
        self.assertEqual(self.post({'person': OFF_LIST, 'on': True})[0], 400)
        self.assertFalse(os.path.exists(os.path.join(self.tmp, 'flags', 'flags_t1.json')))
        code, _, body = self.post(ok)
        self.assertEqual((code, json.loads(body)['flags'][pid]['note']), (200, 'ear is cut'))
        self.assertEqual(json.loads(self.call('/api/s/t1/flags')[2])['flags'][pid]['defect'], True)
        self.assertEqual(json.loads(self.post({'person': pid, 'on': False})[2])['flags'], {})
        for method in ('PUT', 'DELETE'):
            self.assertEqual(self.call('/api/s/t1/flag', method)[0], 405)

    def test_a_set_is_added_by_editing_the_config(self):
        before = self.holder.get().get('t1')
        with open(self.config) as f:
            cfg = json.load(f)
        cfg['sets'].append(one_set(self.tmp, 't2'))
        with open(self.config, 'w') as f:
            json.dump(cfg, f, indent=1)
        self.holder._checked = 0.0                              # do not wait for the next look at the file
        self.assertEqual([s['key'] for s in json.loads(self.call('/api/sets')[2])['sets']], ['t1', 't2'])
        self.assertEqual(self.call('/api/s/t2/wall')[0], 200)
        self.assertIs(self.holder.get().get('t1'), before)      # the unchanged set keeps its index
        with open(self.config, 'w') as f:
            f.write('{ not json')
        self.holder._checked = 0.0
        self.assertEqual(self.call('/api/s/t2/wall')[0], 200)   # a broken edit keeps the sets as they were


if __name__ == '__main__':
    unittest.main()
