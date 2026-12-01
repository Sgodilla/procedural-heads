"""The Live page's reader (explorer.live) and its routes, on made-up files in a temporary folder."""
import http.client
import json
import os
import hashlib
import io
import shutil
import tarfile
import tempfile
import threading
import time
import unittest

from explorer import data, live, server

PNG = (b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0c'
       b'IDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01\x00\xc9\xfe\x92\xef\x00\x00\x00\x00IEND\xaeB`\x82')
JPG = b'\xff\xd8\xff\xe0' + b'\x00' * 40 + b'\xff\xd9'
SHA_A, SHA_B = 'a' * 64, 'b' * 64


def iso(t):
    return time.strftime('%Y-%m-%dT%H:%M:%S%z', time.localtime(t))


def wjson(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f)


def wlines(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')


def wbytes(path, raw):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(raw)


def build(tmp, now=None):
    """A live root with a data run in its build stage, three people (one in a flagged place, one without a draw
    record) and one finished batch. Returns the config's "live" object."""
    now = time.time() if now is None else now
    root, refs, out, draw = (os.path.join(tmp, n) for n in ('live', 'pull_refs', 'pull_out', 'draw_posed'))
    wjson(os.path.join(tmp, 'people_detect.json'), {'hdris': [
        {'hdri_id': 'quiet_meadow_4k', 'people_detected': False}, {'hdri_id': 'busy_square_02', 'people_detected': True}]})
    for pid, env in (('dev50001', 'quiet_meadow_4k'), ('dev50002', 'busy_square_02'), ('dev50004', 'never_checked_9')):
        wjson(os.path.join(draw, pid, 'target.json'), {'person_id': pid, 'env': {'record': {'hdri_id': env}}})
        wjson(os.path.join(draw, pid, 'state.json'), {'offset': {'basis_presets': ['Zofia', 'Bartholomew']}, 'nearest_preset': 'Quill'})
    for pid in ('dev50001', 'dev50002', 'dev50003', 'dev50004'):               # dev50003 has no draw record
        for n in (1, 2):
            wbytes(os.path.join(refs, 'ra_dev', '1_0001', pid, f'ref{n}.png'), PNG)
    rec = lambda pid, sha, code='cg.show()': {
        'task': {'kind': 'full'}, 'meta': {'person_id': pid},
        'turns': [{'role': 'user', 'content': 'x'}, {'role': 'assistant', 'content': '', 'calls': [
            {'name': 'run', 'args': {'code': code}, 'result': {'ok': True, 'text': '', 'images': [
                {'view': 'match:ref1', 'sha256': SHA_B}, {'view': 'front', 'sha256': sha}]}}]}]}
    bdir = os.path.join(out, 'ra_dev', 'b01')
    wlines(os.path.join(bdir, 'run1', 'records.jsonl'), [
        rec('dev50001', SHA_A), rec('dev50002', SHA_A), {'task': {'kind': 'small'}, 'meta': {'person_id': 'dev50001'}, 'turns': []}])
    wbytes(os.path.join(bdir, 'run1', 'images', SHA_A + '.jpg'), JPG)
    wbytes(os.path.join(bdir, '.pulled'), b'x')
    wbytes(os.path.join(out, 'ra_dev', 'b02', 'run1', 'records.jsonl'), b'')   # not pulled yet: not read
    ev = [{'t': iso(now - 3000), 'who': 'laptop', 'stage': 'push', 'block': 'all', 'usd_so_far': 0.05,
           'note': 'Machine rented; box 12345678 at 203.0.113.9:4022, ssh7.vast.ai:1234, HDRI "busy_square_02" skipped'},
          {'t': iso(now - 2400), 'who': 'box', 'stage': 'photos', 'block': 'ra_dev', 'photos_done': 10, 'photos_total': 100, 'streams': 4},
          {'t': iso(now - 1200), 'who': 'box', 'stage': 'photos', 'block': 'ra_dev', 'photos_done': 100, 'photos_total': 100, 'usd_so_far': 1.0},
          {'t': iso(now - 900), 'who': 'box', 'stage': 'builds', 'block': 'ra_dev', 'batches_done': 2, 'batches_total': 10},
          {'t': iso(now - 300), 'who': 'box', 'stage': 'builds', 'block': 'ra_dev', 'batches_done': 4, 'batches_total': 10,
           'usd_so_far': 2.5, 'note': 'Stream 3 failed once and was retried'}]
    wlines(os.path.join(root, 'run', 'events.jsonl'), ev)
    wjson(os.path.join(root, 'run', 'machine.json'), {'rented_at': iso(now - 3100), 'usd_per_hour': 1.5,
                                                      'deadline': iso(now + 9000), 'state': 'running'})
    wjson(os.path.join(root, 'run', 'kept.json'), {'ra_dev': {'people': 4, 'built': 4, 'kept': 3, 'longest_tokens': 9000,
                                                             'dropped_by_reason': {'place_light_differs': 1}},
                                                   'totals': {'people': 4, 'built': 4, 'kept': 3, 'dropped_by_reason': {'place_light_differs': 1}}})
    os.makedirs(os.path.join(root, 'train'), exist_ok=True)
    return {'root': root, 'pull_refs': refs, 'pull_out': out, 'draws': [os.path.join(tmp, 'draw_*')],
            'people_detect': os.path.join(tmp, 'people_detect.json'), 'stop_usd': 20, 'sets': {'dev': 't1'},
            'planned': {'people': 4, 'photos': 100, 'batches': 10, 'full_builds': 4, 'short_tasks': 8, 'blocks': {'dev': 4}},
            'reference': {'look_and_fix': {'value': 80, 'n': 81, 'label': 'v3 run'}}}


def train_run(root, name, state, now, steps=40, late=0.0, **more):
    d = os.path.join(root, 'train', name)
    info = {'state': state, 'plan': {'total_steps': 400, 'epochs': 2, 'usd_stop_line': 20}, 'base_model': 'm',
            'machine': {'gpu': 'card', 'usd_per_hour': 0.5, 'billing_started_at': iso(now - 7200)},
            'data': {'train': {'rows': 123}},
            'reference': {'name': 'v3', 'live_builds_handed_in': '37 of 38', 'held_out_loss': 0.098, 'note': 'not the same rows'},
            'sync': {'pulls_failed_in_a_row': 2 if state == 'running' else 0}}
    info.update(more)
    wjson(os.path.join(d, 'run.json'), info)
    wlines(os.path.join(d, 'metrics.jsonl'), [
        {'t': iso(now - late - (steps - s) * 3), 'step': s, 'loss': 1.0 if s != 30 else 3.0, 'lr': 1e-4, 'eta_s': (400 - s) * 3,
         'elapsed_s': s * 3, 'usd_so_far': 0.01 * s, 'tokens_per_s': 2000} for s in range(1, steps + 1)])
    wlines(os.path.join(d, 'eval.jsonl'), [
        {'t': iso(now - late - 30), 'step': 20, 'set': 'heldout', 'metric': 'loss', 'value': 1.2, 'n': 50},
        {'t': iso(now - late - 20), 'step': 20, 'set': 'dev', 'metric': 'look_and_fix', 'value': 60, 'n': 81,
         'detail': {'failed': 0, 'what': 'a count named failed is not a failure'}},
        {'t': iso(now - late - 10), 'step': 40, 'set': 'dev', 'metric': 'look_and_fix', 'value': None, 'n': 81, 'detail': 'render failed'}])
    for step in (20, 40):
        for pid in ('dev50001', 'dev50002'):
            sd = os.path.join(d, 'samples', f'step_{step}', pid)
            wbytes(os.path.join(sd, 'photo.jpg'), JPG)
            wbytes(os.path.join(sd, 'build.jpg'), JPG)
            wjson(os.path.join(sd, 'result.json'), {'submitted': True, 'face_error_mm': 1.5, 'person': pid, 'fake': True,
                                                    'gap': {'start': 0.7, 'end': 0.5, 'what': 'smaller is closer'}})
            with open(os.path.join(sd, 'trace.txt'), 'w', encoding='utf-8') as f:
                f.write('cg.env.set_hdri(hdri_id="quiet_meadow_4k")\nssh root@203.0.113.9\n/srv/elsewhere/secret/file.txt\n')
    return d


class HelpersTest(unittest.TestCase):
    def test_when(self):
        self.assertEqual(live.when(1795610908), 1795610908.0)
        self.assertEqual(live.when(1795610908000), 1795610908.0)
        self.assertEqual(live.when('2026-11-25T07:48:28-0500'), 1795610908.0)
        self.assertEqual(live.when('2026-11-25T12:48:28Z'), 1795610908.0)
        for bad in (None, '', 'soon', True, 12, float('nan')):
            self.assertIsNone(live.when(bad))

    def test_words(self):
        self.assertEqual(live.span(110 * 60), '1 h 50 min')
        self.assertEqual(live.span(12 * 60), '12 min')
        self.assertEqual(live.span(20), 'under a minute')
        self.assertEqual([live.stage_key(x) for x in ('push', 'set-up', 'photos', 'refs', 'builds', 'batches', 'export', 'done')],
                         ['setup', 'setup', 'photos', 'photos', 'builds', 'builds', 'export', 'done'])
        self.assertEqual([live.block_words(x) for x in ('ra_trn', 'ra_dev', 'ra_test_small', 'ra_test_full_posed', 'all')],
                         ['Train', 'Development', 'Test, short tasks', 'Test, full builds', 'All'])

    def test_tail_reads_only_whole_new_lines(self):
        tmp = tempfile.mkdtemp(prefix='explorer_live_test_')
        try:
            p = os.path.join(tmp, 'e.jsonl')
            t = live.Tail(p)
            self.assertEqual(t.read(), [])                          # a missing file is an empty one
            with open(p, 'w') as f:
                f.write('{"a": 1}\nnot json\n{"a": 2')
            self.assertEqual(t.read(), [{'a': 1}])                  # the half-written line waits
            with open(p, 'a') as f:
                f.write('}\n')
            self.assertEqual(t.read(), [{'a': 1}, {'a': 2}])
            with open(p, 'w') as f:
                f.write('{"a": 9}\n')                               # the file was written again: read from the start
            self.assertEqual(t.read(), [{'a': 9}])
            with open(p, 'r+') as f:
                f.write('{"a": 7}\n{"a": 8}\n')                     # written again in place, longer: from the start too
            os.utime(p, (time.time() + 5, time.time() + 5))
            self.assertEqual(t.read(), [{'a': 7}, {'a': 8}])
        finally:
            shutil.rmtree(tmp, True)

    def test_credit_keeps_no_id_and_no_other_project(self):
        got = live.parse_credit('credit_usd 106.86\n62520156 otherproj-10493 RTX 4090 dph 0.548 running age_h 0.07\n'
                                '31876544 chargen-prod RTX PRO 6000 WS dph 1.449 running age_h 0.2\n')
        self.assertEqual(got['credit_usd'], 106.86)
        self.assertEqual(got['others'], 1)
        self.assertEqual(got['machines'], [{'gpu': 'RTX PRO 6000 WS', 'usd_per_hour': 1.449, 'state': 'running', 'age_h': 0.2}])
        self.assertNotIn('6252', json.dumps(got))
        self.assertNotIn('otherproj', json.dumps(got))
        self.assertIsNone(live.parse_credit('Traceback: no network'))


class LiveTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='explorer_live_test_')
        self.now = time.time()
        self.cfg = build(self.tmp, self.now)
        self.lv = live.Live(self.cfg, os.path.join(self.tmp, 'cache'))
        self.lv.scan()

    def tearDown(self):
        shutil.rmtree(self.tmp, True)

    def test_nothing_yet_is_a_state_not_an_error(self):
        lv = live.Live({'root': os.path.join(self.tmp, 'no_such_folder')})
        lv.scan()
        s = lv.state()
        self.assertEqual(s['phase'], 'idle')
        self.assertFalse(s['run']['started'])
        self.assertFalse(s['stale'])
        self.assertIn('not written anything yet', s['sentence'])
        self.assertIsNone(s['train']['current'])
        self.assertEqual(live.Live(None).state()['run']['photos_new'], [])

    def test_run_counts_pace_and_sentence(self):
        s = self.lv.state()
        r = s['run']
        self.assertEqual((s['phase'], s['busy'], s['stale']), ('run', True, False))
        self.assertEqual([(g['key'], g['state']) for g in r['stages']],
                         [('setup', 'done'), ('photos', 'done'), ('builds', 'now'), ('export', 'todo')])
        self.assertEqual((r['photos']['done'], r['photos']['total'], r['batches']['done'], r['batches']['total']), (100, 100, 4, 10))
        self.assertEqual(r['pace']['batches_per_hour'], 12.0)       # 2 more batches in the 600 s between the reports
        self.assertAlmostEqual(r['eta']['builds_end'], self.now - 300 + 6 / 12.0 * 3600, delta=2)
        self.assertTrue(s['sentence'].startswith('Building: 4 of 10 batches. Builds end about '))
        self.assertTrue(s['sentence'].endswith('(measured).'))
        c = r['cost']                                               # counted up to now, not to the last report
        self.assertEqual((c['basis'], c['before_from'], c['machines_before']), ('computed', 'reports', 0))
        self.assertAlmostEqual(c['before_usd'], 2.5 - 2800 / 3600 * 1.5, delta=0.011)
        self.assertAlmostEqual(c['usd'], 2.5 + 300 / 3600 * 1.5, delta=0.011)
        self.assertAlmostEqual(c['as_of'], s['now'], delta=1)
        self.assertEqual(r['cost']['stop'], 20)
        self.assertEqual(r['kept']['totals']['kept'], 3)
        self.assertEqual(r['kept']['totals']['dropped'], [['place light differs', 1]])
        self.assertEqual(r['blocks'][0]['label'], 'Development')
        self.assertEqual(r['problems'], 1)
        self.assertEqual(r['log'][0]['kind'], 'problem')            # newest first

    def test_all_blocks_report_and_people_unit(self):
        wlines(os.path.join(self.cfg['root'], 'run', 'events.jsonl'), [
            {'t': iso(self.now - 60), 'who': 'box', 'stage': 'photos', 'block': 'all', 'photos_done': 1, 'photos_total': 4}])
        r = live.Live(self.cfg).state()['run']
        self.assertEqual((r['photos']['done'], r['photos']['total'], r['photos']['unit']), (1, 4, 'people'))
        self.assertEqual(r['stages'][1]['unit'], 'people photographed')
        self.assertIn('1 of 4 people done', r['sentence'])

    def test_the_count_does_not_fall_when_report_kinds_mix(self):
        wlines(os.path.join(self.cfg['root'], 'run', 'events.jsonl'), [
            {'t': iso(self.now - 90), 'who': 'box', 'stage': 'photos', 'block': 'all', 'photos_done': 3, 'photos_total': 4},
            {'t': iso(self.now - 60), 'who': 'box', 'stage': 'photos', 'block': 'ra_dev', 'photos_done': 1, 'photos_total': 2}])
        cfg = dict(self.cfg, planned=dict(self.cfg['planned'], blocks={'dev': 2, 'trn': 2}))
        r = live.Live(cfg).state()['run']
        self.assertEqual((r['photos']['done'], [x[1] for x in r['series']]), (3, [3, 3]))

    def test_setup_sentence(self):
        wlines(os.path.join(self.cfg['root'], 'run', 'events.jsonl'), [
            {'t': iso(self.now - 60), 'who': 'box', 'stage': 'push', 'block': 'all', 'photos_done': 0, 'photos_total': 4, 'note': 'Uploading'}])
        s = live.Live(self.cfg).state()
        self.assertEqual((s['sentence'], s['sub'], s['run']['note']['text']), ('Setting up the machine. No end time yet.', '', 'Uploading'))

    def test_log_text_is_masked(self):
        text = json.dumps(self.lv.state())
        for bad in ('203.0.113.9', '12345678', 'vast.ai', 'busy_square_02', 'quiet_meadow_4k', self.tmp):
            self.assertNotIn(bad, text)
        self.assertIn('[address]', text)
        self.assertEqual(self.lv.mask('nearest head Zofia, then Quill; not Quills'), 'nearest head [head], then [head]; not Quills')
        self.assertEqual(self.lv.mask('10,380 photos, step 4800, USD 12.50'), '10,380 photos, step 4800, USD 12.50')
        self.assertEqual(self.lv.mask('ssh root@203.0.113.9 -p 4022, then root@ssh7.vast.ai:1234; read x.groups.LAPTOP_ONLY.json'),
                         'ssh [address] -p [port], then [machine]; read [file]')
        for raw, want in (('C.31876543 is up', '[id] is up'), ('machine 31876543.', 'machine [id].'), ('id=31876543, ok', 'id=[id], ok'),
                          ('instance_id: 3187654321', 'instance_id: [id]'), ('"instance": 31876543}', '"instance": [id]}'),
                          ('Box 31876544 at', 'Box [id] at'), ('rented 31876543 on the market', 'rented [id] on the market'),
                          ('ssh -p 40122 root@2001:db8::8a2e:370:7334', 'ssh -p [port] [address]'),
                          ('at [2001:db8:85a3:0:0:8a2e:370:7334]:8080 and fe80::1%eth0', 'at [address] and [address]'),
                          ('1234567 tokens in 12345678 rows, 4152 people', '1234567 tokens in 12345678 rows, 4152 people'),
                          ('at 09:32:03 the step took 0:01:02; x[1::2] and y[::4]', 'at 09:32:03 the step took 0:01:02; x[1::2] and y[::4]'),
                          ('person id 50248, step 4800', 'person id 50248, step 4800'), ('USD 1,234,567.50', 'USD 1,234,567.50')):
            self.assertEqual(self.lv.mask(raw), want)

    def test_pictures_only_after_the_place_check(self):
        r = self.lv.state()['run']
        self.assertEqual([p['pid'] for p in r['photos_new']], ['dev50001'])      # flagged, unknown and undrawn held back
        self.assertEqual(r['held_back'], {'flagged': 2, 'no draw': 1, 'unknown place': 1})
        self.assertEqual([b['pid'] for b in r['builds_new']], ['dev50001'])
        self.assertEqual(r['on_disk']['people'], 4)
        self.assertEqual((r['on_disk']['batches'], r['on_disk']['full_builds'], r['on_disk']['records']), (1, 2, 3))
        self.assertEqual(r['photos_new'][0]['set'], 't1')
        b = r['builds_new'][0]
        raw, ctype = self.lv.picture(b['build'], 'f')
        self.assertEqual((raw, ctype), (JPG, 'image/jpeg'))                     # the last own picture, not the match one
        self.assertEqual(self.lv.picture(r['photos_new'][0]['pics'][0], 'f')[1], 'image/png')
        self.assertIsNone(self.lv.picture('0' * 32, 'f'))
        self.assertIsNone(self.lv.picture('../etc/passwd', 's'))

    def test_a_batch_that_arrives_as_one_tar_file_is_read(self):
        rec = lambda pid, sha: {'task': {'kind': 'full'}, 'meta': {'person_id': pid}, 'turns': [{'role': 'assistant', 'calls': [
            {'name': 'run', 'args': {'code': 'cg.show()'}, 'result': {'ok': True, 'images': [{'view': 'front', 'sha256': sha}]}}]}]}
        def tar(name, members, sha=True):
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode='w') as tf:
                for n, raw in members:
                    ti = tarfile.TarInfo(n)
                    ti.size = len(raw)
                    tf.addfile(ti, io.BytesIO(raw))
            p = os.path.join(self.cfg['pull_out'], 'ra_dev', name + '.tar')
            wbytes(p, buf.getvalue())
            if sha:
                wbytes(p + '.sha256', hashlib.sha256(buf.getvalue()).hexdigest().encode())
                os.utime(p + '.sha256', (self.now + 500, self.now + 500))
        lines = b'\n'.join(json.dumps(rec('dev50001', SHA_B)).encode() for _ in range(1))
        tar('p01b07', [('p01b07/job/outcomes.jsonl', b'{}'), ('p01b07/run-x.p01b07/images/' + SHA_B + '.jpg', JPG),
                       ('p01b07/run-x.p01b07/images/' + SHA_A + '.jpg', JPG + b'not shown'),
                       ('p01b07/../../escape/records.jsonl', lines), ('p01b07/run-x.p01b07/records.jsonl', lines)])
        tar('p01b08', [('p01b08/run-x.p01b08/records.jsonl', lines)], sha=False)        # not checked yet: not read
        wbytes(os.path.join(self.cfg['pull_out'], 'ra_dev', 'p01b09.tar'), b'not a tar file')
        wbytes(os.path.join(self.cfg['pull_out'], 'ra_dev', 'p01b09.tar.sha256'), b'x')
        lv = live.Live(self.cfg, os.path.join(self.tmp, 'cache2'))
        lv.scan()
        r = lv.state()['run']
        b = r['builds_new'][0]
        self.assertEqual((b['pid'], b['batch']), ('dev50001', 'p01b07'))            # the newest build is the tar's
        self.assertEqual(lv.picture(b['build'], 'f'), (JPG, 'image/jpeg'))
        self.assertEqual((r['on_disk']['batches'], r['on_disk']['batches_read']), (3, 2))    # b01, p01b07; p01b09 is tried again
        kept = [os.path.relpath(os.path.join(d, f), self.tmp) for d, _, fs in os.walk(os.path.join(self.tmp, 'cache2', 'live_batches')) for f in fs]
        self.assertEqual(sorted(kept), ['cache2/live_batches/ra_dev/p01b07/run-x.p01b07/images/' + SHA_B + '.jpg',
                                        'cache2/live_batches/ra_dev/p01b07/run-x.p01b07/records.jsonl'])
        self.assertFalse(os.path.exists(os.path.join(self.tmp, 'escape')))
        lv.scan()
        lv.scan()
        lv._state = None
        self.assertEqual(lv.state()['run']['on_disk']['batches_read'], 3)             # given up after three tries

    def test_a_pass_out_of_time_reads_the_newest_first_and_the_rest_later(self):
        for n, age in ((3, 300), (4, 200), (5, 100)):
            bdir = os.path.join(self.cfg['pull_out'], 'ra_dev', f'b0{n}')
            wlines(os.path.join(bdir, 'run1', 'records.jsonl'), [{'task': {'kind': 'small'}, 'meta': {'person_id': 'dev50001'}, 'turns': []}])
            wbytes(os.path.join(bdir, '.pulled'), b'x')
            os.utime(os.path.join(bdir, '.pulled'), (self.now + age, self.now + age))
        wbytes(os.path.join(self.cfg['pull_refs'], 'ra_dev', '1_0002', 'dev50009', 'ref1.png'), PNG)   # a new part
        wbytes(os.path.join(self.cfg['pull_refs'], 'ra_dev', '1_0001', 'dev50008', 'ref1.png'), PNG)   # a part that grew
        lv = live.Live(self.cfg)
        lv.scan(budget=0)                                           # no time at all: the batches are counted, none read
        d = lv.state()['run']['on_disk']
        self.assertEqual((d['batches'], d['batches_read'], d['people'], d['full_builds']), (4, 0, 0, 0))
        real, calls = lv._scan_batch, []
        lv._scan_batch = lambda path, *a: (calls.append(os.path.basename(path)), real(path, *a))[1]
        lv.scan()
        self.assertEqual(calls, ['b03', 'b04', 'b05', 'b01'])       # the newest marker first
        lv._state = None
        d = lv.state()['run']['on_disk']
        self.assertEqual((d['batches'], d['batches_read'], d['people'], d['full_builds'], d['records']), (4, 4, 6, 2, 6))
        self.lv.scan()                                              # the reader that was there before sees the new people
        self.assertEqual(len(self.lv._people), 6)
        calls.clear()
        lv.scan()
        self.assertEqual(calls, [])                                 # nothing is read twice

    def test_a_build_that_set_a_flagged_place_is_held_back(self):
        bdir = os.path.join(self.cfg['pull_out'], 'ra_dev', 'b03')
        wlines(os.path.join(bdir, 'run1', 'records.jsonl'), [{
            'task': {'kind': 'full'}, 'meta': {'person_id': 'dev50001'}, 'turns': [{'role': 'assistant', 'calls': [
                {'args': {'code': 'cg.env.set_hdri(hdri_id="busy_square_02", rotation_deg=3)'},
                 'result': {'ok': True, 'images': [{'view': 'front', 'sha256': SHA_A}]}}]}]}])
        wbytes(os.path.join(bdir, 'run1', 'images', SHA_A + '.jpg'), JPG)
        wbytes(os.path.join(bdir, '.pulled'), b'x')
        os.utime(os.path.join(bdir, '.pulled'), (self.now + 50, self.now + 50))   # the newest build of this person
        self.lv.scan()
        self.lv._state = None
        r = self.lv.state()['run']
        self.assertEqual(r['builds_new'], [])
        self.assertEqual(r['held_back']['flagged'], 3)

    def test_stale_after_fifteen_minutes(self):
        old = self.now - live.STALE_S - 120
        cfg = build(os.path.join(self.tmp, 'late'), old)
        for dp, _, fs in os.walk(os.path.join(self.tmp, 'late')):
            for f in fs:
                os.utime(os.path.join(dp, f), (old, old))
        lv = live.Live(cfg)
        lv.scan()
        s = lv.state()
        self.assertTrue(s['busy'])
        self.assertTrue(s['stale'])

    def test_fake_run_is_marked_and_hidden_by_a_real_one(self):
        root = self.cfg['root']
        train_run(root, '_demo', 'fake', self.now)
        s = live.Live(self.cfg).state()
        c = s['train']['current']
        self.assertTrue(c['fake'])
        self.assertEqual(s['phase'], 'run')                         # a fake run never drives the sentence at the top
        self.assertTrue(s['sentence'].startswith('Building'))
        d = train_run(root, '_other', 'fake', self.now - 500)
        for name in ('metrics.jsonl', 'eval.jsonl'):
            os.utime(os.path.join(d, name), (self.now - 500, self.now - 500))
        lv = live.Live(self.cfg)
        s = lv.state()
        self.assertEqual(([r['name'] for r in s['train']['runs']], s['train']['current']['name']), (['_other', '_demo'], '_demo'))
        s = lv.state('_other')                                      # the reader picks the older one
        self.assertEqual((s['train']['current']['name'], s['train']['chosen'], s['phase']), ('_other', '_other', 'run'))
        self.assertEqual(lv.state('no_such_run')['train']['current']['name'], '_demo')
        train_run(root, 'v4', 'running', self.now)
        lv = live.Live(self.cfg)
        s = lv.state()
        self.assertEqual(lv.state('_other')['train']['current']['name'], 'v4')     # a hidden fake run cannot be picked
        self.assertEqual([r['name'] for r in s['train']['runs']], ['v4'])
        c = s['train']['current']
        self.assertFalse(c['fake'])
        self.assertEqual(s['phase'], 'train')
        self.assertEqual(s['sentence'], 'Training: step 40 of 400, about 18 min left.')
        self.assertEqual(s['sub'], 'Training loss 1.000 at the last step; loss (held-out set) 1.200 at step 20.')

    def test_training_samples_problems_and_trace(self):
        train_run(self.cfg['root'], 'v4', 'running', self.now)
        lv = live.Live(self.cfg)
        c = lv.state()['train']['current']
        sm = c['samples']
        self.assertEqual((sm['steps'], sm['people']), ([20, 40], ['dev50001', 'dev50002']))
        ok, held = sm['cells']['dev50001']['40'], sm['cells']['dev50002']['40']
        self.assertTrue(ok['photo'] and ok['build'] and ok['trace'])
        self.assertEqual((held['photo'], held['build'], held['held']), (None, None, 'flagged'))
        self.assertEqual((ok['why'], held['why']), ('', 'Held back by the place check: the place is flagged.'))
        self.assertEqual(lv.sample('v4', '40', 'dev50001')['numbers'], [
            {'k': 'submitted', 'v': 'yes', 'what': ''}, {'k': 'face error mm', 'v': '1.5', 'what': ''},
            {'k': 'gap', 'v': 'start 0.7, end 0.5', 'what': 'smaller is closer'}])
        self.assertEqual((c['steps'], c['info']['model'], c['info']['rows'], c['info']['gpu']), (400, 'm', 123, 'card'))
        self.assertEqual((c['sync']['at'], c['sync']['failed'], c['sync']['down']), (None, 2, None))
        self.assertEqual(c['reference']['live_builds_handed_in'], {'value': 37, 'n': 38, 'label': 'v3'})
        self.assertEqual(c['reference']['_note']['label'], 'not the same rows')
        what = ' | '.join(p['what'] for p in c['problems'])
        self.assertIn('The last 2 reads from the training machine failed', what)
        self.assertIn('Loss spike: 3.000 at step 30', what)
        self.assertIn('gave no value', what)
        self.assertNotIn('reported a failure', what)
        self.assertEqual(lv.state()['train']['reference']['look_and_fix'], {'value': 80, 'n': 81, 'label': 'v3 run'})
        got = lv.sample('v4', '40', 'dev50001')
        self.assertIn('set_hdri', got['trace'])
        for bad in ('quiet_meadow_4k', '203.0.113.9', '/srv/elsewhere', 'secret/file'):
            self.assertNotIn(bad, got['trace'])
        self.assertIsNone(lv.sample('v4', '40', '../../x'))
        self.assertIsNone(lv.sample('..', '40', 'dev50001'))
        self.assertIsNone(lv.sample('v4', '41', 'dev50001'))
        self.assertIsNone(lv.sample('v4', '40', 'dev50002')['build'])      # the flagged person: text, no picture

    def test_a_mix_of_row_kinds_is_no_loss_spike(self):
        # 26 Nov: a step's loss mixes its rows' kinds (full builds about 0.06, short tasks about 0.004), so a step with
        # full builds after a few steps of short tasks only is no spike; each kind is compared with its own run
        d = train_run(self.cfg['root'], 'v4', 'running', self.now)
        rows = []
        for s in range(1, 41):
            short_only = s % 3 != 0
            full = None if short_only else (0.30 if s == 36 else 0.12 if s == 24 else 0.06)   # 24: 2x, batch noise
            rows.append({'t': iso(self.now - (41 - s) * 3), 'step': s, 'loss': 0.004 if short_only else full + 0.002,
                         'loss_full_builds': full, 'loss_short_tasks': 0.004, 'lr': 1e-4, 'tokens_per_s': 2000})
        wlines(os.path.join(d, 'metrics.jsonl'), rows)
        what = [p['what'] for p in live.Live(self.cfg).state()['train']['current']['problems'] if 'spike' in p['what']]
        self.assertEqual(what, ['Loss spike (full builds): 0.300 at step 36, against about 0.060 just before.'])

    def test_training_stall_is_a_problem_and_stale(self):
        d = train_run(self.cfg['root'], 'v4', 'running', self.now, late=live.STALE_S + 200)
        old = self.now - live.STALE_S - 200
        for name in ('metrics.jsonl', 'eval.jsonl'):
            os.utime(os.path.join(d, name), (old, old))
        s = live.Live(self.cfg).state()
        self.assertEqual(s['phase'], 'train')
        self.assertTrue(s['stale'])
        self.assertEqual(s['alarm']['kind'], 'silent')
        self.assertTrue(s['sentence'].startswith('The training machine has reported nothing for 18 min'))   # the stale fact leads
        self.assertNotIn('left', s['sentence'])
        self.assertIn('Last seen: step 40 of 400', s['sub'])
        self.assertTrue(any(p['what'].startswith('The training machine has reported nothing') for p in s['train']['current']['problems']))

    def test_training_staleness_comes_from_inside_the_files(self):
        d = train_run(self.cfg['root'], 'v4', 'training', self.now, late=live.STALE_S + 200,
                      sync={'last_good_pull_at': iso(self.now - 20), 'last_try_at': iso(self.now - 20), 'pulls_failed_in_a_row': 0, 'every_s': 20})
        s = live.Live(self.cfg).state()                             # the files were written just now: no matter
        self.assertEqual((s['alarm']['kind'], s['phase']), ('silent', 'train'))
        self.assertIn('The laptop still reads it', s['sub'])
        train_run(self.cfg['root'], 'v4', 'training', self.now,
                  sync={'last_good_pull_at': iso(self.now - 700), 'last_try_at': iso(self.now - 15), 'pulls_failed_in_a_row': 9, 'every_s': 20})
        for name in ('metrics.jsonl', 'eval.jsonl', 'run.json'):
            os.utime(os.path.join(d, name), (self.now - 5000, self.now - 5000))
        s = live.Live(self.cfg).state()
        self.assertEqual(s['alarm']['kind'], 'link')
        self.assertTrue(s['sentence'].startswith('The laptop has not reached the training machine for 12 min (9 tries failed in a row).'))
        train_run(self.cfg['root'], 'v4', 'training', self.now,
                  sync={'last_good_pull_at': iso(self.now - 700), 'last_try_at': iso(self.now - 700), 'pulls_failed_in_a_row': 0, 'every_s': 20})
        s = live.Live(self.cfg).state()
        self.assertEqual(s['alarm']['label'], "The laptop's reader of the training machine has not run for")
        train_run(self.cfg['root'], 'v4', 'training', self.now,
                  sync={'last_good_pull_at': iso(self.now - 30), 'last_try_at': iso(self.now - 10), 'pulls_failed_in_a_row': 0, 'every_s': 20})
        s = live.Live(self.cfg).state()
        self.assertIsNone(s['alarm'])
        self.assertEqual(s['sentence'], 'Training: step 40 of 400, about 18 min left.')
        train_run(self.cfg['root'], 'v4', 'training', self.now, steps=399, late=300)
        self.assertEqual(live.Live(self.cfg).state()['sentence'], 'Training: step 399 of 400.')   # its promised end has passed
        train_run(self.cfg['root'], 'v4', 'training', self.now)
        with open(os.path.join(d, 'run.json'), 'w') as f:
            f.write('{"state": "trai')                              # caught half-written: the last good one stands
        lv = live.Live(self.cfg)
        self.assertEqual(lv.state()['train']['current']['state'], 'none')      # a reader that never saw a good one says so
        train_run(self.cfg['root'], 'v4', 'training', self.now)
        lv = live.Live(self.cfg)
        lv.state()
        with open(os.path.join(d, 'run.json'), 'w') as f:
            f.write('{"state": "trai')
        lv._state = None
        self.assertEqual(lv.state()['train']['current']['state'], 'training')
        c = s['train']['current']['cost']                           # counted from the billing start to now
        self.assertEqual((c['usd'], c['basis'], c['stop']), (1.0, 'computed', 20))

    def test_only_known_states_read_as_healthy(self):
        root = self.cfg['root']
        for state, kind, start in (('crashed', 'unknown', 'Training is not running: the run reports the state "crashed".'),
                                   ('paused', 'unknown', 'Training is not running'), ('', 'unknown', 'Training: the run does not say'),
                                   ('stopped', 'stopped', 'Training was stopped at step 40 of 400: it did not finish.'),
                                   ('failed', 'failed', 'Training failed at step 40 of 400.'),
                                   ('done', 'done', 'Training is finished at step 40.'),
                                   ('evaluating', 'run', 'Training is paused for a check of the model after step 40 of 400.'),
                                   ('preparing', 'run', 'Training is being prepared.'), ('training', 'run', 'Training: step 40 of 400')):
            train_run(root, 'v4', state, self.now + 5)              # newer than the data run's last word
            s = live.Live(self.cfg).state()
            c = s['train']['current']
            self.assertEqual((c['state_kind'], c['running']), (kind, kind == 'run'), state)
            self.assertTrue(s['sentence'].startswith(start), (state, s['sentence']))
            self.assertEqual(bool(s['alarm']), kind in ('unknown', 'stopped', 'failed'), state)
            self.assertEqual(any(start in p['what'] for p in c['problems']), kind in ('unknown', 'stopped', 'failed'), state)
            self.assertEqual(c['done'], kind in ('done', 'failed', 'stopped'), state)
        self.assertEqual(c['cost']['basis'], 'computed')

    def test_training_cost_adds_earlier_machines(self):
        d = train_run(self.cfg['root'], 'v4', 'training', self.now + 5)
        c = live.Live(self.cfg).state()['train']['current']['cost']
        self.assertEqual((c['usd'], c.get('before_usd')), (1.0, None))      # no file: this machine only
        wjson(os.path.join(d, 'cost_before.json'), {'usd': 2.89, 'machines': 3})
        c = live.Live(self.cfg).state()['train']['current']['cost']
        self.assertEqual((c['usd'], c['machine_usd'], c['before_usd'], c['machines_before'], c['basis']), (3.89, 1.0, 2.89, 3, 'computed'))
        wjson(os.path.join(d, 'cost_before.json'), {'usd': 'unknown'})     # a figure that is not a number is left out
        c = live.Live(self.cfg).state()['train']['current']['cost']
        self.assertEqual((c['usd'], c.get('before_usd')), (1.0, None))
        train_run(self.cfg['root'], 'v4', 'done', self.now + 5)           # ended: the last reported figure, plus the earlier machines
        wjson(os.path.join(d, 'cost_before.json'), {'usd': 2.89})
        c = live.Live(self.cfg).state()['train']['current']['cost']
        self.assertEqual((c['basis'], c['usd'], c['before_usd'], c['machines_before']), ('reported', 3.29, 2.89, None))

    def test_a_finished_run_counts_its_machine_up_to_the_end(self):
        # 26 Nov: the training machine billed 8.6 h after the last step (final tests and live builds), but an ended run
        # showed the trainer's own figure from its last step; with the run's end known, the machine is counted up to it
        d = train_run(self.cfg['root'], 'v4', 'done', self.now + 5, ended_at=iso(self.now - 3600))
        wjson(os.path.join(d, 'cost_before.json'), {'usd': 2.89, 'machines': 4})
        c = live.Live(self.cfg).state()['train']['current']['cost']
        self.assertEqual((c['basis'], c['machine_usd'], c['usd']), ('computed', 0.5, 3.39))
        self.assertLess(abs(c['as_of'] - (self.now - 3600)), 1)
        train_run(self.cfg['root'], 'v4', 'done', self.now + 5, ended_at=iso(self.now - 3600),     # the deletion is the end
                  machine={'usd_per_hour': 0.5, 'billing_started_at': iso(self.now - 7195), 'deleted_at': iso(self.now - 1795)})
        c = live.Live(self.cfg).state()['train']['current']['cost']
        self.assertEqual((c['basis'], c['machine_usd']), ('computed', 0.75))
        self.assertLess(abs(c['as_of'] - (self.now - 1795)), 1)
        train_run(self.cfg['root'], 'v4', 'done', self.now + 5, ended_at='not a time')     # no end known: reported
        self.assertEqual(live.Live(self.cfg).state()['train']['current']['cost']['basis'], 'reported')

    def test_the_fake_flag_decides_not_the_state(self):
        train_run(self.cfg['root'], 'trial', 'training', self.now + 5, fake=True)
        s = live.Live(self.cfg).state()
        self.assertTrue(s['train']['current']['fake'])
        self.assertEqual(s['phase'], 'run')
        self.assertTrue(s['sentence'].startswith('Building'))
        train_run(self.cfg['root'], '_named', 'training', self.now + 5)
        self.assertTrue(all(r['fake'] for r in live.Live(self.cfg).state()['train']['runs']))

    def test_measures_take_their_comparison_from_their_own_rows(self):
        d = train_run(self.cfg['root'], 'v4', 'training', self.now)
        row = lambda step, st, metric, value, n, **k: dict({'t': iso(self.now - 50), 'step': step, 'set': st, 'metric': metric, 'value': value, 'n': n}, **k)
        wlines(os.path.join(d, 'eval.jsonl'), [
            row(0, 'dev', 'held-out loss, fixed sample', 2.0, 6), row(0, 'dev', 'held-out loss, all rows', 2.2, 8, unit='loss', better='lower'),
            row(0, 'val', 'held-out loss, all rows', 2.4, 5, unit='loss'), row(20, 'dev', 'held-out loss, all rows', 1.1, 8, unit='loss'),
            row(20, 'dev', 'look-and-fix: fault repaired', 0.9, 29, unit='share', better='higher',
                detail={'what': 'a wrong cell is planted', 'reference_v3': 'says what is wrong 80 of 81, right repair call 80'}),
            row(20, 'dev', 'look-and-fix: wrong tone set back', 1.0, 8, unit='share', better='higher', detail={'reference_v3': '14 of 15 (older format)'}),
            row(20, 'dev', 'look-and-fix: false alarms', 0.0, 108, unit='share', better='lower', detail={'reference_v3': '1 in 511 (older format)'}),
            row(20, 'live', 'live builds handed in', 1.0, 1, unit='share', better='higher', detail={'reference_v3': '37 of 38 (other people)'}),
            row(20, 'live', 'live: cells that ran', 1.0, 9, unit='share', better='higher'),
            row(20, 'live', 'live: gap to the true head, seen face, front view, mm', 1.4, 1, unit='mm', better='lower',
                detail={'reference': {'start head': 2.0, 'build with the new table': 1.5, 'best possible': 0.97}}),
            row(20, 'live', 'live: gap to the true head, seen face, 3-D, mm', 0.9, 1, unit='mm', better='lower')])
        c = live.Live(self.cfg).state()['train']['current']
        M = {m['key']: m for m in c['measures']}
        self.assertEqual(len(M), 10)                                # one per name and set: the two "all rows" stay apart
        self.assertEqual(M['dev|held-out loss, all rows']['points'], [[0, 2.2, 8], [20, 1.1, 8]])
        self.assertEqual(M['val|held-out loss, all rows']['points'], [[0, 2.4, 5]])
        refs = lambda k: [(r['label'], r['y'] if r['y'] is None else round(r['y'], 4)) for r in M[k]['refs']]
        self.assertEqual(refs('dev|look-and-fix: fault repaired'), [('v3: 80 of 81', 0.9877)])
        self.assertEqual(refs('dev|look-and-fix: wrong tone set back'), [('v3: 14 of 15', 0.9333)])
        self.assertEqual(refs('dev|look-and-fix: false alarms'), [('v3: 1 in 511', 0.002)])
        self.assertEqual(refs('live|live builds handed in'), [('v3: 37 of 38', 0.9737)])
        self.assertEqual(refs('live|live: cells that ran'), [])     # no figure of its own: none borrowed by a like name
        self.assertEqual(refs('live|live: gap to the true head, seen face, front view, mm'),
                         [('start head', 2.0), ('build with the new table', 1.5), ('best possible', 0.97)])
        self.assertEqual(M['dev|look-and-fix: fault repaired']['what'], 'a wrong cell is planted')
        lead = {m['lead']: m['key'] for m in c['measures'] if m['lead']}
        self.assertEqual(lead, {1: 'dev|held-out loss, all rows', 2: 'live|live builds handed in',
                                3: 'live|live: gap to the true head, seen face, front view, mm',
                                3.5: 'live|live: gap to the true head, seen face, 3-D, mm', 4: 'dev|look-and-fix: fault repaired'})
        self.assertEqual(c['sub'], 'Training loss 1.000 at the last step; held-out loss, all rows (development set) 1.100 at step 20.')
        self.assertEqual((M['dev|held-out loss, fixed sample']['unit'], M['dev|held-out loss, fixed sample']['better']), ('loss', 'lower'))

    def test_a_reference_named_exactly_like_the_measure_is_used(self):
        d = train_run(self.cfg['root'], 'v4', 'training', self.now)
        wlines(os.path.join(d, 'eval.jsonl'), [
            {'t': iso(self.now - 5), 'step': 20, 'set': 'live', 'metric': 'live builds handed in', 'value': 30, 'n': 38, 'unit': 'share'},
            {'t': iso(self.now - 5), 'step': 20, 'set': 'live', 'metric': 'live builds handed in late', 'value': 3, 'n': 38, 'unit': 'share'},
            {'t': iso(self.now - 5), 'step': 20, 'set': 'dev', 'metric': 'look_and_fix', 'value': 60, 'n': 81, 'unit': 'share'},
            {'t': iso(self.now - 5), 'step': 20, 'set': 'dev', 'metric': 'look_and_fix: false alarms', 'value': 1, 'n': 81, 'unit': 'share'}])
        M = {m['metric']: m['refs'] for m in live.Live(self.cfg).state()['train']['current']['measures']}
        self.assertEqual([r['label'] for r in M['live builds handed in']], ['v3: 37 of 38'])
        self.assertEqual([r['label'] for r in M['look_and_fix']], ['v3 run: 80 of 81'])
        self.assertEqual((M['live builds handed in late'], M['look_and_fix: false alarms']), ([], []))

    def test_samples_say_which_set_each_person_is_from(self):
        # 26 Nov: the final model is also built, once, on evaluation people; samples/sets.json says who is in which set
        d = train_run(self.cfg['root'], 'v4', 'training', self.now)
        self.assertEqual(live.Live(self.cfg).state()['train']['current']['samples']['sets'], {})   # no file: one list
        wjson(os.path.join(d, 'samples', 'sets.json'), {'dev50001': 'dev', 'dev50002': 'eval', 'dev59999': 'eval',
                                                         'not a person!': 'eval'})
        self.assertEqual(live.Live(self.cfg).state()['train']['current']['samples']['sets'],
                         {'dev50001': 'dev', 'dev50002': 'eval'})       # only this run's people, only dev or eval
        wjson(os.path.join(d, 'samples', 'sets.json'), {'dev50001': 'training', 'dev50002': 'eval'})
        self.assertEqual(live.Live(self.cfg).state()['train']['current']['samples']['sets'], {'dev50002': 'eval'})
        wjson(os.path.join(d, 'samples', 'sets.json'), ['dev50001'])
        self.assertEqual(live.Live(self.cfg).state()['train']['current']['samples']['sets'], {})

    def test_a_sample_without_a_picture_says_why_and_opens(self):
        d = train_run(self.cfg['root'], 'v4', 'training', self.now)
        sd = os.path.join(d, 'samples', 'step_40', 'dev50001')
        os.remove(os.path.join(sd, 'build.jpg'))
        wjson(os.path.join(sd, 'result.json'), {'finished': False, 'ended': 'the laptop stopped this build', 'failure': 'HarnessError: P25',
                                                'build_picture': None})
        lv = live.Live(self.cfg)
        x = lv.state()['train']['current']['samples']['cells']['dev50001']['40']
        self.assertEqual((x['build'], x['why'], x['ended'], x['trace']), (None, 'the laptop stopped this build', 'the laptop stopped this build', True))
        got = lv.sample('v4', '40', 'dev50001')
        self.assertEqual((got['build'], got['why']), (None, 'the laptop stopped this build'))
        self.assertTrue(got['photo'] and got['trace'])
        # a sample whose own result lists a flagged place: no picture from the grid, the sample route or the picture route
        sd = os.path.join(d, 'samples', 'step_20', 'dev50001')
        old = lv.state()['train']['current']['samples']['cells']['dev50001']['20']
        first = lv
        self.assertEqual(first.picture(old['build'], 'f'), (JPG, 'image/jpeg'))
        wjson(os.path.join(sd, 'result.json'), {'finished': True, 'places': ['quiet_meadow_4k', 'busy_square_02']})
        os.utime(os.path.join(d, 'samples', 'step_20'), (self.now + 9, self.now + 9))
        lv = live.Live(self.cfg)
        x = lv.state()['train']['current']['samples']['cells']['dev50001']['20']
        self.assertEqual((x['photo'], x['build'], x['held']), (None, None, 'flagged'))
        got = lv.sample('v4', '20', 'dev50001')
        self.assertEqual((got['photo'], got['build'], got['held']), (None, None, 'flagged'))
        self.assertNotIn('busy_square_02', json.dumps(got))
        self.assertIsNone(first.picture(old['build'], 'f'))         # an address handed out before the result said so is dead too
        self.assertIsNone(first.picture(old['photo'], 's'))
        ok = first.state()['train']['current']['samples']['cells']['dev50001']['40']
        self.assertIsNotNone(first.picture(ok['photo'], 'f'))       # another sample of the same person is still served

    def events(self, rows, machine=None, plan=None):
        root = os.path.join(self.cfg['root'], 'run')
        wlines(os.path.join(root, 'events.jsonl'), rows)
        if machine is not None:
            wjson(os.path.join(root, 'machine.json'), machine)
        if plan is not None:
            wjson(os.path.join(root, 'plan.json'), plan)
        lv = live.Live(dict(self.cfg, pull_refs=os.path.join(self.tmp, 'none'), pull_out=os.path.join(self.tmp, 'none')))
        lv.scan()
        return lv.state()

    def test_no_progress_is_a_state_of_its_own(self):
        ev = lambda ago, done, **k: dict({'t': iso(self.now - ago), 'who': 'box', 'stage': 'photos', 'block': 'all',
                                          'photos_done': done, 'photos_total': 4}, **k)
        s = self.events([ev(1500, 0), ev(1300, 1), ev(700, 1), ev(40, 1)])
        r = s['run']
        self.assertEqual((s['alarm']['kind'], s['alarm']['label'], s['stale']), ('stuck', 'No progress for', True))
        self.assertAlmostEqual(s['alarm']['since'], self.now - 1300, delta=2)
        self.assertTrue(s['sentence'].startswith('No progress for 22 min: still 1 of 4 people photographed.'), s['sentence'])
        self.assertIn('Reports keep arriving', s['sub'])
        self.assertEqual((r['pace']['photos_per_min'], r['pace']['photos_per_min_rising']), (0.0, 1))   # a pace of zero is shown
        self.assertIsNone(r['eta']['photos_end'])                   # one rise is not a measured end
        s = self.events([ev(1500, 0), ev(1300, 1), ev(700, 1), ev(40, 2)])
        self.assertIsNone(s['alarm'])
        self.assertIsNotNone(s['run']['eta']['photos_end'])         # the count rose at two reports
        s = self.events([ev(500, 1), ev(300, 1), ev(40, 1)])
        self.assertIsNone(s['alarm'])                               # under ten minutes without a move is not yet "no progress"
        self.assertEqual(s['run']['pace']['photos_per_min'], 0.0)
        # photos and builds side by side: no alarm while either count moves; the first batch has half an hour
        bv = lambda ago, done, **k: {'t': iso(self.now - ago), 'who': 'box', 'stage': 'builds', 'block': 'ra_dev',
                                     'batches_done': done, 'batches_total': 10}
        s = self.events([ev(1500, 0), ev(1300, 1), bv(1200, 0), ev(700, 1), bv(650, 0), ev(40, 2)])
        self.assertIsNone(s['alarm'])                               # the photos moved
        s = self.events([ev(1500, 0), ev(1300, 4), bv(1250, 0), bv(650, 0), bv(40, 0)])
        self.assertIsNone(s['alarm'])                               # photos done; the first batch is given 30 min
        s = self.events([ev(2500, 0), ev(2300, 4), bv(2000, 0), bv(650, 0), bv(40, 0)])
        self.assertEqual((s['alarm']['kind'], s['run']['stuck']['unit']), ('stuck', 'batches of builds'))
        s = self.events([ev(2500, 0), ev(2300, 3), bv(2000, 0), bv(1900, 1), ev(1850, 3), bv(40, 1)])
        self.assertTrue(s['sentence'].startswith('No progress for 32 min: still 3 of 4 people photographed and 1 of 10 batches of builds.'), s['sentence'])

    def test_cost_is_counted_up_to_now_with_the_earlier_machines(self):
        rows = [{'t': iso(self.now - 6000), 'who': 'laptop', 'stage': 'push', 'usd_so_far': 0.1, 'note': 'Machine rented'},
                {'t': iso(self.now - 4000), 'who': 'laptop', 'stage': 'push', 'usd_so_far': 0.8,
                 'note': 'First machine deleted after 32 minutes: it corrupted a stored file'},
                {'t': iso(self.now - 3000), 'who': 'laptop', 'stage': 'push', 'usd_so_far': 1.2,
                 'note': 'Second machine never accepted a login and was deleted after 19 minutes; third machine rented'},
                {'t': iso(self.now - 1800), 'who': 'box', 'stage': 'setup', 'usd_so_far': 1.7, 'note': 'Uploads done', 'level': 'info'},
                {'t': iso(self.now - 900), 'who': 'box', 'stage': 'setup', 'note': 'One stream is slow', 'level': 'warn'},
                {'t': iso(self.now - 800), 'who': 'box', 'stage': 'setup', 'note': 'No failed job so far', 'level': 'info'}]
        machine = {'rented_at': iso(self.now - 3600), 'usd_per_hour': 2.0, 'deadline': iso(self.now + 9000), 'state': 'setting_up'}
        s = self.events(rows, machine)
        c = s['run']['cost']
        self.assertEqual((c['machines_before'], c['before_from'], c['state']), (2, 'reports', 'setting up'))
        self.assertAlmostEqual(c['before_usd'], 1.7 - 1800 / 3600 * 2.0, delta=0.011)      # the report's figure less this machine's part
        self.assertAlmostEqual(c['usd'], 0.7 + 2.0, delta=0.011)
        self.assertEqual([x['kind'] for x in s['run']['log']], ['info', 'problem', 'milestone', 'problem', 'problem', 'milestone'])
        again = rows + [dict(rows[-1], t=iso(self.now - 500)), dict(rows[-1], t=iso(self.now - 200))]
        top = self.events(again, machine)['run']['log'][0]          # the same line three times is one entry
        self.assertEqual((top['n'], round(top['t'] - top['first'])), (3, 600))
        self.assertEqual(s['run']['last_problem']['note'], 'One stream is slow')
        s = self.events(rows, dict(machine, spent_before_usd=1.22, machines_before=2))
        c = s['run']['cost']
        self.assertEqual((c['before_usd'], c['before_from'], c['usd']), (1.22, 'machine.json', 3.22))
        s = self.events(rows[:2], machine)                          # the only figure is from before this machine was rented
        self.assertEqual((s['run']['cost']['before_usd'], s['run']['cost']['usd']), (0.8, 2.8))
        s = self.events(rows[:1], dict(machine, state='released'))  # a released machine is no longer counted up
        self.assertEqual((s['run']['cost']['basis'], s['run']['cost']['usd'], s['run']['cost']['off']), ('reported', 0.1, True))
        s = self.events([{'t': iso(self.now - 600), 'who': 'box', 'stage': 'setup', 'note': 'x'}], machine)   # no usd in the reports
        self.assertEqual((s['run']['cost']['usd'], s['run']['cost']['before_usd']), (2.0, None))

    def test_planned_times_until_measured_ones_exist(self):
        ev = lambda ago, done, **k: dict({'t': iso(self.now - ago), 'who': 'box', 'stage': 'photos', 'block': 'all',
                                          'photos_done': done, 'photos_total': 4}, **k)
        hm = lambda t: time.strftime('%H:%M', time.localtime(t))
        t1, t2, t3 = self.now + 1800, self.now + 3600, self.now + 5400
        plan = {'photos_end': hm(t1), 'builds_start': hm(t1), 'builds_end': hm(t2), 'run_end': hm(t3), 'behind_min': 60,
                'why': 'set-up restarted twice', 'written_at': iso(self.now - 60)}
        s = self.events([ev(300, 0), ev(60, 1)], plan=plan)
        r = s['run']
        self.assertEqual(s['sentence'], f'Making photos: 1 of 4 people done. The data run is planned to end {live.clock(t3)}.')
        self.assertEqual(s['sub'], f'Photos are planned to end {live.clock(t1)}. Builds are planned to start {live.clock(t1)}. '
                                   f'Builds are planned to end {live.clock(t2)}.')
        self.assertEqual(r['behind'], {'min': 60, 'why': 'set-up restarted twice', 'from': 'plan'})
        self.assertEqual([hm(g['planned_end']) if g['planned_end'] else None for g in r['stages']], [None, hm(t1), hm(t2), hm(t3)])
        self.assertEqual([g['measured_end'] for g in r['stages']], [None] * 4)
        s = self.events([ev(400, 0), ev(300, 1), ev(60, 2)], plan=plan)
        self.assertIn(f'(measured; planned {live.clock(t1)}).', s['sub'])
        self.assertTrue(s['sub'].startswith('Photos end about '))
        self.assertIsNotNone(s['run']['stages'][1]['measured_end'])
        self.assertIsNotNone(s['run']['late_min'])
        s = self.events([ev(400, 0), ev(60, 1)], plan={'run_end': 'soon', 'behind_min': 'x'})     # a broken plan is no plan
        self.assertTrue(s['sentence'].endswith('No end time yet.'))
        self.assertIsNone(s['run']['behind'])

    def test_deferred_blocks_are_left_out_of_the_totals(self):
        cfg = dict(self.cfg, planned={'people': 100, 'photos': 250, 'batches': 30,
                                      'blocks': {'ra_trn': 60, 'ra_dev': 10, 'ra_test_full': 20, 'ra_test_small': 10}})
        ev = lambda ago, trn, dev: {'t': iso(self.now - ago), 'who': 'box', 'stage': 'photos', 'block': 'all',
                                    'photos_done': trn + dev, 'photos_total': 100, 'batches_done': 0,
                                    'people': {'trn': {'done': trn, 'total': 60, 'on_laptop': False},
                                               'dev': {'done': dev, 'total': 10, 'on_laptop': dev == 10},
                                               'test_full': {'done': 0, 'total': 20, 'on_laptop': False},
                                               'test_small': {'done': 0, 'total': 10, 'on_laptop': False}}}
        root = os.path.join(cfg['root'], 'run')
        wlines(os.path.join(root, 'events.jsonl'), [ev(400, 5, 2), ev(200, 12, 6), ev(30, 20, 10)])
        r = live.Live(cfg).state()['run']                           # no plan file: every block counts
        self.assertEqual((r['photos']['done'], r['photos']['total'], r['photos']['unit'], r['deferred']), (30, 100, 'people', []))
        wjson(os.path.join(root, 'plan.json'), {'run_end': '23:59', 'builds_end': '23:00', 'builds_end_range': ['22:30', '23:30'],
                                                'deferred_blocks': ['test_full', 'ra_test_small'], 'written_at': iso(self.now - 100)})
        s = live.Live(cfg).state()
        r = s['run']
        self.assertEqual((r['photos']['done'], r['photos']['total'], r['photos']['unit']), (30, 70, 'people'))
        self.assertEqual([(d['key'], d['people']) for d in r['deferred']], [('test_full', 20), ('test_small', 10)])
        self.assertTrue(s['sentence'].startswith('Making photos: 30 of 70 people done. The data run is planned to end 23:59'))
        self.assertIn('Builds are planned to end 23:00 (between 22:30 and 23:30).', s['sub'])
        by = {b['key']: b for b in r['blocks']}
        self.assertEqual((by['dev']['photos_done'], by['dev']['photos_total'], by['dev']['photos_on_laptop'], by['dev']['deferred']), (10, 10, True, False))
        self.assertTrue(by['test_full']['deferred'])
        self.assertEqual((r['batches']['total'], r['batches']['with_deferred']), (30, True))   # only an all-blocks total is known
        self.assertEqual(r['stages'][1]['total'], 70)
        self.assertEqual(r['pace']['photos_per_min_rising'], 2)
        # the run's own per-block batches: a total it marks as not final is no total; the sum is "known so far"
        bt = lambda ago, d, trn: dict(ev(ago, 20, 10), stage='builds', batches_done=d, batches_total=6, batches={
            'dev': {'done': d, 'total': 6, 'total_is_final': True}, 'trn': trn,
            'test_full': {'done': 0, 'total': 0, 'total_is_final': False, 'deferred': True},
            'test_small': {'done': 0, 'total': 0, 'total_is_final': False, 'deferred': True}})
        nope = {'done': 0, 'total': 0, 'total_is_final': False}
        wlines(os.path.join(root, 'events.jsonl'), [ev(900, 5, 2), ev(800, 20, 10), bt(600, 0, nope), bt(300, 2, nope), bt(20, 4, nope)])
        s = live.Live(cfg).state()
        r = s['run']
        self.assertEqual((r['batches']['done'], r['batches']['total'], r['batches']['open'], r['batches']['with_deferred']), (4, 6, ['Train'], False))
        self.assertIn('Building: 4 of 6 batches known so far (more batches of Train are still to come).', s['sentence'])
        self.assertIsNone(r['eta'].get('builds_end'))               # no end is measured from a part of the total
        self.assertIn('Builds are planned to end 23:00', s['sentence'] + s['sub'])
        by = {b['key']: b for b in r['blocks']}
        self.assertEqual((by['trn']['batches_total'], by['trn']['batches_open'], by['dev']['batches_total']), (None, True, 6))
        wlines(os.path.join(root, 'events.jsonl'), [ev(900, 5, 2), ev(800, 20, 10), bt(600, 0, nope), bt(300, 6, nope), bt(20, 6, nope)])
        r = live.Live(cfg).state()['run']
        self.assertEqual(r['stages'][2]['state'], 'now')            # every counted batch is done, but Train is not counted: not "done"
        wlines(os.path.join(root, 'events.jsonl'), [ev(900, 5, 2), ev(800, 20, 10), bt(600, 0, nope), bt(300, 6, nope),
                                                    {'t': iso(self.now - 100), 'who': 'laptop', 'stage': 'export', 'block': 'dev', 'note': 'export of the block done'},
                                                    {'t': iso(self.now - 50), 'who': 'laptop', 'stage': 'chunk', 'block': 'dev', 'note': 'checked'}])
        s = live.Live(cfg).state()                                  # one block's export is not the run's
        self.assertEqual((s['run']['stage'], s['run']['stages'][3]['state']), ('builds', 'todo'))
        self.assertTrue(s['sentence'].startswith('Making photos: 30 of 70 people done. Building: 6 of 6 batches known so far'), s['sentence'])
        # 25 Nov: the page said "111 of 76": Train's done batches were counted, its batches queued so far were not
        part = {'done': 2, 'total': 10, 'total_is_final': False}
        wlines(os.path.join(root, 'events.jsonl'), [ev(900, 5, 2), ev(800, 20, 10), bt(600, 0, nope), bt(300, 4, part), bt(20, 6, dict(part, done=5))])
        s = live.Live(cfg).state()
        r = s['run']
        self.assertEqual((r['batches']['done'], r['batches']['total'], r['batches']['open']), (11, 16, ['Train']))
        self.assertIn('Building: 11 of 16 batches known so far (more batches of Train are still to come).', s['sentence'])
        self.assertIsNone(r['eta'].get('builds_end'))
        self.assertEqual(r['stages'][2]['state'], 'now')
        trn = {'done': 1, 'total': 20, 'total_is_final': True}
        wlines(os.path.join(root, 'events.jsonl'), [ev(900, 5, 2), ev(800, 20, 10), bt(600, 0, nope), bt(300, 6, trn), bt(20, 6, dict(trn, done=3))])
        r = live.Live(cfg).state()['run']
        self.assertEqual((r['batches']['done'], r['batches']['total'], r['batches']['open']), (9, 26, []))
        self.assertIsNotNone(r['eta'].get('builds_end'))

    def test_the_start_head_is_not_a_person(self):
        wbytes(os.path.join(self.cfg['pull_refs'], 'pool_start', '1_0001', 'dev50001', 'ref1.png'), PNG)
        wbytes(os.path.join(self.cfg['pull_refs'], 'pool_start', 'start', 'ref1.png'), PNG)
        lv = live.Live(self.cfg)
        lv.scan()
        self.assertEqual(lv.state()['run']['on_disk']['people'], 4)
        # ... but a block's own person whose photos the start-head job made is counted, under the block of the draw
        draw = os.path.join(self.tmp, 'ra_eval_posed')
        wjson(os.path.join(draw, 'dev50009', 'target.json'), {'person_id': 'dev50009', 'env': {'record': {'hdri_id': 'quiet_meadow_4k'}}})
        wbytes(os.path.join(self.cfg['pull_refs'], 'pool_start', 'dev50009', 'ref1.png'), PNG)
        wbytes(os.path.join(self.cfg['pull_refs'], 'pool_start', 'r3a_pool_mean', 'pool_T1_022.png'), PNG)
        lv = live.Live(dict(self.cfg, draws=self.cfg['draws'] + [os.path.join(self.tmp, 'ra_*')]))
        lv.scan()
        d = lv.state()['run']['on_disk']
        self.assertEqual((d['people'], d['by_block']['eval']['people']), (5, 1))


class LiveServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        server.QUIET = True
        cls.tmp = tempfile.mkdtemp(prefix='explorer_live_test_')
        cls.config = os.path.join(cls.tmp, 'explorer.json')
        wjson(cls.config, {'schema': 'chargen-explorer/1', 'datasets': [], 'cache_root': os.path.join(cls.tmp, 'cache'),
                           'live': build(cls.tmp)})
        cls.holder = server.LiveHolder(cls.config)
        cls.srv = server.make_server(data.Store(data.load_config(cls.config)), port=0,
                                     sets=server.SetsHolder(cls.config), live=cls.holder)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True).start()
        cls.holder.get().scan()

    @classmethod
    def tearDownClass(cls):
        cls.holder.get().stop()
        cls.srv.shutdown()
        cls.srv.server_close()
        shutil.rmtree(cls.tmp, True)

    def call(self, path, headers=None):
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=10)
        try:
            c.request('GET', path, headers=headers or {})
            r = c.getresponse()
            return r.status, dict(r.getheaders()), r.read()
        finally:
            c.close()

    def test_routes(self):
        code, _, body = self.call('/api/sets')
        self.assertTrue(json.loads(body)['live'])
        for path in ('/live.js', '/live.css'):
            self.assertEqual(self.call(path)[0], 200)
        with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'sets.html'), 'rb') as f:
            page = f.read()
        self.assertIn(b'<script src="/live.js"></script>', page)
        self.assertIn(b'id="v-live"', page)
        code, head, body = self.call('/api/live')
        self.assertEqual(code, 200)
        self.assertEqual(head['Cache-Control'], 'no-store')
        s = json.loads(body)
        tok = s['run']['builds_new'][0]['build']
        code, head, raw = self.call(f'/live/pic/f/{tok}')
        self.assertEqual((code, raw, head['Content-Type']), (200, JPG, 'image/jpeg'))
        self.assertEqual(self.call('/live/pic/f/' + '0' * 32)[0], 404)
        self.assertEqual(self.call('/live/pic/x/' + tok)[0], 404)
        self.assertEqual(self.call('/api/live/sample?run=v4&step=1&person=dev50001')[0], 404)
        self.assertEqual(self.call('/api/live?run=..%2Fx')[0], 200)

    def test_other_sites_are_refused(self):
        self.assertEqual(self.call('/api/live', {'Sec-Fetch-Site': 'cross-site'})[0], 403)
        self.assertEqual(self.call('/live/pic/f/' + '0' * 32, {'Origin': 'http://evil.example'})[0], 403)
        self.assertEqual(self.call('/api/live', {'Host': 'evil.example'})[0], 403)


if __name__ == '__main__':
    unittest.main()
