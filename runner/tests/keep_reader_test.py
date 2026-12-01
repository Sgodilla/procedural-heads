"""Tests for runner/keep_reader.py (L1a, 16-17 Nov 2026): the adult judge reader of keep time over a judge round, and
open_keep (the launcher's stop-record step after any KeepRun open; the coordinator's MUST with L1c v3). Patch 4 (v2
review NIT 7): keep time through the reader and open_keep on restart moved to keep_reader_keep_test.py, which loads
this module's fixtures by path; each module runs well inside one slot3 hold.

No Vast, ssh, judge, model or network: the judge box is runner/tests/fake_vastbox.py's folder (box_round_test.Box),
lj_adult.py is runner/tests/fake_lj_adult.py (lj_adult's output format through fake_judge.py), and the box's clock is
this machine's (the clock session runs over a local bash pipe). With runner/keep_time.py in the tree (L1c v3,
b878166), keep time runs for real through L1c's own fixtures (keep_time_test.KeepCase and FakeScreen).

Every judge round runs inside judge_session() (ruling 1, L1a fix round 1): the Judge fixture holds the session open
for the test and leaves it at cleanup (the box is torn down there if a test left it up). The module runs with a temp
HOME and the loaded modules' defaults patched to temp paths, and checks at its end that the real stop folders did not
change (l1a_isolation; review SHOULD 7).

  TMPDIR=<scratch dir> PYTHONDONTWRITEBYTECODE=1 <the lfm3-probe venv python> -I -B runner/tests/keep_reader_test.py
"""
import contextlib
import datetime
import io
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BRT = _load('l1a_box_round_test_for_reader', os.path.join(HERE, 'box_round_test.py'))
KR = _load('l1a_keep_reader_under_test', os.path.join(ROOT, 'runner', 'keep_reader.py'))
JS = _load('l1a_judge_setup_for_reader_test', os.path.join(ROOT, 'runner', 'judge_setup.py'))
BR, ST = KR.BR, KR.BR.ST
if ROOT not in sys.path:
    sys.path.append(ROOT)
from testneeds import lfm3_reason, needs_file  # noqa: E402
HAVE_KT = os.path.isfile(os.path.join(ROOT, 'runner', 'keep_time.py'))
# keep_time_test.py's fixtures load r2's counter (oracle_r2), which needs the LFM3 tokenizer and chat template:
# without them the keep-time tests (keep_reader_keep_test.py) skip with LFM3_WHY, and this file's own tests still run
LFM3_WHY = lfm3_reason() if HAVE_KT else None
KTT = (_load('l1a_keep_time_test_for_reader', os.path.join(HERE, 'keep_time_test.py'))
       if HAVE_KT and LFM3_WHY is None else None)
FAKE_LJ = os.path.join(HERE, 'fake_lj_adult.py')

# A judge round stages the adults-only judge's code (keep_reader.JUDGE_FILES under mh_trial/judge/), which was removed
# from the pipeline and is not in every copy of this repository: every test that prepares a round skips without it.
needs_judge_code = needs_file(tuple(f'mh_trial/judge/{n}' for n in KR.JUDGE_FILES),
                              'the adults-only judge (removed from the pipeline)')
UTC = datetime.timezone.utc
RULING = 'L1a reader test ruling (fake vastbox only)'
BASE = tempfile.mkdtemp(prefix='l1a_reader_')
ISO = BRT.ISO_MOD.Isolation(BASE)


def setUpModule():
    ISO.start(BR, ST, BRT.BR, BRT.ST)


def tearDownModule():
    try:
        ISO.stop()
    finally:
        for d in (BASE, BRT.BASE) + ((KTT.BASE,) if KTT else ()):
            shutil.rmtree(d, ignore_errors=True)


def now_utc():
    return datetime.datetime.now(UTC)


def png_bytes(seed, size=8):
    """A real SIZE x SIZE RGB PNG of noise (patch 8: real lj_adult decodes its images); no render or photo."""
    import random
    import struct
    import zlib
    rng = random.Random(seed)
    raw = b''.join(b'\x00' + bytes(rng.randrange(256) for _ in range(3 * size)) for _ in range(size))

    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data) & 0xffffffff)
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', size, size, 8, 2, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b''))


class Judge:
    """A prepared judge round on a fake box, inside its judge_session (rent, check, tools and judge code staged, verify
    run); the session is left at the test's cleanup."""

    def __init__(self, test, tmp, run_id, seconds=1.2, fail_once=None):
        self.t, self.tmp = test, tmp
        self.B = BRT.Box(tmp)
        test.addCleanup(BRT.stop_box, test, self.B)          # patch 4 v2: no fake outlives its test
        p = mock.patch.dict(os.environ, {'FAKE_VB_CONF': self.B.conf})
        p.start()
        test.addCleanup(p.stop)
        old = signal.signal(signal.SIGINT, signal.default_int_handler)
        test.addCleanup(signal.signal, signal.SIGINT, old)
        self.stack = contextlib.ExitStack()
        test.addCleanup(self.close)
        self.models = os.path.join(self.B.root, 'models')
        for name, repo, rev in JS.MODELS:
            BRT.write(os.path.join(self.models, name, 'chargen_revision.json'),
                      json.dumps({'repo': repo, 'revision': rev}))
        self.d_root = os.path.join(tmp, 'RD')
        os.makedirs(os.path.join(self.d_root, 'box_round'))
        self.store = ST.StopStore(home=os.path.join(tmp, 'round_stops'), mirror=False)
        self.cfg = BR.Config(home=os.path.join(tmp, 'rhome'), data_root=os.path.join(self.d_root, 'box_round'),
                             d_root=self.d_root, vastbox=BRT.FAKE_VB, python=sys.executable,
                             ssh_key=BRT.write(os.path.join(tmp, 'keys', 'k'), 'not a key\n'), box_w=self.B.w,
                             box_python=sys.executable, timer_root=self.B.root, cgroup_root=self.B.cg,
                             stops=self.store, credit=lambda env=None: None, adopt_running=lambda: '',
                             sleep=lambda s: time.sleep(0.1), git_sha=BRT.file_sha, probe=self.B.probe,
                             ssh_argv=lambda st, cmd: ['bash', '-c', cmd])
        self.run_id = run_id
        self.cmd = '{py} -I ' + FAKE_LJ + ' --images {images} --out {out} --seconds ' + str(seconds) + \
            (f' --fail-once {fail_once}' if fail_once else '')
        self.reader = None
        self.rnd = self.new_round()

    def session(self, r, reader=None):
        return KR.judge_session(r, RULING, reader=reader, rent={'gpu': 'H100 SXM'}, install=False,
                                models=self.models, poll_s=0)

    def new_round(self):
        """A new judge round inside its own session (held open until close()); the reader moves to it."""
        r = BR.BoxRound.open(self.cfg, self.run_id, 'judge', RULING)
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                reader = self.stack.enter_context(self.session(r, self.reader))
            except KR.ReaderError as e:                      # the fixture's judge session must open, in session()
                self.t.fail(f'the judge session did not open: {e}')
        if self.reader is None:
            reader.judge_cmd = self.cmd
            self.reader = reader
        self.assertIs(reader, self.reader)
        return r

    def assertIs(self, a, b):
        self.t.assertIs(a, b)

    def close(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.stack.close()

    def teardown(self, r=None):
        with contextlib.redirect_stdout(io.StringIO()):
            return (r or self.rnd).teardown('test end', RULING)


def wait_collect(test, kr, limit=40):
    t0 = time.time()
    while time.time() - t0 < limit:
        st = kr.collect()
        if st is not None:
            return st
        time.sleep(0.25)
    test.fail(f'no collect answer in {limit} s')


# ===================================================================================================== the reader alone
class TestSpecImageNames(unittest.TestCase):
    """check_spec alone (patch 4): an image is <sha256>.jpg or <sha256>.png, named by its own sha256."""

    def base(self, images):
        return {'run_id': 'r3a-l1a-reader-1', 'read_id': 'k0000', 'attempt': 1, 'stage_dir': '/nonexistent',
                'out_name': 'k0000.json', 'images': images}

    def test_names(self):
        h, h2 = 'a' * 64, 'b' * 64
        for images in ({f'{h}.png': h}, {f'{h}.jpg': h}, {f'{h}.png': h, f'{h2}.jpg': h2}):
            with self.subTest(ok=sorted(images)):
                self.assertIs(KR.JudgeReader.check_spec(self.base(images))['images'], images)
        for images in ({f'{h}.png': h2}, {f'{h2}.png': h}, {f'{h}.jpg': h2},          # name and sha256 disagree
                       {f'{h}.PNG': h}, {f'{h}.JPG': h}, {f'{h}.jpeg': h}, {f'{h}.webp': h}, {f'{h}.gif': h},
                       {f'{h}.tif': h}, {f'{h}.png.jpg': h}, {f'{h}.jpg.png': h}, {h: h}, {f'{h}.': h},
                       {f'x{h}.png': h}, {f'{h}.png': 'A' * 64}, {f'{"A" * 64}.png': 'A' * 64},
                       {f'{h}.png': h, f'{h2}.webp': h2}):
            with self.subTest(bad=sorted(images)), self.assertRaises(KR.ReaderError) as cm:
                KR.JudgeReader.check_spec(self.base(images))
            self.assertIn('<sha256>.jpg or <sha256>.png', str(cm.exception))


class TestRedact(unittest.TestCase):
    def test_redact(self):
        """Patch 8: the round journal's text names no run ID (the read's own, any r3a block's, the run folder under
        keep/) and no sha256 (an image's name)."""
        h = 'a' * 40 + 'B' * 24
        text = (f'/root/l1a/b/keep-dev-a1/data/keep/g14-x.y/dev/{h}.png {h} r3a-blk_07.v2 and /keep/other-run/k/a1 '
                'stays: lj_adult.py line 82, torch.OutOfMemoryError, sha 0123abcd; run g14-x.y ended')
        got = KR.redact(text, ('g14-x.y', None, ''))
        self.assertEqual(got, '/root/l1a/b/keep-dev-a1/data/keep/<run>/dev/<sha256>.png <sha256> <run> and '
                              '/keep/<run>/k/a1 stays: lj_adult.py line 82, torch.OutOfMemoryError, sha 0123abcd; '
                              'run <run> ended')


@needs_judge_code
class TestReader(unittest.TestCase):
    RUN = 'r3a-l1a-reader-1'

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='t_', dir=BASE)
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.J = Judge(self, self.tmp, self.RUN)
        self.reader = self.J.reader

    def spec(self, read_id='k0000', attempt=1, n=3, salt='', exts=('jpg',), real_png=False):
        sd = os.path.join(self.tmp, 'keep', read_id, 'stage')
        os.makedirs(sd, exist_ok=True)
        images = {}
        for i in range(n):
            ext = 'png' if real_png else exts[i % len(exts)]
            head = b'\x89PNG\r\n\x1a\n' if ext == 'png' else b'\xff\xd8\xff\xe0'
            b = png_bytes(i) if real_png else head + b' L1a fake render %d%s' % (i, salt.encode())
            h = BRT.sha(b)
            BRT.write(os.path.join(sd, f'{h}.{ext}'), b)
            images[f'{h}.{ext}'] = h
        return {'run_id': self.RUN, 'read_id': read_id, 'attempt': attempt, 'stage_dir': sd, 'images': images,
                'out_name': f'{read_id}.json'}

    def wait(self, spec, limit=30):
        t0 = time.time()
        while time.time() - t0 < limit:
            st, path = self.reader.poll(spec)
            if st != 'running':
                return st, path
            time.sleep(0.2)
        self.fail('the read did not end')

    def test_a_read(self):
        s = self.spec()
        pid = self.reader.launch(s)
        self.assertTrue(self.reader.alive(s))
        self.assertEqual(self.reader.poll(s), ('running', None))
        st, path = self.wait(s)
        self.assertEqual(st, 'done')
        self.assertTrue(BRT._under(path, self.J.d_root))                    # D: only
        with open(path) as f:
            J = json.load(f)
        self.assertEqual(J['images'], s['images'])
        self.assertEqual(self.reader.poll(s), ('done', path))               # from the journal, no second fetch
        self.assertEqual(len([c for c in self.J.B.calls() if c[0] == 'get']), 1)
        self.assertFalse(self.reader.alive(s))
        ev = [e['ev'] for e in self.reader._events(self.RUN)]
        self.assertEqual(ev, ['launch_begin', 'launched', 'fetched'])
        staged = [e for e in self.J.rnd.events if e['ev'] == 'staged']
        self.assertEqual([e['name'] for e in staged], ['l1a_tools', 'judge_code', 'keep-k0000-a1'])
        self.assertEqual(staged[-1]['files'], 3)
        self.assertGreater(pid, 0)
        launch = [c[1] for c in self.J.B.calls() if c[0] == 'ssh' and 'fake_lj_adult.py' in c[1]]
        self.assertEqual(len(launch), 1)                                    # lj_adult under the judge's declared env
        self.assertEqual({c[3] for c in self.J.B.calls() if c[0] == 'ssh' and "' pid " in c[1]},
                         {str(BR.PROBE_TIMEOUT_S)})                         # patch 4 v2, NIT 2: 120 s, as the read
        self.assertIn('export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 '
                      'TOKENIZERS_PARALLELISM=false; unset HF_TOKEN HUGGING_FACE_HUB_TOKEN;', launch[0])
        self.assertEqual(BR.declared_env('judge'), ((), BR.JUDGE_SET))
        self.J.teardown()
        self.assertEqual(self.reader.poll(s), ('done', path))               # still there after the box is gone

    def test_a_read_of_png_images(self):
        """Patch 4 (for P26b's G14 judge read): stripped PNGs whose sha256 is pinned go as they are, never converted;
        a read may mix them with JPEGs."""
        s = self.spec(n=4, exts=('png', 'jpg'))
        self.assertEqual(sorted(n.rsplit('.', 1)[1] for n in s['images']), ['jpg', 'jpg', 'png', 'png'])
        self.reader.launch(s)
        st, path = self.wait(s)
        self.assertEqual(st, 'done')
        with open(path) as f:
            self.assertEqual(json.load(f)['images'], s['images'])          # the judge read every image, PNGs too
        staged = [e for e in self.J.rnd.events if e['ev'] == 'staged']
        self.assertEqual((staged[-1]['name'], staged[-1]['files']), ('keep-k0000-a1', 4))
        self.J.teardown()

    def test_four_view_blips_then_an_answer_go_on(self):
        """Patch 4 (v2 review SHOULD): one ssh blip never ends a read. Four views in a row with no answer, each
        journalled and followed by a pause, then an answer: poll goes on and the read ends done."""
        s = self.spec()
        self.reader.launch(s)
        got = []
        self.J.cfg.sleep = lambda sec: (got.append(sec), time.sleep(0.1))
        self.J.B.faults({'ssh_rc': 255, 'ssh_rc_match': "' pid ", 'ssh_rc_times': 4})     # four blips in a row
        try:
            st, _ = self.reader.poll(s)
        except BR.BoxFault as e:
            self.fail(f'four blips ended the read: {e}')
        finally:
            self.J.B.faults({})
        self.assertIn(st, ('running', 'done'))
        ev = self.reader._events(self.RUN)
        self.assertEqual([e['n'] for e in ev if e['ev'] == 'poll_unknown'], [1, 2, 3, 4])
        self.assertEqual([e['after_unknown'] for e in ev if e['ev'] == 'poll_answered'], [4])
        self.assertEqual(got, [BR.UNKNOWN_PAUSE_S] * 4)
        self.assertEqual(self.wait(s)[0], 'done')
        self.J.teardown()

    def test_five_view_blips_in_a_row_end_the_judge_session(self):
        """Patch 4: the UNKNOWN_LIMIT-th view in a row with no answer raises BoxFault, which ends the session: the box
        is torn down at once (keep_time's collect() does not catch it)."""
        s = self.spec()
        self.reader.launch(s)
        r = self.J.rnd
        self.J.B.faults({'ssh_rc': 255, 'ssh_rc_match': "' pid "})
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(BR.BoxError) as cm:
            with r.session(RULING):
                self.reader.poll(s)
        self.J.B.faults({})
        self.assertIsInstance(cm.exception, BR.BoxFault)                    # K8: never a plain BoxError
        self.assertIn('5 polls in a row had no answer', str(cm.exception))
        ev = self.reader._events(self.RUN)
        self.assertEqual([e['n'] for e in ev if e['ev'] == 'poll_unknown'], [1, 2, 3, 4, 5])
        self.assertTrue(r.state()['deleted'])

    def test_a_dead_watchdog_in_a_view_raises_at_once(self):
        """K2 (patch 4 v2, review NIT 7): only a view with no answer is retried; WatchdogDead (the box has no local
        watchdog) is raised at once: no poll_unknown line, no pause."""
        s = self.spec()
        self.reader.launch(s)
        os.kill(self.J.rnd.state()['watchdog_pid'], signal.SIGKILL)
        t0 = time.time()
        while self.J.B.alive(self.J.rnd.state()['watchdog_pid']) and time.time() - t0 < 10:
            time.sleep(0.05)
        got = []
        self.J.cfg.sleep = got.append
        with self.assertRaises(BR.BoxError) as cm:
            self.reader.poll(s)
        self.assertIsInstance(cm.exception, BR.WatchdogDead)
        self.assertEqual([e for e in self.reader._events(self.RUN) if e['ev'] == 'poll_unknown'], [])
        self.assertEqual(got, [])

    def test_launch_refusals(self):
        s = self.spec()
        BRT.write(os.path.join(s['stage_dir'], 'extra.jpg'), b'x')
        with self.assertRaises(KR.ReaderError):
            self.reader.launch(s)
        os.remove(os.path.join(s['stage_dir'], 'extra.jpg'))
        n = sorted(s['images'])[0]
        with open(os.path.join(s['stage_dir'], n), 'ab') as f:
            f.write(b'!')
        with self.assertRaises(Exception) as cm:
            self.reader.launch(s)
        self.assertIsInstance(cm.exception, KR.ReaderError)               # the reader's own check, before a bundle
        self.assertFalse([c for c in self.J.B.calls() if c[0] == 'put' and 'keep-' in c[1]])
        self.assertFalse([e for e in self.reader._events(self.RUN) if e['ev'] == 'launch_begin'])
        for bad in (dict(s, attempt=3), dict(s, out_name='x.txt'), dict(s, read_id='../k'),
                    dict(s, images={'a.jpg': 'b' * 64}), dict(s, images={})):
            with self.subTest(bad=str(bad)[:60]), self.assertRaises(KR.ReaderError):
                self.reader.launch(bad)
        with self.assertRaises(KR.ReaderError) as cm:                        # NIT: the round's run only
            self.reader.launch(dict(s, run_id='r3a-l1a-another-run'))
        self.assertIn("is not the round's run", str(cm.exception))
        self.assertFalse([e for e in self.reader._events('r3a-l1a-another-run')])
        s2 = self.spec('k0001')
        self.reader.launch(s2)
        with self.assertRaises(KR.ReaderError):                              # once per attempt
            self.reader.launch(s2)
        self.wait(s2)
        self.J.teardown()

    def test_never_launched_is_lost_and_dead(self):
        s = self.spec()
        self.assertEqual(self.reader.poll(s), ('lost', None))
        self.assertFalse(self.reader.alive(s))
        self.J.teardown()

    def test_a_dead_attempt_is_lost(self):
        s = self.spec()
        self.reader.cfg = self.J.cfg
        self.reader.judge_cmd = self.J.cmd + f' --fail-once {os.path.join(self.tmp, "failed_once")}'
        self.reader.launch(s)
        self.assertEqual(self.wait(s), ('lost', None))
        self.assertFalse(self.reader.alive(s))
        self.J.teardown()

    # ------------------------------------------------------------------ patch 8: the round journal
    def assert_no_ids(self, rec, s):
        """REC (a round journal record) names no run ID, image name or image sha256, and no image folder."""
        line = json.dumps(rec)
        ids = sorted(s['images']) + sorted(s['images'].values())
        for x in [self.RUN, 'r3a-', os.path.join('keep', self.RUN)] + ids:
            self.assertNotIn(x, line)

    def test_a_dead_attempt_s_log_tail_is_in_the_round_journal_before_teardown(self):
        """Patch 8: an attempt found dead without an output has its rc, its folder's files and the last TAIL_BYTES of
        its log journalled in the round journal (and its D: mirror) before poll() answers 'lost', so before any
        teardown; once per attempt; no run ID, image name or sha256 in it (the fake printed all three)."""
        s = self.spec(exts=('png', 'jpg'))
        self.reader.judge_cmd = self.J.cmd + f' --fail-once {os.path.join(self.tmp, "failed_once")} --fail-noise 6000'
        self.reader.launch(s)
        self.assertEqual(self.wait(s), ('lost', None))
        self.assertFalse(self.reader.alive(s))
        self.assertEqual(self.reader.poll(s), ('lost', None))
        tails = [e for e in self.J.rnd.events if e['ev'] == 'attempt_tail']
        self.assertEqual(len(tails), 1)                                      # once per attempt
        t = tails[0]
        self.assertEqual((t['read_id'], t['attempt'], t['ok'], t['folder'], t['rc']), ('k0000', 1, True, True, 1))
        self.assertTrue(t['why'].startswith('poll: '))
        self.assertTrue(t['log_tail'].rstrip().endswith('FAKE_LAST_LINE torch.OutOfMemoryError: CUDA out of memory '
                                                        '(fake)'))
        self.assertIn('fake failure (no OUT)', t['log_tail'])
        self.assertLessEqual(len(t['log_tail']), KR.TAIL_BYTES)
        fetch = [c[1] for c in self.J.B.calls() if c[0] == 'ssh' and KR.TAIL_MARK in c[1]]
        self.assertEqual(len(fetch), 1)                                      # one ssh, and only the log's tail
        self.assertIn(f'tail -c {KR.TAIL_BYTES} log', fetch[0])
        self.assertEqual(t['log_tail'].count('<sha256>'), 2 * len(s['images']))     # each image's name and sha256
        self.assertEqual(sorted(n for n, _ in t['files']), ['log', 'pid', 'rc'])
        self.assertGreater(dict(t['files'])['log'], 6000)                   # the whole log is longer than its tail
        self.assert_no_ids(t, s)
        with open(os.path.join(self.J.rnd.data_dir, 'round.jsonl'), encoding='utf-8') as f:
            mirror = [json.loads(x) for x in f if x.strip()]
        self.assertEqual([e for e in mirror if e['ev'] == 'attempt_tail'], [t])   # the D: mirror holds it too
        self.J.teardown()
        ev = [e['ev'] for e in self.J.rnd.events]
        self.assertLess(ev.index('attempt_tail'), ev.index('teardown'))

    def test_a_tail_with_no_answer_is_journalled_and_the_read_goes_on(self):
        """Patch 8: the tail is a diagnosis: a fetch with no answer is journalled (ok False, no ID in its error) and
        poll still answers 'lost'; the next dead view fetches it again; after an answered fetch, none."""
        s = self.spec()
        self.reader.judge_cmd = self.J.cmd + f' --fail-once {os.path.join(self.tmp, "failed_once")}'
        self.reader.launch(s)
        self.J.B.faults({'ssh_rc': 255, 'ssh_rc_match': KR.TAIL_MARK})
        try:
            self.assertEqual(self.wait(s), ('lost', None))
        finally:
            self.J.B.faults({})
        tails = [e for e in self.J.rnd.events if e['ev'] == 'attempt_tail']
        self.assertEqual([e['ok'] for e in tails], [False])
        self.assert_no_ids(tails[0], s)
        self.assertFalse(self.reader.alive(s))                               # answered now
        self.assertEqual(self.reader.poll(s), ('lost', None))
        tails = [e for e in self.J.rnd.events if e['ev'] == 'attempt_tail']
        self.assertEqual([(e['ok'], e['why'].split(':')[0]) for e in tails], [(False, 'poll'), (True, 'alive')])
        self.assertEqual(tails[-1]['rc'], 1)
        self.J.teardown()

    def test_a_running_or_done_attempt_has_no_tail(self):
        """Patch 8: only an attempt dead without an output gets a tail: a running one and a done one do not."""
        s = self.spec()
        self.reader.launch(s)
        self.assertEqual(self.reader.poll(s), ('running', None))
        self.assertTrue(self.reader.alive(s))
        self.assertEqual(self.wait(s)[0], 'done')
        self.assertFalse(self.reader.alive(s))
        self.assertFalse(self.J.rnd.has('attempt_tail'))
        self.J.teardown()

    def test_the_launch_is_in_the_round_journal(self):
        """Patch 8: launch() journals the read in the round journal: 'launch' before the box is asked (entry, the
        argument shape, python, working folder, bundles, the environment's keys) and 'launched' with the pid; neither
        names the run ID or an image."""
        s = self.spec()
        pid = self.reader.launch(s)
        ev = [e for e in self.J.rnd.events if e['ev'] in ('staged', 'launch', 'launched')]
        self.assertEqual([e['ev'] for e in ev][-3:], ['staged', 'launch', 'launched'])
        L, D = ev[-2], ev[-1]
        self.assertEqual((L['job'], L['read_id'], L['attempt'], L['data_bundle'], L['code_bundle'], L['images']),
                         ('keep-k0000-a1', 'k0000', 1, 'keep-k0000-a1', 'judge_code', 3))
        self.assertEqual(L['env_set'], [k for k, _ in BR.JUDGE_SET])
        self.assertEqual(L['env_unset'], ['HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN'])
        self.assertEqual((L['cwd'], L['python']), (f'{self.J.B.w}/b/judge_code/code/mh_trial/judge', sys.executable))
        self.assertEqual(L['argv'][:3], ['<python>', '-I', FAKE_LJ])
        self.assertEqual(L['entry'], FAKE_LJ)
        self.assertEqual(L['argv'][3:7], ['--images', '<images>', '--out', '<att>/k0000.json'])
        self.assertEqual((D['job'], D['read_id'], D['attempt'], D['pid']), ('keep-k0000-a1', 'k0000', 1, pid))
        self.assert_no_ids(L, s)
        self.assert_no_ids(D, s)
        self.wait(s)
        self.J.teardown()

    def test_a_launch_the_box_refuses_is_in_the_round_journal(self):
        """Patch 8: a launch whose ssh fails is journalled ('launch_failed', redacted) before ReaderError."""
        s = self.spec()
        self.J.B.faults({'ssh_rc': 255, 'ssh_rc_match': 'LAUNCHED'})
        try:
            with self.assertRaises(KR.ReaderError):
                self.reader.launch(s)
        finally:
            self.J.B.faults({})
        ev = [e for e in self.J.rnd.events if e['ev'] in ('launch', 'launched', 'launch_failed')]
        self.assertEqual([e['ev'] for e in ev], ['launch', 'launch_failed'])
        self.assertEqual(ev[-1]['ssh_rc'], 255)
        self.assert_no_ids(ev[-1], s)
        self.J.teardown()

    def test_the_real_judge_command_on_the_fake_box(self):
        """Patch 8: lj_adult.py itself, launched by the real JUDGE_CMD line (judge env, cd to the judge code, -I) on
        the fake box, whose model folders hold no weights: it starts, reads the images and fails to load the model;
        the attempt is lost and its traceback is in the round journal; the launch names lj_adult's entry and
        argument shape."""
        s = self.spec(real_png=True)
        self.reader.judge_cmd = KR.JUDGE_CMD
        self.reader.launch(s)
        self.assertEqual(self.wait(s, limit=180), ('lost', None))
        L = [e for e in self.J.rnd.events if e['ev'] == 'launch'][-1]
        m = self.J.models
        self.assertEqual(L['entry'], 'code/mh_trial/judge/lj_adult.py')
        self.assertEqual(L['argv'], ['<python>', '-I', '<code>/lj_adult.py', '--model', f'{m}/qwen38', '--name',
                                     'qwen38', '--images', '<images>', '--out', '<att>/k0000.json', '--siglip',
                                     f'{m}/siglip2', '--batch', '8'])
        t = [e for e in self.J.rnd.events if e['ev'] == 'attempt_tail'][-1]
        self.assertEqual((t['ok'], t['rc']), (True, 1))
        self.assertIn('Traceback (most recent call last)', t['log_tail'])
        self.assert_no_ids(t, s)
        self.J.teardown()

    def test_a_box_gone_before_the_output_is_lost(self):
        s = self.spec()
        self.reader.judge_cmd = self.J.cmd.replace('--seconds 1.2', '--seconds 20')
        self.reader.launch(s)
        pid = [e for e in self.reader._events(self.RUN) if e['ev'] == 'launched'][0]['pid']
        self.J.teardown()
        os.kill(pid, signal.SIGKILL)                     # the fake box's job (our own process, by pid)
        self.assertEqual(self.reader.poll(s), ('lost', None))
        self.assertFalse(self.reader.alive(s))

    def test_a_read_that_ends_between_the_two_box_checks_is_done(self):
        """A read whose process writes OUT and ends between poll's two box checks is collected, never taken for lost
        (the process is probed first, then OUT; v1's order lost it, seen on 5bc72a6 in the keep_time tests)."""
        self.assertIn('--seconds 1.2', self.J.cmd)
        self.reader.judge_cmd = self.J.cmd.replace('--seconds 1.2', '--seconds 60')
        s = self.spec()
        pid = self.reader.launch(s)
        out = [e for e in self.reader._events(self.RUN) if e['ev'] == 'launch_begin'][-1]['out']
        real = self.J.rnd.probe

        def probe(mode, *a, **kw):
            if mode == 'pid':                                    # the read ends here: its OUT first, then its process
                BRT.write(out, json.dumps({'images': s['images']}))
                os.killpg(pid, signal.SIGKILL)
                t0 = time.time()
                while os.path.exists(f'/proc/{pid}') and time.time() - t0 < 10:
                    time.sleep(0.05)
            return real(mode, *a, **kw)
        with mock.patch.object(self.J.rnd, 'probe', side_effect=probe):
            st, path = self.reader.poll(s)
        self.assertEqual(st, 'done', 'a finished read was taken for a lost one')
        with open(path) as f:
            self.assertEqual(json.load(f)['images'], s['images'])

    def test_an_unconfirmed_delete_may_still_run(self):
        s = self.spec()
        self.reader.launch(s)
        self.J.B.faults({'delete_rc': 3})
        with BRT.contextlib.redirect_stderr(BRT.io.StringIO()), self.assertRaises(BR.DeleteUnconfirmed):
            self.J.teardown()
        self.assertTrue(self.reader.alive(s))
        self.J.B.faults({})
        self.J.teardown()
        self.assertFalse(self.reader.alive(s))

    def test_an_ssh_failure_raises_in_poll_and_counts_alive(self):
        """Patch 4 (the v2 review SHOULD): an output check with no answer is tried again; the UNKNOWN_LIMIT-th in a
        row raises BoxFault, never ReaderError (test_five_view_blips_in_a_row_end_the_judge_session: the session's
        teardown)."""
        s = self.spec()
        self.reader.launch(s)
        self.J.B.faults({'ssh_rc': 255, 'ssh_rc_match': 'OUT_YES'})
        with self.assertRaises((BR.BoxError, KR.ReaderError)) as cm:     # patch 6 (NIT 2): a ReaderError fails here
            self.reader.poll(s)
        self.assertIsInstance(cm.exception, BR.BoxFault)                    # K8: BoxError + isInstance
        self.assertIn(f'{BR.UNKNOWN_LIMIT} polls in a row had no answer', str(cm.exception))
        self.assertTrue(self.reader.alive(s))
        self.J.B.faults({})
        self.wait(s)
        self.J.teardown()

    def test_clock_offset(self):
        off = self.reader.clock_offset()
        self.assertLess(abs(off), 0.25)
        ev = [e for e in self.J.rnd.events if e['ev'] == 'clock'][-1]
        self.assertEqual(ev['pings'], KR.PINGS)
        slow = lambda st, cmd: ['bash', '-c', 'while IFS= read -r l; do sleep 0.6; echo "$l"; done | ' + cmd]
        self.J.cfg.ssh_argv = slow
        with self.assertRaises(KR.ReaderError) as cm:
            self.reader.clock_offset()
        self.assertIn('round trip', str(cm.exception))
        self.J.teardown()

    def test_the_reader_needs_a_prepared_judge_round(self):
        r = BR.BoxRound.open(self.J.cfg, 'r3a-l1a-other', 'train', RULING)
        with self.assertRaises(KR.ReaderError):
            KR.JudgeReader(r, RULING)
        with self.assertRaises(KR.ReaderError):
            self.reader.rebind(r)
        j = BR.BoxRound.open(self.J.cfg, 'r3a-l1a-other', 'judge', RULING)
        with self.assertRaises(KR.ReaderError):                              # one run per reader
            self.reader.rebind(j)
        with self.assertRaises(BR.BoxError):
            KR.JudgeReader(self.J.rnd, 'short')
        fresh = KR.JudgeReader(j, RULING)
        with self.assertRaises(KR.ReaderError):                              # not rented, checked or set up
            fresh.launch(self.spec())
        self.J.teardown()

    def test_box_steps_only_inside_a_session(self):
        """Ruling 1 (MUST 2): prepare_judge, launch, clock_offset and poll's box contact refuse outside the round's
        session; alive() never contacts a box outside one."""
        s = self.spec()
        self.reader.launch(s)
        r = BR.BoxRound.open(self.J.cfg, self.RUN, 'judge', RULING)
        n = len(self.J.B.calls())
        with self.assertRaises(Exception) as cm:
            KR.prepare_judge(r, RULING, install=False, models=self.J.models, poll_s=0)
        self.assertIsInstance(cm.exception, KR.ReaderError)
        self.assertIn('session', str(cm.exception))
        with mock.patch.object(self.J.rnd, 'in_session', return_value=False):
            for what, call in (('launch', lambda: self.reader.launch(self.spec('k0001'))),
                               ('clock_offset', self.reader.clock_offset), ('poll', lambda: self.reader.poll(s))):
                with self.subTest(what), self.assertRaises(KR.ReaderError) as cm:
                    call()
                self.assertIn('session', str(cm.exception))
            self.assertTrue(self.reader.alive(s))
        self.assertEqual(len(self.J.B.calls()), n)                           # nothing reached the box
        with self.assertRaises(KR.ReaderError):
            with KR.judge_session(BR.BoxRound.open(self.J.cfg, 'r3a-l1a-t', 'train', RULING), RULING):
                pass
        self.wait(s)
        self.J.teardown()

    def test_judge_session_tears_down_at_any_step(self):
        """Ruling 1 (MUST 2): an exception at rent, check, prepare_judge or in the body leaves no box; the host is
        excluded only when the box was at fault."""
        self.J.close()                                                       # the fixture's box is gone first
        excl = os.path.join(self.J.cfg.home, 'host_exclude_r3a.json')
        rev = os.path.join(self.J.models, 'qwen38', 'chargen_revision.json')
        with open(rev) as f:
            good = f.read()
        cases = [('rent: no watchdog', {'no_watchdog': True}, None, BR.WatchdogDead, False),
                 ('check: ssh exit 255', {'ssh_rc': 255, 'ssh_rc_match': "' gemm"}, None, BR.HostRefused, True),
                 ('prepare_judge: another revision', {}, 'rev', KR.ReaderError, False),
                 ('prepare_judge: a licence refusal of the judge code', {}, 'lic', BR.LicenceStop, False),
                 ('the body', {}, 'body', ValueError, False),
                 ('an interrupt in the body', {}, 'interrupt', KeyboardInterrupt, False)]
        for i, (what, F, how, exc, host) in enumerate(cases):
            with self.subTest(what):
                if os.path.isdir(self.J.B.w):
                    shutil.rmtree(self.J.B.w)
                if os.path.exists(excl):
                    os.remove(excl)
                if how == 'rev':
                    BRT.write(rev, json.dumps({'revision': 'x'}))
                r = BR.BoxRound.open(self.J.cfg, f'r3a-l1a-js-{i}', 'judge', RULING)
                self.J.B.faults(F)
                lic = mock.patch.object(BR, 'build_bundle',
                                        side_effect=BR.LicenceStop('licence guard: a licensed root'))
                with contextlib.ExitStack() as es, contextlib.redirect_stdout(io.StringIO()), \
                        contextlib.redirect_stderr(io.StringIO()), self.assertRaises(BaseException) as cm:
                    if how == 'lic':
                        es.enter_context(lic)
                    with self.J.session(r) as rd:
                        self.assertTrue(r.in_session())
                        if how == 'body':
                            raise ValueError('keep time failed')
                        if how == 'interrupt':
                            raise KeyboardInterrupt('the operator')
                        self.fail(f'{what}: the session body ran')
                self.J.B.faults({})
                BRT.write(rev, good)
                self.assertIsInstance(cm.exception, exc, what)
                if how == 'lic':                                             # must 4: the run's stop record
                    rec = self.J.store.read(f'r3a-l1a-js-{i}')
                    self.assertEqual((rec or {}).get('kind'), 'licence', f'{what}: no licence stop record')
                    self.assertIn('no retry', str(cm.exception))
                self.assertFalse(r.in_session())
                self.assertTrue(r.state()['deleted'], f'{what}: the box was left')
                self.assertTrue(BR.BoxRound.load(self.J.cfg, r.round_id).has('closed'))
                machines = (BRT.read(excl) or {}).get('machines') or {} if os.path.exists(excl) else {}
                self.assertEqual('9001' in machines, host, what)
        r = BR.BoxRound.open(self.J.cfg, 'r3a-l1a-js-ok', 'judge', RULING)    # a normal end tears down too
        shutil.rmtree(self.J.B.w)
        with contextlib.redirect_stdout(io.StringIO()):
            with self.J.session(r) as rd:
                self.assertTrue(rd.rnd is r and r.in_session())
        self.assertTrue(r.state()['deleted'])
        self.assertEqual([e['ev'] for e in r.events][-2:], ['deleted', 'closed'])

    def test_a_licence_refusal_at_launch_stops_the_run(self):
        """Review SHOULD 8 (must 4): a LicenceStop of the read's bundle on the laptop tears down and writes the run's
        stop record; nothing is retried."""
        s = self.spec()
        with mock.patch.object(BR, 'build_bundle', side_effect=BR.LicenceStop('licence guard: a licensed root')), \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaises(BR.LicenceStop) as cm:
            self.reader.launch(s)
        self.assertIn('no retry', str(cm.exception))
        self.assertTrue(self.J.rnd.state()['deleted'])
        self.assertEqual(self.J.store.read(self.RUN)['kind'], 'licence')
        self.assertFalse([c for c in self.J.B.calls() if c[0] == 'put' and 'keep-' in c[1]])
        with self.assertRaises(ST.StopRecorded):
            self.reader.launch(self.spec('k0001'))

    def test_a_torn_last_line_of_the_reader_journal(self):
        """NIT: a torn last line is dropped and reported (once), and the journal goes on."""
        s = self.spec()
        self.reader.launch(s)
        st, path = self.wait(s)
        jp = self.reader._jpath(self.RUN)
        with open(jp, 'ab') as f:
            f.write(b'{"ev": "launch_begin", "read_id": "k00')
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(self.reader.poll(s), ('done', path))
            self.assertEqual(self.reader.poll(s), ('done', path))
        self.assertEqual(err.getvalue().count('torn last line'), 1)
        s2 = self.spec('k0001')
        with contextlib.redirect_stderr(io.StringIO()):
            self.reader.launch(s2)
            self.wait(s2)
            ev = [e['ev'] for e in self.reader._events(self.RUN)]
        self.assertEqual(ev, ['launch_begin', 'launched', 'fetched', BR.TORN, 'launch_begin', 'launched', 'fetched'])
        self.J.teardown()

    def test_judge_setup_verify_refuses_another_revision(self):
        BRT.write(os.path.join(self.J.models, 'qwen38', 'chargen_revision.json'), json.dumps({'revision': 'x'}))
        with self.assertRaises(RuntimeError):
            JS.verify([self.J.models])
        self.J.teardown()


# huggingface_hub stand-in: its constants read HF_HUB_OFFLINE at import (as the real one's do), and its
# snapshot_download fails as the real one does offline; each call is logged with what it saw.
FAKE_HUB_CONSTANTS = """import os
HF_HUB_OFFLINE = (os.environ.get('HF_HUB_OFFLINE') or os.environ.get('TRANSFORMERS_OFFLINE') or '').upper() in (
    '1', 'ON', 'YES', 'TRUE')
"""
FAKE_HUB_INIT = """import json, os
from . import constants


def snapshot_download(repo, revision=None, local_dir=None, **kw):
    with open(os.environ['FAKE_HF_LOG'], 'a') as f:
        f.write(json.dumps({'repo': repo, 'revision': revision, 'offline': constants.HF_HUB_OFFLINE,
                            'env': os.environ.get('HF_HUB_OFFLINE')}) + '\\n')
    if constants.HF_HUB_OFFLINE:
        raise RuntimeError('LocalEntryNotFoundError: Cannot find an appropriate cached snapshot folder for the '
                           'specified revision on the local disk and outgoing traffic has been disabled')
    os.makedirs(local_dir, exist_ok=True)
    with open(os.path.join(local_dir, 'weights.bin'), 'w') as f:
        f.write('w')
    return local_dir
"""
SETUP_DRIVER = """import importlib.util, json, os, sys, types
sys.path.insert(0, sys.argv[1])
spec = importlib.util.spec_from_file_location('js', os.path.join(sys.argv[2], 'runner', 'judge_setup.py'))
JS = importlib.util.module_from_spec(spec)
spec.loader.exec_module(JS)
pip = []
JS.subprocess = types.SimpleNamespace(DEVNULL=None, run=lambda argv, **kw: pip.append(argv) or types.SimpleNamespace(
    returncode=0, stdout='', stderr=''))
if sys.argv[4:] == ['pre']:                     # the hub imported (offline) before setup ran
    import huggingface_hub
try:
    out, err = JS.setup([sys.argv[3]]), None
except Exception as e:
    out, err = None, f'{type(e).__name__}: {e}'
print(json.dumps({'out': out, 'err': err, 'after': os.environ.get('HF_HUB_OFFLINE'), 'pip': len(pip)}))
"""
READ_DRIVER = """import json, os, sys
sys.path.insert(0, sys.argv[1])
from huggingface_hub import constants
print(json.dumps({'offline': constants.HF_HUB_OFFLINE, 'env': os.environ.get('HF_HUB_OFFLINE')}))
"""


class TestJudgeSetupOnline(unittest.TestCase):
    """L1a patch 7: the G14 judge round's setup crashed with LocalEntryNotFoundError, since every judge job
    runs under JUDGE_SET (HF_HUB_OFFLINE=1). judge_setup.setup, launched with that declared environment, downloads
    with the hub online (HF_HUB_OFFLINE=0 in its own process, before the hub's import) and restores the variable; a
    later read job, launched with the same declared environment, still sees the hub offline."""

    def test_setup_downloads_online_and_a_later_read_job_stays_offline(self):
        tmp = tempfile.mkdtemp(prefix='hub_', dir=BASE)
        fake = os.path.join(tmp, 'fake')
        BRT.write(os.path.join(fake, 'huggingface_hub', 'constants.py'), FAKE_HUB_CONSTANTS)
        BRT.write(os.path.join(fake, 'huggingface_hub', '__init__.py'), FAKE_HUB_INIT)
        setup_py = BRT.write(os.path.join(tmp, 'setup_driver.py'), SETUP_DRIVER)
        read_py = BRT.write(os.path.join(tmp, 'read_driver.py'), READ_DRIVER)
        log, models = os.path.join(tmp, 'hf.jsonl'), os.path.join(tmp, 'models')
        declared = dict(BR.declared_env('judge')[1])
        self.assertEqual(declared['HF_HUB_OFFLINE'], '1')                       # JUDGE_SET is unchanged
        env = dict(declared, PATH=os.environ.get('PATH', '/usr/bin:/bin'), HOME=tmp, FAKE_HF_LOG=log)

        def run(script, *args):
            p = subprocess.run([sys.executable, '-I', '-B', script, fake, *args], capture_output=True, text=True,
                               env=env, timeout=120, stdin=subprocess.DEVNULL)
            self.assertEqual(p.returncode, 0, p.stderr[-800:])
            return json.loads(p.stdout.strip().splitlines()[-1])

        got = run(setup_py, ROOT, models)
        self.assertIsNone(got['err'])
        self.assertEqual(got['out'], {name: rev for name, _, rev in JS.MODELS})
        self.assertEqual(got['pip'], 1)
        with open(log) as f:
            calls = [json.loads(x) for x in f]
        self.assertEqual([(c['repo'], c['revision']) for c in calls], [(repo, rev) for _, repo, rev in JS.MODELS])
        self.assertEqual({(c['offline'], c['env']) for c in calls}, {(False, '0')})       # online for the download
        self.assertEqual(got['after'], '1')                                     # restored in the setup's process
        self.assertEqual(run(read_py), {'offline': True, 'env': '1'})           # a later read job: offline
        self.assertEqual(JS.verify([models]), got['out'])                       # verify needs no hub at all
        os.remove(log)
        got = run(setup_py, ROOT, os.path.join(tmp, 'models_pre'), 'pre')      # a hub imported offline before setup
        self.assertIn('RuntimeError: huggingface_hub reads as offline after HF_HUB_OFFLINE=0', str(got['err']))
        self.assertFalse(os.path.exists(log))                                   # refused before any download
        self.assertEqual(got['after'], '1')

# ===================================================================================================== with keep time
if __name__ == '__main__':
    unittest.main()
