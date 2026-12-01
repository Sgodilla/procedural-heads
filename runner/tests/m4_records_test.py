"""P24b's acceptance tests: R3a records (runner/records.py) and the R-2 quarantine pins (runner/r3a_pins.py), 16 Nov 2026.

Plain Python on the laptop (no Blender). Four real episodes run once through the fake episode process (Sim2: a small
task, an instructed undo_replace task, a full episode with images, and a full episode with an uninstructed undo) in
mode 'dev'; the r3a cases relabel copies of their results (world 'real', the r3a run, a verified h3 log), because only
the real backend reports world 'real' (P24a's world rule). The r3a pins are patched per test; the module's own pins stay
None (PREREG_R3a pins them).

    cd procedural-heads && RUNNER_TEST_TMP=/var/tmp/... nice -n 19 ~/venvs/chargen-model/bin/python -I -B \
        runner/tests/m4_records_test.py [-k NAME]

Acceptance sheet (BUILD_PLAN M4 exits 3, 8, 9, 10 and 12's policy; R3a R-1, R-2, R-5; P24b design note Q1-Q8 ruled
16 Nov 17:4x):
  B1 exit 8: allowlists, the exporter's own checks pass on a written record (positive case), planted fields refused
  B2 exit 9: the licence tag from the run config; 'test' and unpinned tags refused; the writer refuses to start unpinned
  B3 exit 10: world 'real' from the episode process     B4 drive.record's r2 provenance never reaches a record
  B5 exit 3 (r3a): instructed only; measured/state/rule refused; uninstructed undo or restore refused
  B6 margin demos excluded and counted; an unverified h3 log refused in r3a
  B7 images: sidecar by sha, checked at write and read      B8 privacy: canaries never reach any written file
  B9 R-2 quarantine markers and pins                         B10 the report (R4 audit counts)
Fix round (review FIX): S2 the identity_v21 prefix in r3a; S3 the four review mutants' tests (verify_images'
symlink refusal, the JPEG checks, r3a_pins._has's depth rule, margin_render in dev); S5 the spec meta allowlist, with a
canary in spec meta; N3 the image store's symlink and O_EXCL | O_NOFOLLOW rules. An r3a RunConfig needs the pins (N2):
r3a_cfg builds it under them.
P24c: the licence pin is r3a_markers.LICENCE_TAG; r3a meta carries the three R-2 markers exactly (an r3a
result here names library(), RUN and SAMPLER); every r3a add passes P25's final front render (FrontWriter, as the run's
driver will); TestP24c: final_front present / missing in r3a / sha mismatch, the exact markers, the shot canary, the
refused-call counts and SPEC_META's block and adult-table keys.
"""
import copy
import hashlib
import io
import json
import os
import sys
import types
import unittest
from unittest import mock

from PIL import Image

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as T  # noqa: E402
import runner.records as RR  # noqa: E402
import runner.r3a_markers as M  # noqa: E402
import runner.r3a_pins as PINS  # noqa: E402

RE, RL, D, P = T.RE, T.RL, T.D, T.P
TAG = M.LICENCE_TAG                           # P24c: PREREG_R3a's tag pin equals r3a_markers' ruled tag
SYS_TEXT = P.SYSTEM['code']
SYS_SHA = hashlib.sha256(SYS_TEXT.encode('utf-8')).hexdigest()
SYS_PINS = {'system_code.txt': SYS_SHA}
R3A = dict(PREREG_R3A_SHA256='1' * 64, LICENCE_TAG_R3A=TAG, SYSTEM_PINS_R3A=dict(SYS_PINS), K_TABLE_R3A_SHA256=None)
CANARY = 'cnry7731q'
CANARY_NUM = 77310.731
ENV = {'class': 'studio'}
TASKS = D.dry_tasks(T.TEST_SEED)
BY_KIND = {(t.get('family'), t.get('kind')): t for t in TASKS}


def script_of(t):
    return P.Script.from_plan('code', P.small_plan(t))


class _Holder(T.TmpCase):
    def runTest(self):
        pass


_EPS = {}


def episodes():
    """The four dev episodes, run once: {name: (result, spec, task)}."""
    if _EPS:
        return _EPS
    h = _Holder()
    h.setUp()
    cfg = h.cfg()
    for name, fam, kind in (('small', 'face_delta', None), ('instructed', 'recovery', 'undo_replace')):
        t = BY_KIND[(fam, kind)]
        spec = T.small_spec(t, h.task_file('small', t), meta={'person_id': 'p-test-1'}, **T.r3a_extra())
        res = RE.run_episode(spec, cfg, T.ScriptPolicy(script_of(t)), T.tok())
        assert res['error'] is None and not res['invalid'], res['error']
        _EPS[name] = (res, spec, {'family': fam, 'recovery': kind, 'env': dict(ENV)})
    specs = D.dry_specs(T.TEST_SEED)[0]
    for i, name in ((0, 'full'), (1, 'full_undo')):
        s, fault = specs[i]
        raw = {'id': f'p24bfull_{i}', 'dry': s}
        w = D.dry_world(raw['dry'])
        content = D.full_task_content({'budget': D.BUDGET}, w)
        k = iter([r['image_id'] for r in w.refs()])
        content = [x if x.get('type') != 'image' else {'type': 'image', 'ref': next(k)} for x in content]
        spec = {'task_id': raw['id'], 'kind': 'full', 'family': 'full_episode',
                'template': 'sim:' + h.task_file('full', raw), 'opening': [{'user': content}],
                'max_turns': D.TURN_CAP_FULL, 'meta': {'person_id': 'p-test-2'}, **T.r3a_extra()}
        script = P.full_script('code', {'budget': D.BUDGET}, w, fault, seed=D.seed_of('r2-fault', i))[0]
        res = RE.run_episode(spec, cfg, T.ScriptPolicy(script), T.tok())
        assert res['error'] is None and not res['invalid'], res['error']
        _EPS[name] = (res, spec, {'family': 'full_episode', 'recovery': None, 'env': dict(ENV)})
    return _EPS


def ep(name):
    res, spec, task = episodes()[name]
    return copy.deepcopy(res), copy.deepcopy(spec), copy.deepcopy(task)


def jpeg(im):
    buf = io.BytesIO()
    im.save(buf, 'JPEG', quality=90)
    return buf.getvalue()


def fit_images(res):
    """Sim2's published files are small stand-ins that do not decode to the size their turn states (P24a: image sizes
    are strict on the real world only); a real result's do. Each referenced image re-encoded at its stated size (JPEG
    q90) and renamed by its new sha256 everywhere in the result."""
    stated = dict(RR.image_items({'turns': RR.turns_of(res)[0]}))
    imgs = res['images']
    rest = {k: v for k, v in res.items() if k != 'images'}
    ren, new = {}, {}
    for h, size in stated.items():
        with Image.open(io.BytesIO(imgs[h]['bytes'])) as im:
            b = jpeg(im.convert('RGB').resize(tuple(size)))
        ren[h] = hashlib.sha256(b).hexdigest()
        new[ren[h]] = {'bytes': b, 'size': list(size), 'ext': 'jpg'}
    txt = json.dumps(rest)
    for h, nh in ren.items():
        txt = txt.replace(h, nh)
    out = json.loads(txt)
    out['images'] = dict({h: copy.deepcopy(e) for h, e in imgs.items() if h not in ren}, **new)
    return out


def as_r3a(res, tag=TAG):
    """A dev result relabelled as an r3a one: what the real server's episode would report (world 'real', the r3a run,
    a verified empty h3 log, P26's meta.library and meta.run, images of their stated size)."""
    r = fit_images(res)
    r['run'] = dict(r['run'], mode='r3a', licence_tag=tag)
    r['world'] = 'real'
    r['privileged'] = dict(r['privileged'], h3_log_standin=None)
    r['h3_log'] = []
    r['meta'] = dict(r['meta'] or {}, library=M.library(), run=M.RUN, sampler=M.SAMPLER)    # P24c: exact markers
    r['start_face'] = dict(START_REF, kind='pool_mean', source='start_calls', rows_sha256='d' * 64)   # P24c: the start
    r['built'] = ['env', 'eyes', 'face', 'skin']                             # P24c: backend.R3A_BUILT, sorted
    r['library_view'] = 'r3a'                                               # P24c: R2g-a's R3a help overlay
    r['final'] = dict(OK_FINAL)                     # P25 NIT 2: an r3a record's final step (a kept pair, status ok)
    r['final_front'] = dict(FF, size=[48, 64], shot='f' * 64)      # P25 S2: the result's own front (FrontWriter's)
    return r


OK_FINAL = {'status': 'ok', 'differs_in': None, 'guard': None, 'front_why': None, 'recovered_renders': 0}


START_REF = {'library': 'identity_v21', 'id': 'r3a_pool_mean', 'sha256': 'e' * 64}


def plant_result_image_key(r, key, value):
    """F4: one key outside S1's allowlist on the first call-result image of r's turn log (an object with image_id and
    tier, at any depth); True when one was planted."""
    stack = [r.get('turn_log')]
    while stack:
        x = stack.pop(0)
        if isinstance(x, dict):
            if 'image_id' in x and 'tier' in x:
                x[key] = value
                return True
            stack.extend(x.values())
        elif isinstance(x, list):
            stack.extend(x)
    return False


def front_jpeg(size=(48, 64), colour=(90, 60, 50)):
    return jpeg(Image.new('RGB', size, colour))


FRONT = front_jpeg()
FF = {'bytes': FRONT, 'sha256': hashlib.sha256(FRONT).hexdigest()}


class FrontWriter(RR.RecordWriter):
    """TEST ONLY: every r3a add passes P25's final front render (a stand-in JPEG), as the run's driver will; dev adds
    pass none unless the caller does."""

    def add(self, res, spec, task, final_front=...):
        if final_front is ...:
            final_front = dict(FF) if self.mode == 'r3a' else None
        return super().add(res, spec, task, final_front)


class Case(T.TmpCase):
    def run_log(self):
        return self.out('runlog.jsonl')

    def dev_writer(self, root='out', run_log=None, **kw):
        kw.setdefault('system_pins', dict(SYS_PINS))
        return FrontWriter(self.out(root), self.cfg(), mode='dev', run_log=run_log or self.run_log(), **kw)

    def r3a_cfg(self, tag=TAG):
        with self.pinned():                       # N2: an r3a run config needs the pins (the writer checks them again)
            return RE.RunConfig('p24-test', 'stub', 1, tag, mode='r3a', world_required='real', base_dir=self.tmp,
                                **T.R3A_CFG)          # P24c: the gates, start and groom builder (no session here)

    def r3a_writer(self, **kw):
        return FrontWriter(self.out('out'), self.r3a_cfg(), mode='r3a', run_log=self.run_log(), **kw)

    def raises(self, text, fn):
        """fn() raises RecordError naming text (any other outcome fails by assertion, not by error)."""
        try:
            fn()
        except Exception as e:                    # noqa: BLE001
            self.assertIsInstance(e, RR.RecordError)
            self.assertIn(text, str(e))
            return
        self.fail(f'no RecordError ({text})')

    def pinned(self, **over):
        return mock.patch.multiple(PINS, **dict(R3A, **over))

    def lines(self, w):
        return RR.load_records(w.records_path) if os.path.exists(w.records_path) else []

    def files_text(self, w):
        """Every file the writer wrote (records, report, run log, image names), as one text."""
        out = []
        for dp, _, fns in os.walk(w.run_dir):
            for fn in fns:
                p = os.path.join(dp, fn)
                out.append(fn)
                if not fn.endswith('.' + RR.IMAGE_EXT):
                    with open(p, encoding='utf-8') as f:
                        out.append(f.read())
        with open(self.run_log(), encoding='utf-8') as f:
            out.append(f.read())
        return '\n'.join(out)


# ------------------------------------------------------------------------------------------------ B1 exit 8
class TestExit8Fields(Case):
    def test_a_written_record_holds_the_allowlisted_fields(self):
        with self.pinned():
            w = self.r3a_writer()
            res, spec, task = ep('full')
            rec, why = w.add(as_r3a(res), spec, task)
        self.assertIsNone(why)
        self.assertEqual(tuple(rec), ('provenance', 'task', 'turns', 'server_calls', 'undo_evidence', 'meta'))
        self.assertEqual(tuple(rec['provenance']), ('model', 'run_id', 'seed', 'world', 'licence_tag'))
        self.assertEqual(set(rec['task']), {'form', 'kind', 'family', 'recovery', 'system', 'env'})
        self.assertEqual(rec['task']['system'], {'file': 'system_code.txt', 'sha256': SYS_SHA})
        self.assertEqual(self.lines(w), [rec])

    def test_the_exporter_accepts_a_written_r3a_record(self):
        """Exit 8's positive case: the written file passes the exporter's file allowlist (with R3a's tag in place of
        R2's), check_fields, check_undos, check_hdris, check_adults and the deny-scan, and the r3a export's
        deny_scan_r3a, r3a_item_problem and check_hdris_r3a (F4); its training view keeps the turns. (export_file
        in R2 mode refuses r3a records by its R-2 hunk; R2b-2a's mode 'r3a' exports them.)"""
        EX = RR.exporter()
        with self.pinned():
            w = self.r3a_writer()
            for name in ('small', 'instructed', 'full'):
                res, spec, task = ep(name)
                self.assertIsNone(w.add(as_r3a(res), spec, task)[1], name)
        adults = self.out('adults.json')
        with open(adults, 'w') as f:
            json.dump([{'person_id': 'p-test-1', 'verdict': 'PASS'}, {'person_id': 'p-test-2', 'verdict': 'PASS'}], f)
        with open(adults, 'rb') as f:
            table = EX.AdultTable(adults, hashlib.sha256(f.read()).hexdigest())
        with mock.patch.object(EX, 'LICENCE_TAG', TAG):
            self.assertEqual(EX.exportable(w.records_path, EX.load_run_log(self.run_log())), (True, ''))
        recs = self.lines(w)
        self.assertEqual(len(recs), 3)
        for rec in recs:
            for check in (lambda r: EX.check_fields(r, SYS_PINS), EX.check_undos, EX.check_hdris,
                          lambda r: EX.check_adults(r, table)):
                self.assertEqual(check(rec), (True, ''))
            view, dropped = EX.training_view(rec)
            self.assertEqual(tuple(view), ('provenance', 'task', 'turns'))
            self.assertEqual(view['turns'], rec['turns'])
            self.assertEqual(set(dropped), {'server_calls', 'undo_evidence', 'meta'})
            self.assertEqual(EX.deny_scan(view), [])
            self.assertEqual(EX.deny_scan_r3a(view), [])                    # F4: and the r3a export's rules
            self.assertIsNone(EX.r3a_item_problem(view))
            self.assertEqual(EX.check_hdris_r3a(rec), (True, ''))

    def test_planted_fields_are_refused(self):
        with self.pinned():
            w = self.r3a_writer()
            res, spec, task = ep('small')
            for bad_task, reason in ((dict(task, fit_gain=0.3), 'task'), (dict(task, family='look_fix'), 'task'),
                                     (dict(task, env={'class': 'Studio Light'}), 'fields'),
                                     (dict(task, env={'class': 'studio', 'face_id': 'L2_0865'}), 'fields')):
                self.assertEqual(w.add(as_r3a(res), spec, bad_task), (None, reason), bad_task)
            r = as_r3a(res)
            r['meta'] = dict(r['meta'], runner={'forged': True})
            self.assertEqual(w.add(r, spec, task), (None, 'meta'))
            r = as_r3a(res)
            r['meta'] = dict(r['meta'], not_for_training='x')
            self.assertEqual(w.add(r, spec, task), (None, 'meta'))
            for planted in ('person dev123 is the target', 'the oracle says so'):
                r = as_r3a(res)
                r['messages'][1] = dict(r['messages'][1], content=r['messages'][1]['content'] + ' ' + planted)
                self.assertEqual(w.add(r, spec, task), (None, 'deny'), planted)
            for sysd in ({'text': SYS_TEXT + ' ', 'sha256': 'x'}, {'text': SYS_TEXT + ' ', 'sha256': SYS_SHA}):
                self.assertEqual(w.add(as_r3a(res), dict(spec, system=sysd), task), (None, 'task'))
            r = as_r3a(res)
            r['meta'] = dict(r['meta'], run='r2')
            self.assertEqual(w.add(r, spec, task), (None, 'meta'))
            r = as_r3a(res)
            r['meta'].pop('library')
            self.assertEqual(w.add(r, spec, task), (None, 'meta'))
            for lib in ('identity_v22', 'v21', '', 'Identity_v21'):           # S2: R-1's library, by its prefix
                r = as_r3a(res)
                r['meta']['library'] = lib
                self.assertEqual(w.add(r, spec, task), (None, 'meta'), lib)
                if lib:                                   # S2's own rule refuses it, before P24c's exact marker
                    with self.assertRaisesRegex(RR.Refused, 'meta.library starts with identity_v21', msg=lib):
                        w.meta_of(r)
            r = as_r3a(res)                                   # P24c: the markers are r3a_markers' exactly
            r['meta']['library'] = M.library() + '_s075'
            self.assertEqual(w.add(r, spec, task), (None, 'meta'))
            # the pin patch: the marker is r3a_pool_v2, so v1's and any other sampler are refused
            for bad in ({'sampler': 'r3a_pool_v1'}, {'sampler': 'r3a_pool_v3'}, {'sampler': None}):
                r = as_r3a(res)
                r['meta'].update(bad)
                if bad['sampler'] is None:
                    r['meta'].pop('sampler')
                self.assertEqual(w.add(r, spec, task), (None, 'meta'), bad)
            self.assertIsNone(w.add(as_r3a(res), spec, task)[1])
        self.assertEqual(len(self.lines(w)), 1)

    def test_an_unoffered_hdri_is_refused(self):
        with self.pinned():
            w = self.r3a_writer(hdri_entries={})
            res, spec, task = ep('small')
            self.assertEqual(w.add(as_r3a(res), spec, dict(task, env={'class': 'studio', 'hdri_id': 'h_test_1'})),
                             (None, 'hdris'))
            self.assertIsNone(w.add(as_r3a(res), spec, task)[1])

    def test_a_box_checks_hdris_against_the_staged_manifest(self):       # 21 Nov: drawable() cannot run on a box
        EX = RR.exporter()

        class Rule:                                     # a box: the rule's inputs are absent, drawable() refuses all
            @staticmethod
            def offered(h, entries=None):
                return False, 'no catalogue'

            @staticmethod
            def drawable(h, entries=None):
                return False, 'the reserve cannot be checked'

        env = {'class': 'studio', 'hdri_id': 'h_test_1'}
        res, spec, task = ep('small')
        with self.pinned(), mock.patch.object(EX, '_RULE', [Rule]):
            self.assertEqual(self.r3a_writer().add(as_r3a(res), spec, dict(task, env=env)), (None, 'hdris'))
            w = self.r3a_writer(hdri_allowed=frozenset({'h_test_1'}))
            self.assertIsNone(w.add(as_r3a(res), spec, dict(task, env=env))[1])       # in the staged manifest
            w = self.r3a_writer(hdri_allowed=frozenset({'h_other'}))
            self.assertEqual(w.add(as_r3a(res), spec, dict(task, env=env)), (None, 'hdris'))
            for bad in (frozenset(), {'h_test_1'}, ['h_test_1'], frozenset({''}), frozenset({1})):
                with self.assertRaises(RR.RecordError):
                    self.r3a_writer(hdri_allowed=bad)
        rec = {'server_calls': None}
        self.assertFalse(RR.hdris_in_manifest(rec, frozenset({'h_test_1'}))[0])       # no call log: fail closed
        ok, why = RR.hdris_in_manifest(dict(as_r3a(res)), frozenset({'h_other'}))
        self.assertNotIn('h_test_1', why)

    def test_r3a_writes_by_the_r3a_export_rules(self):
        """F4 (R2b-2a review): an r3a record the r3a export would drop is never written. An HDRI id offered() accepts
        but drawable() refuses ('hdris'; a stub rule, made-up id), an R3A_DENY token DENY lets through ('deny'), and a
        content item or call-result image with a key outside S1's allowlist ('fields') are refused; each control
        (drawable() accepting the id, the record without the token or the key) is written."""
        EX = RR.exporter()

        class Rule:
            draw = False

            @staticmethod
            def offered(h, entries=None):
                return True, ''

            @classmethod
            def drawable(cls, h, entries=None):
                return cls.draw, '' if cls.draw else 'held'

        env = {'class': 'studio', 'hdri_id': 'h_test_1'}
        with self.pinned(), mock.patch.object(EX, '_RULE', [Rule]):
            w = self.r3a_writer(hdri_entries={})
            res, spec, task = ep('small')
            self.assertEqual(w.add(as_r3a(res), spec, dict(task, env=env)), (None, 'hdris'))
            Rule.draw = True
            self.assertIsNone(w.add(as_r3a(res), spec, dict(task, env=env))[1])
            for token in ('start_seed', 'refs_sha256', 'rowsSha256'):
                self.assertEqual(EX.deny_tokens(token), [], token)        # DENY lets it through; R3A_DENY does not
                r = as_r3a(res)
                r['messages'][1] = dict(r['messages'][1], content=r['messages'][1]['content'] + ' ' + token)
                self.assertEqual(w.add(r, spec, task), (None, 'deny'), token)
            self.assertIsNone(w.add(as_r3a(res), spec, task)[1])
            res, spec, task = ep('full')
            r = as_r3a(res)
            r['messages'][1]['content'][1]['file'] = 'ref.jpg'          # a user content item's key outside S1's
            self.assertIn('file', RR.turns_of(r)[0][0]['content'][1])
            self.assertEqual(w.add(r, spec, task), (None, 'fields'))
            r = as_r3a(res)
            self.assertTrue(plant_result_image_key(r, 'file', 'view.jpg'))   # a call result image's key outside S1's
            self.assertTrue(any('file' in im for t in RR.turns_of(r)[0] for c in t.get('calls') or []
                                for im in (c.get('result') or {}).get('images') or []))
            self.assertEqual(w.add(r, spec, task), (None, 'fields'))
            self.assertIsNone(w.add(as_r3a(res), spec, task)[1])

    def test_the_spec_and_run_must_be_the_writers(self):
        with self.pinned():
            w = self.r3a_writer()
            res, spec, task = ep('small')
            self.assertEqual(w.add(as_r3a(res), dict(spec, task_id='another'), task), (None, 'spec'))
            r = as_r3a(res)
            r['run'] = dict(r['run'], seed=2)
            self.assertEqual(w.add(r, spec, task), (None, 'mode'))
            self.assertEqual(w.add(res, spec, task)[1], 'mode')                 # a dev run's result
            for err, reason in (('infra: the scene worker is down after cell 1', 'infra'), ('ValueError: x', 'error')):
                self.assertEqual(w.add(dict(as_r3a(res), error=err), spec, task), (None, reason))
            self.assertEqual(w.add(dict(as_r3a(res), invalid=True), spec, task), (None, 'invalid'))
            self.assertEqual(w.add(dict(as_r3a(res), invalid=None), spec, task), (None, 'invalid'))

    def test_dev_records_carry_the_stamp_and_test_tag(self):
        w = self.dev_writer()
        res, spec, task = ep('small')
        rec, why = w.add(res, spec, task)
        self.assertIsNone(why)
        EX = RR.exporter()
        self.assertEqual(rec['meta'].get(EX.STAMP_KEY), EX.STAMP_TEXT)
        self.assertEqual(rec['provenance']['licence_tag'], 'test')
        self.assertFalse(EX.exportable(w.records_path, EX.load_run_log(self.run_log()))[0])
        self.assertIsNone(RR.check_record(rec, 'dev'))
        full, why = w.add(*ep('full'))                            # Sim2's stand-in files: sizes not strict in dev
        self.assertIsNone(why)
        self.assertEqual(RR.verify_images(full, w.run_dir, strict=False), (True, ''))
        self.assertFalse(RR.verify_images(full, w.run_dir)[0])


# ------------------------------------------------------------------------------------------------ B2 exit 9
class TestExit9Licence(Case):
    def test_r3a_refuses_to_start_unpinned(self):
        required = ('PREREG_R3A_SHA256', 'LICENCE_TAG_R3A', 'SYSTEM_PINS_R3A')     # the ruling's list, not the module's
        self.assertEqual(PINS.REQUIRED, required)
        for name in required:
            with self.pinned(**{name: None}), self.assertRaisesRegex(RR.RecordError, f'{name} is not pinned'):
                self.r3a_writer()
        self.assertEqual(PINS.pin_problems(), [])                  # registered PREREG_R3a pins
        with self.pinned(**{k: None for k in required}):
            self.assertEqual(sorted(PINS.pin_problems()), sorted(f'{k} is not pinned (PREREG_R3a)' for k in required))
            with self.assertRaisesRegex(RR.RecordError, 'not pinned'):
                self.r3a_writer()

    def test_an_unpinned_record_is_refused_after_start(self):
        with self.pinned():
            w = self.r3a_writer()
        res, spec, task = ep('small')
        with self.pinned(PREREG_R3A_SHA256=None):
            self.assertEqual(w.add(as_r3a(res), spec, task), (None, 'pin_missing'))
        self.assertEqual(w.report()['excluded'], {'pin_missing': 1})

    def test_the_tag_is_the_run_configs_and_the_pins(self):
        with self.pinned():
            with self.assertRaisesRegex(RR.RecordError, "licence tag is not PREREG_R3a's"):
                FrontWriter(self.out('o2'), self.r3a_cfg(tag='other'), mode='r3a', run_log=self.run_log())
            with self.assertRaisesRegex(RR.RecordError, "licence tag is not PREREG_R3a's"):
                FrontWriter(self.out('o3'), self.r3a_cfg(tag='test'), mode='r3a', run_log=self.run_log())
            w = self.r3a_writer()
            res, spec, task = ep('small')
            for tag in ('test', 'other', P.SYSTEM['code'][:5]):
                self.assertEqual(w.add(as_r3a(res, tag=tag), spec, task)[1], 'mode')   # not this run's
            with mock.patch.object(w.cfg, 'licence_tag', 'test'):  # the run's own tag drifts to 'test'
                self.assertEqual(w.add(as_r3a(res, tag='test'), spec, task), (None, 'licence'))
            rec, why = w.add(as_r3a(res), spec, task)
            self.assertIsNone(why)
            self.assertEqual(rec['provenance']['licence_tag'], TAG)
        with self.assertRaisesRegex(RR.RecordError, "dev: the run's licence tag is 'test'"):
            FrontWriter(self.out('o4'), RE.RunConfig('p24-test', 'stub', 1, TAG, mode='dev', world_required='sim2'),
                            mode='dev', run_log=self.run_log(), system_pins=SYS_PINS)

    def test_r3a_takes_no_caller_pins_and_needs_a_run_log(self):
        with self.pinned():
            with self.assertRaisesRegex(RR.RecordError, 'never the caller'):
                self.r3a_writer(system_pins=SYS_PINS)
            with mock.patch.dict(os.environ, {PINS.RUN_LOG_ENV: ''}):
                self.raises('no run log', lambda: FrontWriter(self.out('o5'), self.r3a_cfg(), mode='r3a',
                                                                  run_log=None))
            sim = types.SimpleNamespace(mode='r3a', licence_tag=TAG, world_required='sim2', run_id='p24-test',
                                        model='stub', seed=1)
            self.raises("world is 'real'", lambda: FrontWriter(self.out('o7'), sim, mode='r3a',
                                                                   run_log=self.run_log()))
            with self.assertRaisesRegex(RR.RecordError, "run's mode"):
                FrontWriter(self.out('o6'), self.cfg(), mode='r3a', run_log=self.run_log())

    def test_the_run_log_row(self):
        with self.pinned():
            w = self.r3a_writer()
            self.r3a_writer()                                     # the same row again: accepted, not repeated
        rows = PINS.run_log_rows(self.run_log())
        self.assertEqual(rows, [{'run_id': 'p24-test', 'model': 'stub', 'seed': 1, 'world': 'real',
                                 'out_root': w.run_dir, 'mode': 'r3a'}])
        with self.assertRaisesRegex(RR.RecordError, 'another row'):
            self.dev_writer()                                     # the same run id, another mode and world


# ------------------------------------------------------------------------------------------------ B3/B4 exits 10, 9
class TestWorldAndProvenance(Case):
    def test_r3a_needs_the_real_world_from_the_process(self):
        with self.pinned():
            w = self.r3a_writer()
            res, spec, task = ep('small')
            for world in ('sim2', 'test', None):
                self.assertEqual(w.add(dict(as_r3a(res), world=world), spec, task), (None, 'world'))
            r = as_r3a(res)
            r['messages'][1] = dict(r['messages'][1], content=r['messages'][1]['content'] + ' world real')
            rec, why = w.add(r, spec, task)
            self.assertIsNone(why)
            self.assertEqual(rec['provenance']['world'], 'real')

    def test_drive_records_r2_provenance_never_reaches_a_record(self):
        """P24a review: drive.record hard-codes the dry run's MODEL / RUN_ID / RUN_SEED (drive.py:872); the record
        writer builds provenance from the run config and the process's world only."""
        res, spec, task = ep('full')
        res = as_r3a(res)
        shim = types.SimpleNamespace(messages=res['messages'], turn_log=res['turn_log'],
                                     server_calls=lambda: res['server_calls'])
        r2 = D.record(shim, 'code', 'full', {}, {'family': 'full_episode'}, None)
        self.assertEqual(r2['provenance'], {'model': D.MODEL, 'run_id': D.RUN_ID, 'seed': D.RUN_SEED})
        with self.pinned():
            rec, why = self.r3a_writer().add(res, spec, task)
        self.assertIsNone(why)
        self.assertEqual(rec['provenance'], {'model': 'stub', 'run_id': 'p24-test', 'seed': 1, 'world': 'real',
                                             'licence_tag': TAG})
        self.assertEqual(rec['turns'], r2['turns'])                # the same turns as drive.record builds
        self.assertEqual(rec['server_calls'], r2['server_calls'])
        for v in (D.MODEL, D.RUN_ID):
            self.assertNotIn(v, json.dumps(rec['provenance']))


# ------------------------------------------------------------------------------------------------ B5 exit 3 (r3a)
class TestExit3Undo(Case):
    def test_an_instructed_undo_gets_its_entry(self):
        with self.pinned():
            rec, why = self.r3a_writer().add(as_r3a(ep('instructed')[0]), *ep('instructed')[1:])
        self.assertIsNone(why)
        users = [i for i, t in enumerate(rec['turns']) if t['role'] == 'user']
        self.assertEqual(len(users), 2)                            # RECOVERY_OPENING and the instruction
        (e,) = rec['undo_evidence']
        self.assertEqual(e['kind'], 'instructed')
        self.assertEqual(e['instruction_turn'], users[-1])
        self.assertEqual(e['turn'], users[-1] + 1)
        self.assertEqual([c['name'] for c in rec['server_calls'] if c['turn'] == e['turn']].count('doc.undo'), 1)
        self.assertEqual(RR.exporter().check_undos(rec), (True, ''))

    def test_an_uninstructed_undo_or_restore_is_refused(self):
        with self.pinned():
            w = self.r3a_writer()
            res, spec, task = ep('full_undo')
            self.assertIn('doc.undo', [c['name'] for c in res['server_calls']])
            self.assertEqual(w.add(as_r3a(res), spec, task), (None, 'undo_unevidenced'))
            res, spec, task = ep('small')
            r = as_r3a(res)
            r['server_calls'].append({'turn': 1, 'name': 'doc.restore', 'args': {}})
            self.assertEqual(w.add(r, spec, task), (None, 'undo_unevidenced'))
            res, spec, task = ep('instructed')                     # the instructed task, but not on the list
            self.assertEqual(w.add(as_r3a(res), spec, dict(task, recovery='stale_result')), (None, 'undo_unevidenced'))

    def test_a_second_undo_in_the_instructed_turn_is_refused(self):
        with self.pinned():
            w = self.r3a_writer()
            res, spec, task = ep('instructed')
            r = as_r3a(res)
            u = next(c['turn'] for c in r['server_calls'] if c['name'] == 'doc.undo')
            r['server_calls'].append({'turn': u, 'name': 'doc.undo', 'args': {}})
            self.assertEqual(w.add(r, spec, task), (None, 'undos'))

    def test_r3a_refuses_every_other_evidence_kind(self):
        with self.pinned():
            w = self.r3a_writer()
            res, spec, task = ep('instructed')
            good = RR.evidence_for
            for kind in ('measured', 'state', 'rule', None):
                def forged(*a, kind=kind):
                    out = good(*a)
                    e = dict(out[0])
                    if kind is None:
                        e.pop('kind')                              # no kind: the exporter reads it as measured
                    else:
                        e['kind'] = kind
                    return [e]
                with mock.patch.object(RR, 'evidence_for', forged):
                    self.assertEqual(w.add(as_r3a(res), spec, task), (None, 'evidence_kind'), kind)
        self.assertIsNone(RR.evidence_problem({'undo_evidence': [{'kind': 'measured'}]}, 'dev'))
        self.assertIsNotNone(RR.evidence_problem({'undo_evidence': 'x'}, 'dev'))

    def test_the_k_table_is_optional_and_recorded(self):
        for k in (None, 'b' * 64):
            with self.subTest(k=k), self.pinned(K_TABLE_R3A_SHA256=k):
                rec, why = FrontWriter(self.out(f'o_{k is None}'), self.r3a_cfg(), mode='r3a',
                                           run_log=self.out(f'rl_{k is None}.jsonl')).add(
                    as_r3a(ep('small')[0]), *ep('small')[1:])
                self.assertIsNone(why)
                self.assertEqual(rec['meta']['runner']['k_table_sha256'], k)
                self.assertEqual(rec['meta']['runner']['prereg_sha256'], '1' * 64)


# ------------------------------------------------------------------------------------------------ B6 margin
class TestMargin(Case):
    def test_a_margin_render_is_excluded_and_counted(self):
        with self.pinned():
            w = self.r3a_writer()
            res, spec, task = ep('full')
            r = as_r3a(res)
            r['h3_log'] = [{'view': 'match:r1', 'yaw': CANARY_NUM, 'pitch': 1.5, 'margin_deg': 4.0, 'mode': 'agent'},
                           {'view': 'front', 'yaw': 2.0, 'pitch': 0.5, 'margin_deg': 8.0, 'mode': 'agent'}]
            self.assertEqual(w.add(r, spec, task), (None, 'margin_render'))
            self.assertIsNone(w.add(as_r3a(res), spec, task)[1])
        rep = w.report()
        self.assertEqual((rep['excluded'], rep['margin_views'], rep['written']), ({'margin_render': 1}, 2, 1))
        self.assertNotIn(str(CANARY_NUM), self.files_text(w))

    def test_r3a_refuses_an_unverified_h3_log(self):
        with self.pinned():
            w = self.r3a_writer()
            res, spec, task = ep('small')
            r = as_r3a(res)
            r['privileged'] = dict(r['privileged'], h3_log_standin='stand-in: no h3_log')
            self.assertEqual(w.add(r, spec, task), (None, 'h3_unverified'))
            self.assertEqual(w.add(dict(as_r3a(res), h3_log=None), spec, task), (None, 'h3_unverified'))
            self.assertEqual(w.add(dict(as_r3a(res), h3_log='x'), spec, task), (None, 'h3_unverified'))
        dw = FrontWriter(self.out('dev'), self.cfg(), mode='dev', run_log=self.out('rl2.jsonl'),
                             system_pins=SYS_PINS)
        self.assertIsNone(dw.add(*ep('small'))[1])                  # dev: a stand-in is allowed (never exported)

    def test_a_margin_render_is_excluded_in_dev_too(self):
        """Fix round S3: the P4 POLICY exclusion holds in every mode, not only in r3a."""
        dw = self.dev_writer()
        res, spec, task = ep('small')
        r = copy.deepcopy(res)
        r['h3_log'] = [{'view': 'front', 'yaw': 1.0, 'pitch': 0.0, 'margin_deg': 3.0, 'mode': 'agent'}]
        self.assertEqual(dw.add(r, spec, task), (None, 'margin_render'))
        self.assertIsNone(dw.add(res, spec, task)[1])
        rep = dw.report()
        self.assertEqual((rep['excluded'], rep['margin_views'], rep['written']), ({'margin_render': 1}, 1, 1))


# ------------------------------------------------------------------------------------------------ B7 images
class TestImages(Case):
    def test_images_are_written_by_sha_and_verified(self):
        with self.pinned():
            w = self.r3a_writer()
            res, spec, task = ep('full')
            res = as_r3a(res)
            rec, why = w.add(res, spec, task)
        self.assertIsNone(why)
        items = RR.image_items(rec)
        self.assertGreater(len(items), 3)                          # three references and at least one render
        names = sorted(os.listdir(os.path.join(w.run_dir, RR.IMAGES_DIR)))
        self.assertEqual(names, sorted({f'{h}.jpg' for h, _ in items} | {f'{FF["sha256"]}.jpg'}))   # P24c: the front
        for h, size in items:
            with open(os.path.join(w.run_dir, RR.IMAGES_DIR, f'{h}.jpg'), 'rb') as f:
                b = f.read()
            self.assertEqual(hashlib.sha256(b).hexdigest(), h)
            self.assertEqual(b, res['images'][h]['bytes'])           # the bytes the model saw
            self.assertEqual(RR._decoded_size(b), (list(size), 'JPEG'))
        self.assertEqual(RR.verify_images(rec, w.run_dir), (True, ''))
        with self.pinned():
            self.assertIsNone(w.add(res, spec, task)[1])             # the same images again: re-hashed, not rewritten
        self.assertEqual((w.report()['images_written'], w.report()['images_reused']), (len(names), len(names)))

    def test_a_bad_image_is_refused(self):
        res, spec, task = ep('full')
        res = as_r3a(res)
        h = RR.image_items({'turns': RR.turns_of(res)[0]})[0][0]
        cases = {'ext': lambda r: r['images'][h].update(ext='png'),
                 'size': lambda r: r['images'][h].update(size=[1, 1]),
                 'hash': lambda r: r['images'][h].update(bytes=r['images'][h]['bytes'] + b'\0'),
                 'missing': lambda r: r['images'].pop(h)}
        with self.pinned():
            w = self.r3a_writer()
            for name, f in cases.items():
                r = copy.deepcopy(res)
                f(r)
                self.assertEqual(w.add(r, spec, task), (None, 'images'), name)
            r = copy.deepcopy(res)              # bytes that hash right, of the store's size, not the turn's (strict)
            b = jpeg(Image.new('RGB', (9, 7)))
            hh = hashlib.sha256(b).hexdigest()
            for m in r['messages']:
                for it in m['content'] if isinstance(m.get('content'), list) else []:
                    if isinstance(it, dict) and it.get('sha256') == h:
                        it['sha256'] = hh
            r['images'][hh] = dict(r['images'][h], bytes=b, size=[9, 7])
            self.assertEqual(w.add(r, spec, task), (None, 'images'))
            size = res['images'][h]['size']             # S3: PNG bytes of the right size and hash, stored as 'jpg'
            buf = io.BytesIO()
            Image.new('RGB', tuple(size), (90, 60, 40)).save(buf, 'PNG')
            png = buf.getvalue()
            hp = hashlib.sha256(png).hexdigest()
            r = json.loads(json.dumps({k: v for k, v in res.items() if k not in ('images', 'final_front')})
                           .replace(h, hp))
            r['final_front'] = copy.deepcopy(res['final_front'])          # P25 S2: the result's front (its bytes)
            r['images'] = dict(copy.deepcopy(res['images']), **{hp: {'bytes': png, 'size': list(size), 'ext': 'jpg'}})
            self.assertEqual(RR.image_problem([(hp, list(size))], r['images'], strict=True),
                             f'image {hp[:12]}: decodes to {list(size)} PNG; the store states {list(size)}, the turn '
                             f'{list(size)}')
            self.assertEqual(w.add(r, spec, task), (None, 'images'))
            self.assertIsNone(w.add(copy.deepcopy(res), spec, task)[1])
        self.assertEqual(len(self.lines(w)), 1)

    def test_a_corrupt_store_file_stops_the_writer(self):
        with self.pinned():
            w = self.r3a_writer()
            res, spec, task = ep('full')
            res = as_r3a(res)
            h = RR.image_items({'turns': RR.turns_of(res)[0]})[0][0]
            p = os.path.join(w.run_dir, RR.IMAGES_DIR, f'{h}.jpg')
            with open(p, 'wb') as f:
                f.write(b'not the image')
            with self.assertRaisesRegex(RR.RecordError, 'does not hash to its name'):
                w.add(res, spec, task)
            w2 = FrontWriter(self.out('o2'), self.r3a_cfg(), mode='r3a', run_log=self.out('rl2.jsonl'))
            good = self.out('good.jpg')
            with open(good, 'wb') as f:
                f.write(res['images'][h]['bytes'])
            os.symlink(good, os.path.join(w2.run_dir, RR.IMAGES_DIR, f'{h}.jpg'))
            self.raises('not a plain file', lambda: w2.add(res, spec, task))
        self.assertEqual(self.lines(w), [])
        self.assertEqual(self.lines(w2), [])

    def test_verify_images_catches_a_changed_file(self):
        with self.pinned():
            w = self.r3a_writer()
            rec, _ = w.add(as_r3a(ep('full')[0]), *ep('full')[1:])
        h = RR.image_items(rec)[0][0]
        p = os.path.join(w.run_dir, RR.IMAGES_DIR, f'{h}.jpg')
        with open(p, 'ab') as f:
            f.write(b'\0')
        self.assertFalse(RR.verify_images(rec, w.run_dir)[0])
        os.unlink(p)
        self.assertEqual(RR.verify_images(rec, w.run_dir), (False, f'image {h[:12]}: missing or not a plain file'))

    def test_verify_images_refuses_a_symlink_and_a_non_jpeg(self):
        """Fix round S3: the read side refuses a symlinked image file (even one to the right bytes) and bytes that
        hash to their name and decode to the stated size but are not JPEG."""
        with self.pinned():
            w = self.r3a_writer()
            rec, _ = w.add(as_r3a(ep('full')[0]), *ep('full')[1:])
        self.assertEqual(RR.verify_images(rec, w.run_dir), (True, ''))
        h, size = RR.image_items(rec)[0]
        p = os.path.join(w.run_dir, RR.IMAGES_DIR, f'{h}.jpg')
        good = self.out('good.jpg')
        os.rename(p, good)
        os.symlink(good, p)
        self.assertEqual(RR.verify_images(rec, w.run_dir), (False, f'image {h[:12]}: missing or not a plain file'))
        os.unlink(p)
        os.rename(good, p)
        buf = io.BytesIO()
        Image.new('RGB', tuple(size), (90, 60, 40)).save(buf, 'PNG')
        png = buf.getvalue()
        hp = hashlib.sha256(png).hexdigest()
        with open(os.path.join(w.run_dir, RR.IMAGES_DIR, f'{hp}.jpg'), 'wb') as f:
            f.write(png)
        bad = json.loads(json.dumps(rec).replace(h, hp))
        self.assertEqual(RR.verify_images(bad, w.run_dir), (False, f'image {hp[:12]}: decodes to {list(size)} PNG, '
                                                                   f'the turn states {list(size)}'))


# ------------------------------------------------------------------------------------------------ B8 privacy
class TestPrivacy(Case):
    """The private keys go in no record file at all: canaries planted in every one never reach the records, the
    report, the run log or the training view."""

    @staticmethod
    def plant(r):
        r['measure_priv_log'] = [{'tx': 'cell 1', 'name': 'measure.compare_shape', 'value': CANARY_NUM,
                                  'log': {'secret': CANARY + 'priv'}}]
        r['scene'] = dict(r['scene'], template={'positions_mm': [CANARY_NUM], 'name': CANARY + 'tpl'},
                          stats={'details': {'items': [{'detail': CANARY + 'det', 'path': '/x/' + CANARY}]}})
        r['validity_faults'] = dict(r['validity_faults'], note=CANARY + 'val')
        r['privileged'] = dict(r['privileged'], rule=CANARY + 'rule')
        r['measure_log'] = [{'turn': 0, 'name': 'measure.x', 'kw': {}, 'value': CANARY + 'mlog'}]
        r['record'] = dict(r['record'] or {}, canary=CANARY + 'rec')
        return r

    def test_canaries_reach_no_written_file(self):
        EX = RR.exporter()
        with self.pinned():
            w = self.r3a_writer()
            for name in ('small', 'instructed', 'full'):
                res, spec, task = ep(name)
                rec, why = w.add(self.plant(as_r3a(res)), spec, task)
                self.assertIsNone(why, name)
                view, _ = EX.training_view(rec)
                self.assertNotIn(CANARY, json.dumps(view))
            r = self.plant(as_r3a(ep('small')[0]))
            r['h3_log'] = [{'view': 'match:r1', 'yaw': CANARY_NUM, 'pitch': 0.0, 'margin_deg': 1.0,
                            'mode': CANARY + 'h3'}]
            self.assertEqual(w.add(r, *ep('small')[1:]), (None, 'margin_render'))
        text = self.files_text(w)
        self.assertNotIn(CANARY, text)
        self.assertNotIn(str(CANARY_NUM), text)
        self.assertEqual(w.report()['written'], 3)

    def test_private_problem_backstop(self):
        res = self.plant(as_r3a(ep('small')[0]))
        with self.pinned():
            rec, _ = self.r3a_writer().build(res, *ep('small')[1:], final_front=dict(FF))
        self.assertIsNone(RR.private_problem(rec, res))
        for k in ('measure_priv_log', 'h3_log', 'validity_faults', 'privileged', 'scene', 'shot'):
            bad = copy.deepcopy(rec)
            bad['meta']['x'] = {k: 1}
            self.assertEqual(RR.private_problem(bad), f'the record holds the private key {k!r}')
        for v in (res['scene']['template'], res['scene']['stats']['details'], res['measure_priv_log'][0],
                  res['measure_priv_log']):
            bad = copy.deepcopy(rec)
            bad['meta']['copy'] = copy.deepcopy(v)
            self.assertEqual(RR.private_problem(bad, res), 'the record holds a whole private value of the result')
        with self.pinned(), mock.patch.object(RR.RecordWriter, 'meta_of',
                                              lambda self, r: dict(r['meta'], tpl=r['scene']['template'])):
            self.assertEqual(self.r3a_writer().add(res, *ep('small')[1:]), (None, 'private'))


class TestSpecMeta(Case):
    """Fix round S5: only SPEC_META's keys of the spec's meta reach a record, each of its kind; a canary planted in the
    spec's meta (R2 drive's face_error_mm_privileged pattern) refuses the episode and reaches no written file."""
    GOOD = {'person_id': 'p-test-1', 'library': 'identity_v21', 'run': 'r3a', 'sampler': 'r3a_pool_v2', 'k': 3,
            'face_state_sha256': 'a' * 64, 'recipe_sha256': 'b' * 64, 'block': 'dev30600-dev30624',
            'adult_table_sha256': 'c' * 64, 'adult_report_sha256': 'd' * 64}       # P24c item 9: the gate's keys

    def test_the_allowlisted_keys_are_written(self):
        self.assertEqual(sorted(RR.SPEC_META), sorted(self.GOOD))     # the ruling's list, not the module's
        with self.pinned():
            w = self.r3a_writer()
            res, spec, task = ep('small')
            r = as_r3a(res)
            r['meta'] = dict(self.GOOD)
            rec, why = w.add(r, spec, task)
        self.assertIsNone(why)
        self.assertEqual({k: v for k, v in rec['meta'].items() if k != 'runner'}, self.GOOD)
        with self.pinned():
            self.assertIsNone(RR.check_record(rec, 'r3a'))

    def test_a_meta_canary_is_refused_and_written_nowhere(self):
        res, spec, task = ep('small')
        bad = {'face_error_mm_privileged': CANARY_NUM, 'target': {'nose_width_mm': CANARY}, 'note': CANARY,
               'block': [CANARY], 'person_id': {'id': CANARY}, 'k': True, 'face_state_sha256': CANARY,
               'recipe_sha256': 'B' * 64, 'library': '', 'sampler': 7, 1: CANARY, 'adult_table_sha256': CANARY,
               'adult_report_sha256': 'D' * 64}
        with self.pinned():
            w = self.r3a_writer()
            for k, v in bad.items():
                r = as_r3a(res)
                r['meta'][k] = v
                self.assertEqual(w.add(r, spec, task), (None, 'meta'), k)
            self.assertIsNone(w.add(as_r3a(res), spec, task)[1])
        dlog = self.out('rl_dev.jsonl')
        dw = self.dev_writer(root='out_dev', run_log=dlog)
        for k in ('face_error_mm_privileged', 'note'):
            r = copy.deepcopy(res)
            r['meta'] = dict(r['meta'] or {})
            r['meta'][k] = bad[k]
            self.assertEqual(dw.add(r, spec, task), (None, 'meta'), k)
        with open(dlog, encoding='utf-8') as f:
            text = self.files_text(w) + self.files_text(dw) + f.read()
        self.assertNotIn(CANARY, text)
        self.assertNotIn(str(CANARY_NUM), text)
        self.assertEqual((w.report()['excluded'], w.report()['written']), ({'meta': len(bad)}, 1))

    def test_spec_meta_problem(self):
        self.assertIsNone(RR.spec_meta_problem(dict(self.GOOD)))
        self.assertIsNone(RR.spec_meta_problem({}))
        self.assertIn('allowlist', RR.spec_meta_problem({'runner': {}}))
        self.assertIn('allowlist', RR.spec_meta_problem({'not_for_training': 'x'}))
        self.assertEqual(RR.spec_meta_problem({'k': True}), 'meta.k is not of kind int (S5)')
        self.assertEqual(RR.spec_meta_problem({'k': 2.0}), 'meta.k is not of kind int (S5)')
        self.assertEqual(RR.spec_meta_problem({'recipe_sha256': 'A' * 64}),
                         'meta.recipe_sha256 is not of kind sha256 (S5)')
        self.assertIsNotNone(RR.spec_meta_problem([]))


# ------------------------------------------------------------------------------------------------ P24c
class TestP24c(Case):
    """P24c items 3, 4, 5/6, 7, 9: P25's final front render (meta.runner.final_front {sha256, size}: required in r3a,
    optional in dev, checked when given, stored in images/, never in turns), the exact R-2 markers, the shot record's
    privacy and the refused-call counts."""

    def test_final_front_present(self):
        with self.pinned():
            w = self.r3a_writer()
            res, spec, task = ep('full')
            rec, why = w.add(as_r3a(res), spec, task)
            self.assertIsNone(why)
            self.assertIsNone(RR.check_record(rec, 'r3a'))
        self.assertEqual(rec['meta']['runner']['final_front'], {'sha256': FF['sha256'], 'size': [48, 64]})
        self.assertEqual(RR.verify_images(rec, w.run_dir), (True, ''))       # the named file was written
        p = os.path.join(w.run_dir, RR.IMAGES_DIR, FF['sha256'] + '.' + RR.IMAGE_EXT)
        self.assertTrue(os.path.isfile(p), p)
        with open(p, 'rb') as f:
            self.assertEqual(f.read(), FRONT)
        self.assertNotIn(FF['sha256'], json.dumps(rec['turns']))          # never model-visible
        view, _ = RR.exporter().training_view(rec)
        self.assertNotIn(FF['sha256'], json.dumps(view))
        with open(p, 'ab') as f:
            f.write(b'\0')
        self.assertEqual(RR.verify_images(rec, w.run_dir),
                         (False, f'image {FF["sha256"][:12]}: the file does not hash to its name'))

    def test_runner_keys_allowlist(self):
        """P24c (from P25's design): meta.runner holds exactly RUNNER_KEYS, each value of its kind; an unknown key, a
        missing one or a wrong kind refuses (check_record, and so the writer's own self-check)."""
        with self.pinned():
            w = self.r3a_writer()
            res, spec, task = ep('small')
            rec, why = w.add(as_r3a(res), spec, task)
            self.assertIsNone(why)
            blk = rec['meta']['runner']
            self.assertEqual(set(blk), set(RR.RUNNER_KEYS))
            self.assertIsNone(RR.runner_meta_problem(blk))
            self.assertEqual(blk['groom_builder'], 'stable_v1')
            R = 'meta.runner'
            cases = (
                (lambda b: b.update(extra=1), f"{R} key 'extra' is not on its allowlist"),
                (lambda b: b.update(rebuild={}), f'{R}.rebuild.differs_in is missing'),     # P25 added it:
                (lambda b: b.update(reward={'R': 0.5}), f'{R}.reward.look_cand_refused is missing'),   # its tables
                (lambda b: b.update(rebuild=None, reward=None), None,      # no final step, no score: dev only
                 'r3a: meta.runner.rebuild is required'),                  # (P25 NIT 2, 17 Nov: r3a needs it)
                (lambda b: b.pop('timing'), f'{R}.timing is missing'),
                (lambda b: b.pop('groom_builder'), f'{R}.groom_builder is missing'),
                (lambda b: b.update(submitted=1), f'{R}.submitted is not of kind bool'),
                (lambda b: b.update(submitted=None), f'{R}.submitted is not of kind bool'),
                (lambda b: b.update(same='yes'), f'{R}.same is not of kind bool'),
                (lambda b: b.update(task_id=''), f'{R}.task_id is not of kind str'),
                (lambda b: b.update(writer_mode='full'), f'{R}.writer_mode is not of kind mode'),
                (lambda b: b['timing'].update(wall_s=float('nan')), f'{R}.timing.wall_s is not of kind num'),
                (lambda b: b['timing'].update(gen_s=True), f'{R}.timing.gen_s is not of kind num'),
                (lambda b: b['timing'].update(start_s=1.0), f"{R}.timing key 'start_s' is not on its allowlist"),
                (lambda b: b.update(timing=None), f'{R}.timing is an object'),
                (lambda b: b['budget'].update(budget=24.0), f'{R}.budget.budget is not of kind int'),
                (lambda b: b['recovered_faults']['kinds'].update(x=-1), f'{R}.recovered_faults.kinds is not of kind '
                                                                        'counts'),
                (lambda b: b.update(refused_calls={'face.start_from': True}), f'{R}.refused_calls is not of kind '
                                                                               'counts'),
                (lambda b: b.update(prereg_sha256='A' * 64), f'{R}.prereg_sha256 is not of kind sha256'),
                (lambda b: b.update(groom_builder=''), f'{R}.groom_builder is not of kind str'),
                (lambda b: b['final_front'].update(shot={}), f"{R}.final_front key 'shot' is not on its allowlist"),
                (lambda b: b['final_front'].update(size=[48, 0]), f'{R}.final_front.size is not of kind size'),
                (lambda b: b['start_face'].update(kind='pool'), f'{R}.start_face.kind is not of kind start_kind'),
                (lambda b: b['start_face'].update(sha256='E' * 64), f'{R}.start_face.sha256 is not of kind sha256'),
                (lambda b: b['start_face'].update(id='r3a_pool_mean'), f"{R}.start_face key 'id' is not on its "
                                                                        'allowlist'),
                (lambda b: b['start_face'].update(source='drawn'), f'{R}.start_face.source is not of kind '
                                                                     'start_source'),           # 17 Nov
                (lambda b: b['start_face'].update(source=None), f'{R}.start_face.source is not of kind start_source'),
                (lambda b: b['start_face'].update(rows_sha256='D' * 64), f'{R}.start_face.rows_sha256 is not of kind '
                                                                           'sha256'),
                (lambda b: b['start_face'].pop('rows_sha256'), f'{R}.start_face.rows_sha256 is missing'),
                (lambda b: b.pop('built'), f'{R}.built is missing'),                              # P24c (P3's turn)
                (lambda b: b.update(built=['face', 'env']), f'{R}.built is not of kind built'),     # not sorted
                (lambda b: b.update(built=['env', 'env', 'face']), f'{R}.built is not of kind built'),
                (lambda b: b.update(built=[]), f'{R}.built is not of kind built'),
                (lambda b: b.update(built=['env', '']), f'{R}.built is not of kind built'),
                (lambda b: b.update(built='env'), f'{R}.built is not of kind built'),
                (lambda b: b.update(built=['env', 2]), f'{R}.built is not of kind built'),
                (lambda b: b.pop('library_view'), f'{R}.library_view is missing'),            # P24c (R2g-a)
                (lambda b: b.update(library_view='R3A'), f'{R}.library_view is not of kind view'),
                (lambda b: b.update(library_view=''), f'{R}.library_view is not of kind view'),
                (lambda b: b['timing'].pop('wall_basis'), f'{R}.timing.wall_basis is missing'),     # R2i-a
                (lambda b: b.pop('dry_run'), f'{R}.dry_run is missing'),                          # 17 Nov
                (lambda b: b.update(dry_run=None), f'{R}.dry_run is not of kind bool'),
                (lambda b: b.update(dry_run=0), f'{R}.dry_run is not of kind bool'),
                (lambda b: b['timing'].update(wall_basis=''), f'{R}.timing.wall_basis is not of kind str'),
                (lambda b: b['timing'].update(wall_basis=1.0), f'{R}.timing.wall_basis is not of kind str'),
                (lambda b: b.update(same=None, rebuild_ok=None, end_reason=None, budget=None, refused_calls=None,
                                    recovered_faults=None, k_table_sha256=None), None),
                (lambda b: b['budget'].update(used=0.25, left=23.75), None),
            )
            for case in cases:
                f, want = case[:2]
                bad = copy.deepcopy(rec)
                f(bad['meta']['runner'])
                got = RR.runner_meta_problem(bad['meta']['runner'])
                self.assertEqual(got if want is None else (got or '')[:len(want)], want)
                if len(case) > 2:                                        # r3a's own rule (check_record) refuses it
                    self.assertEqual((RR.check_record(bad, 'r3a') or '')[:len(case[2])], case[2])
                elif want is None:
                    self.assertIsNone(RR.check_record(bad, 'r3a'))
                else:
                    self.assertIsNotNone(RR.check_record(bad, 'r3a'), want)
            with mock.patch.object(RR, 'refused_calls_of', lambda res: {'face.start_from': -1}):
                self.assertEqual(w.add(as_r3a(res), spec, task), (None, 'fields'))    # the writer's self-check
        dw = self.dev_writer(root='out_dev', run_log=self.out('rl_dev.jsonl'))
        rec, why = dw.add(*ep('small'))
        self.assertIsNone(why)
        self.assertEqual(set(rec['meta']['runner']), set(RR.RUNNER_KEYS))
        self.assertIsNone(rec['meta']['runner']['groom_builder'])                    # dev: the config's (None)
        self.assertIsNone(RR.check_record(rec, 'dev'))

    def test_start_face_is_recorded(self):
        """P24c (R2g-a): meta.runner.start_face is the trusted start's {kind, sha256, source, rows_sha256} (17 Nov:
        the start rows' source, which must be the start's own, and their sha256): pool_mean or person, required in
        r3a, None in dev."""
        with self.pinned():
            w = self.r3a_writer()
            res, spec, task = ep('small')
            rec, why = w.add(as_r3a(res), spec, task)
            self.assertIsNone(why)
            self.assertEqual(rec['meta']['runner']['start_face'], {'kind': 'pool_mean', 'sha256': 'e' * 64,
                                                                   'source': 'start_calls', 'rows_sha256': 'd' * 64})
            r = as_r3a(res)
            r['start_face'] = {'library': 'identity_v21', 'id': 'dev30600', 'sha256': 'f' * 64, 'kind': 'person',
                               'source': 'person', 'rows_sha256': 'c' * 64}
            rec, why = w.add(r, spec, task)
            self.assertIsNone(why)
            self.assertEqual(rec['meta']['runner']['start_face'], {'kind': 'person', 'sha256': 'f' * 64,
                                                                   'source': 'person', 'rows_sha256': 'c' * 64})
            self.assertNotIn('dev30600', json.dumps(rec['meta']['runner']))      # the kind and the shas only
            for bad in (None, dict(START_REF, kind='other'), dict(START_REF, kind='person', sha256='x'),
                        dict(START_REF, kind='pool_mean', source='start_calls'),
                        dict(START_REF, kind='pool_mean', source='rows', rows_sha256='d' * 64)):
                r = as_r3a(res)
                r['start_face'] = bad
                try:                        # a crash is a failed check here (the mutant harness counts FAILs)
                    got = w.add(r, spec, task)
                except Exception as e:              # noqa: BLE001
                    self.fail(f'the writer raised {type(e).__name__} on start_face {bad!r}')
                self.assertEqual(got, (None, 'fields'), bad)
            b = copy.deepcopy(rec)
            b['meta']['runner']['start_face'] = None
            try:
                got = RR.check_record(b, 'r3a')
            except Exception as e:                  # noqa: BLE001
                self.fail(f'check_record raised {type(e).__name__} on a record without its start face')
            self.assertEqual(got, 'r3a: meta.runner.start_face is required (the trusted start: {kind, sha256, source, '
                                  'rows_sha256}; P24c)')
            want = ("r3a: meta.runner.start_face's source is the start's (a pooled-mean start applies start_calls "
                    "rows, a person start its released state; 17 Nov)")
            for kind, source in (('person', 'start_calls'), ('pool_mean', 'person')):
                b = copy.deepcopy(rec)
                b['meta']['runner']['start_face'].update(kind=kind, source=source)
                self.assertIsNone(RR.runner_meta_problem(b['meta']['runner']))       # each field of its kind
                self.assertEqual(RR.check_record(b, 'r3a'), want, (kind, source))
        dw = self.dev_writer(root='out_dev', run_log=self.out('rl_dev.jsonl'))
        rec, why = dw.add(*ep('small'))
        self.assertIsNone(why)
        self.assertIsNone(rec['meta']['runner']['start_face'])

    def test_built_is_recorded(self):
        """P24c (P3's rebase turn): meta.runner.built is the result's built, the episode backend's own set as
        rinfo reports it (sorted); r3a requires it with 'env' (check_record, so the writer refuses a result without);
        a dev record carries what its backend built (default_built: the face only)."""
        with self.pinned():
            w = self.r3a_writer()
            res, spec, task = ep('small')
            rec, why = w.add(as_r3a(res), spec, task)
            self.assertIsNone(why)
            self.assertEqual(rec['meta']['runner']['built'], ['env', 'eyes', 'face', 'skin'])
            r = as_r3a(res)
            r['built'] = ['env', 'face']                  # the topo pooled-mean template's set
            rec2, why = w.add(r, spec, task)
            self.assertIsNone(why)
            self.assertEqual(rec2['meta']['runner']['built'], ['env', 'face'])
            for bad in (None, ['eyes', 'face', 'skin'], ['face'], ['face', 'env']):
                r = as_r3a(res)
                r['built'] = bad
                self.assertEqual(w.add(r, spec, task), (None, 'fields'), bad)
            for bad in (None, ['eyes', 'face', 'skin']):
                b = copy.deepcopy(rec)
                b['meta']['runner']['built'] = bad
                self.assertEqual(RR.check_record(b, 'r3a'),
                                 "r3a: meta.runner.built holds 'env' (the backend builds env: R3A_BUILT; P24c)", bad)
                self.assertIsNone(RR.check_record(dict(b, meta=dict(b['meta'], runner=dict(
                    b['meta']['runner'], built=['env'] + (bad or [])))), 'r3a'))
        dw = self.dev_writer(root='out_dev', run_log=self.out('rl_dev.jsonl'))
        rec, why = dw.add(*ep('small'))
        self.assertIsNone(why)
        self.assertEqual(rec['meta']['runner']['built'], ['face'])
        self.assertIsNone(RR.check_record(rec, 'dev'))
        b = copy.deepcopy(rec)
        b['meta']['runner']['built'] = None
        self.assertIsNone(RR.check_record(b, 'dev'))      # dev: None allowed (a result without rinfo's set)

    def test_library_view_is_recorded(self):
        """R2g-a's R3a help overlay: meta.runner.library_view is the result's (rinfo's) view: 'r3a' required in
        r3a (check_record, so the writer refuses another), 'full' (or None) in dev."""
        with self.pinned():
            w = self.r3a_writer()
            res, spec, task = ep('small')
            rec, why = w.add(as_r3a(res), spec, task)
            self.assertIsNone(why)
            self.assertEqual(rec['meta']['runner']['library_view'], 'r3a')
            for bad in (None, 'full', 'other'):
                r = as_r3a(res)
                r['library_view'] = bad
                self.assertEqual(w.add(r, spec, task), (None, 'fields'), bad)
            for bad in (None, 'full'):
                b = copy.deepcopy(rec)
                b['meta']['runner']['library_view'] = bad
                self.assertEqual(RR.check_record(b, 'r3a'),
                                 "r3a: meta.runner.library_view is 'r3a' (R2g-a's R3a help overlay; P24c)", bad)
        dw = self.dev_writer(root='out_dev', run_log=self.out('rl_dev.jsonl'))
        rec, why = dw.add(*ep('small'))
        self.assertIsNone(why)
        self.assertEqual(rec['meta']['runner']['library_view'], 'full')
        b = copy.deepcopy(rec)
        b['meta']['runner']['library_view'] = None
        self.assertIsNone(RR.check_record(b, 'dev'))
        b['meta']['runner']['library_view'] = 'r3a'
        self.assertEqual(RR.check_record(b, 'dev'),
                         "a dev record's meta.runner.library_view is 'full' (the r3a view is mode 'r3a''s only)")

    def test_wall_basis_is_recorded(self):
        """R2i-a: meta.runner.timing carries the result's timing.wall_basis, the episode's own-time basis
        (codeact_episode.WALL_BASIS, which StepEpisode's result states), so L2a can assert own time: exactly that text
        in r3a (check_record, so the writer refuses another or none), None or that text in dev."""
        why_r3a = ("r3a: meta.runner.timing.wall_basis is the episode's own-time basis (codeact_episode.WALL_BASIS; "
                   "R2i-a, so L2a can assert own time)")
        why_dev = "a dev record's meta.runner.timing.wall_basis is None or the episode's own-time basis (R2i-a)"
        self.assertIn('own time', RR.WALL_BASIS)
        with self.pinned():
            w = self.r3a_writer()
            res, spec, task = ep('small')
            self.assertEqual(res['timing']['wall_basis'], RR.WALL_BASIS)       # the episode's result states it
            rec, why = w.add(as_r3a(res), spec, task)
            self.assertIsNone(why)
            t = rec['meta']['runner']['timing']
            self.assertEqual(t, {k: res['timing'][k] for k in ('wall_s', 'gen_s', 'tool_s', 'elapsed_s', 'wall_basis')})
            self.assertIsNone(RR.check_record(rec, 'r3a'))
            for bad in (None, 'real time', RR.WALL_BASIS + ' '):
                r = as_r3a(res)
                r['timing'] = dict(r['timing'], wall_basis=bad)
                self.assertEqual(w.add(r, spec, task), (None, 'fields'), bad)
            r = as_r3a(res)
            r['timing'] = {k: v for k, v in r['timing'].items() if k != 'wall_basis'}
            self.assertEqual(w.add(r, spec, task), (None, 'fields'))               # a result that states none
            for bad in (None, 'real time'):
                b = copy.deepcopy(rec)
                b['meta']['runner']['timing']['wall_basis'] = bad
                self.assertEqual(RR.check_record(b, 'r3a'), why_r3a, bad)
        dw = self.dev_writer(root='out_dev', run_log=self.out('rl_dev.jsonl'))
        rec, why = dw.add(*ep('small'))
        self.assertIsNone(why)
        self.assertEqual(rec['meta']['runner']['timing']['wall_basis'], RR.WALL_BASIS)
        self.assertIsNone(RR.check_record(rec, 'dev'))
        b = copy.deepcopy(rec)
        b['meta']['runner']['timing']['wall_basis'] = None
        self.assertIsNone(RR.check_record(b, 'dev'))
        b['meta']['runner']['timing']['wall_basis'] = 'real time'
        self.assertEqual(RR.check_record(b, 'dev'), why_dev)

    def test_dry_run_is_recorded(self):
        """17 Nov: meta.runner.dry_run is the RunConfig's flag (default False), True exactly when the run id starts
        'r3a-dry-' (P26b's dry runs; L2a and R2i-a's production modes refuse it). check_record refuses a record whose
        flag and run id disagree, in every mode, and a dev dry record; a dry record carries no not_for_training stamp
        (the flag replaces it)."""
        why = ("meta.runner.dry_run is True exactly when the run id starts 'r3a-dry-' (P26b's dry runs; L2a and "
               "R2i-a's production modes refuse dry_run True)")
        EX = RR.exporter()
        with self.pinned():
            w = self.r3a_writer()
            res, spec, task = ep('small')
            rec, why0 = w.add(as_r3a(res), spec, task)
            self.assertIsNone(why0)
            self.assertIs(rec['meta']['runner']['dry_run'], False)
            cfg = RE.RunConfig('r3a-dry-p24', 'stub', 1, TAG, mode='r3a', world_required='real', base_dir=self.tmp,
                               dry_run=True, **T.R3A_CFG)
            dw = FrontWriter(self.out('out_dry'), cfg, mode='r3a', run_log=self.out('rl_dry.jsonl'))
            r = as_r3a(res)
            r['run'] = dict(r['run'], run_id='r3a-dry-p24')
            drec, dwhy = dw.add(r, spec, task)
            self.assertIsNone(dwhy)
            self.assertIs(drec['meta']['runner']['dry_run'], True)
            self.assertIsNone(RR.check_record(drec, 'r3a'))
            self.assertFalse(EX.has_stamp(drec))                    # the flag replaces any not_for_training stamp
            for b, flag in ((rec, True), (drec, False)):
                bad = copy.deepcopy(b)
                bad['meta']['runner']['dry_run'] = flag
                self.assertEqual(RR.check_record(bad, 'r3a'), why, flag)
            for b, rid in ((rec, 'r3a-dry-p24'), (drec, 'p24-test')):
                bad = copy.deepcopy(b)
                bad['provenance']['run_id'] = rid
                self.assertEqual(RR.check_record(bad, 'r3a'), why, rid)
            for v in (None, 1, 'False'):
                bad = copy.deepcopy(rec)
                bad['meta']['runner']['dry_run'] = v
                self.assertTrue((RR.check_record(bad, 'r3a') or '').startswith(
                    'meta.runner.dry_run is not of kind bool'), v)
            with mock.patch.object(cfg, 'dry_run', False):           # a config that disagrees: the writer's self-check
                self.assertEqual(dw.add(r, spec, task), (None, 'fields'))
        vw = self.dev_writer(root='out_dev', run_log=self.out('rl_dev.jsonl'))
        rec, why1 = vw.add(*ep('small'))
        self.assertIsNone(why1)
        self.assertIs(rec['meta']['runner']['dry_run'], False)
        self.assertEqual(rec['meta'][EX.STAMP_KEY], EX.STAMP_TEXT)
        self.assertIsNone(RR.check_record(rec, 'dev'))
        bad = copy.deepcopy(rec)
        bad['provenance']['run_id'] = 'r3a-dry-p24'
        bad['meta']['runner']['dry_run'] = True
        self.assertEqual(RR.check_record(bad, 'dev'),
                         "a dev record is never a dry run's (dry_run is mode 'r3a''s only; a dev record carries the "
                         "stamp)")

    def test_groom_builder(self):
        """The 14 Nov must: an r3a writer refuses a run config without groom_builder 'stable_v1'; an r3a record
        carries it as meta.runner.groom_builder, and check_record('r3a') refuses any other value."""
        with self.pinned():
            for bad in (None, 'stable_v2'):
                cfg = self.r3a_cfg()
                cfg.groom_builder = bad                   # (RunConfig itself refuses it: m4_r3a_episode_test)
                with self.assertRaisesRegex(RR.RecordError, "r3a: the run's groom_builder is 'stable_v1'"):
                    FrontWriter(self.out(f'g_{bad}'), cfg, mode='r3a', run_log=self.run_log())
            w = self.r3a_writer()
            rec, why = w.add(as_r3a(ep('small')[0]), *ep('small')[1:])
            self.assertIsNone(why)
            self.assertEqual(rec['meta']['runner']['groom_builder'], 'stable_v1')
            for bad in (None, 'stable_v2'):
                b = copy.deepcopy(rec)
                b['meta']['runner']['groom_builder'] = bad
                self.assertEqual(RR.check_record(b, 'r3a'),
                                 "meta.runner.groom_builder is 'stable_v1' in r3a (the 14 Nov must)")

    def test_final_front_missing_in_r3a(self):
        with self.pinned():
            w = self.r3a_writer()
            res, spec, task = ep('small')
            self.assertEqual(w.add(as_r3a(res), spec, task, final_front=None), (None, 'final_front'))
            rec, why = w.add(as_r3a(res), spec, task)
            self.assertIsNone(why)
            for drop in (True, False):
                bad = copy.deepcopy(rec)
                if drop:
                    bad['meta']['runner'].pop('final_front')
                else:
                    bad['meta']['runner']['final_front'] = None
                self.assertEqual(RR.check_record(bad, 'r3a'),
                                 "r3a: meta.runner.final_front is required (P25's final front render; P24c)")
        self.assertEqual(w.report()['excluded'], {'final_front': 1})
        dw = self.dev_writer(root='out_dev', run_log=self.out('rl_dev.jsonl'))     # dev: optional, checked if given
        rec, why = dw.add(*ep('small'))
        self.assertIsNone(why)
        self.assertIsNone(rec['meta']['runner']['final_front'])
        self.assertIsNone(RR.check_record(rec, 'dev'))
        rec, why = dw.add(*ep('small'), final_front=dict(FF))
        self.assertIsNone(why)
        self.assertEqual(rec['meta']['runner']['final_front']['sha256'], FF['sha256'])
        bad = dict(FF, sha256=hashlib.sha256(b'x').hexdigest())
        self.assertEqual(dw.add(*ep('small'), final_front=bad), (None, 'final_front'))

    def test_final_front_sha_mismatch(self):
        other = front_jpeg(colour=(10, 200, 10))
        other_sha = hashlib.sha256(other).hexdigest()
        buf = io.BytesIO()
        Image.new('RGB', (48, 64), (1, 2, 3)).save(buf, 'PNG')
        png = buf.getvalue()
        bads = ({'bytes': other, 'sha256': FF['sha256']}, {'bytes': FRONT, 'sha256': other_sha},
                {'bytes': FRONT, 'sha256': FF['sha256'].upper()}, {'bytes': FRONT}, dict(FF, extra=1),
                {'bytes': png, 'sha256': hashlib.sha256(png).hexdigest()},
                {'bytes': b'not an image', 'sha256': hashlib.sha256(b'not an image').hexdigest()}, 'x')
        for ff in bads:                                         # refused by final_front_of itself, not later
            with self.assertRaises(RR.Refused, msg=str(ff)[:60]) as cm:
                RR.final_front_of(ff, 'r3a')
            self.assertEqual(cm.exception.reason, 'final_front')
        self.assertEqual(RR.final_front_of(FF, 'r3a'), ({'sha256': FF['sha256'], 'size': [48, 64]}, FRONT))
        with self.pinned():
            w = self.r3a_writer()
            res, spec, task = ep('small')
            for ff in ({'bytes': other, 'sha256': FF['sha256']}, {'bytes': FRONT, 'sha256': other_sha},
                       {'bytes': FRONT, 'sha256': FF['sha256'].upper()}, {'bytes': FRONT}, dict(FF, extra=1),
                       {'bytes': png, 'sha256': hashlib.sha256(png).hexdigest()},
                       {'bytes': b'not an image', 'sha256': hashlib.sha256(b'not an image').hexdigest()}, 'x'):
                self.assertEqual(w.add(as_r3a(res), spec, task, final_front=ff), (None, 'final_front'), str(ff)[:60])
            rec, why = w.add(as_r3a(res), spec, task)
            self.assertIsNone(why)
        self.assertEqual(w.report()['excluded'], {'final_front': 8})
        bad = copy.deepcopy(rec)                                # a written record naming another file
        bad['meta']['runner']['final_front']['sha256'] = other_sha
        self.assertEqual(RR.verify_images(bad, w.run_dir), (False, f'image {other_sha[:12]}: missing or not a plain '
                                                                   f'file'))
        bad['meta']['runner']['final_front'] = {'sha256': FF['sha256'], 'size': [64, 48]}
        self.assertFalse(RR.verify_images(bad, w.run_dir)[0])               # its true size is [48, 64]
        for shape in ({'sha256': FF['sha256']}, {'sha256': 'x' * 64, 'size': [48, 64]},
                      {'sha256': FF['sha256'], 'size': [0, 64]}, {'sha256': FF['sha256'], 'size': [48.0, 64]},
                      {'sha256': FF['sha256'], 'size': [48, 64], 'bytes': 1}):
            self.assertEqual(RR.final_front_problem(shape, 'r3a'), 'meta.runner.final_front is {sha256, size [w, h]}')
            bad['meta']['runner']['final_front'] = shape
            self.assertFalse(RR.verify_images(bad, w.run_dir)[0])
            with self.pinned():
                self.assertIsNotNone(RR.check_record(bad, 'r3a'))

    def test_the_markers_are_r3a_markers(self):
        with self.pinned():
            rec, why = self.r3a_writer().add(as_r3a(ep('small')[0]), *ep('small')[1:])
            self.assertIsNone(why)
            self.assertEqual({k: rec['meta'][k] for k in M.MARKER_KEYS},
                             {'library': M.library(), 'run': M.RUN, 'sampler': M.SAMPLER})
            for k, v in (('library', M.library() + '_x'), ('sampler', 'r3a_pool_v0'), ('run', 'r3b')):
                bad = copy.deepcopy(rec)
                bad['meta'][k] = v
                self.assertIsNotNone(RR.check_record(bad, 'r3a'), k)
            bad = copy.deepcopy(rec)
            bad['meta'].pop('sampler')
            self.assertIn('sampler', RR.check_record(bad, 'r3a'))
            r = as_r3a(ep('small')[0])                                  # today's markers
            with mock.patch.object(M, 'SAMPLER', 'r3a_pool_v9'):         # read from r3a_markers, not a copy
                self.assertEqual(RR.marker_problem(rec['meta']), "meta.sampler is not r3a_markers' value (an R-2 "
                                                                 "marker; P24c)")
                self.assertEqual(self.r3a_writer().add(r, *ep('small')[1:]), (None, 'meta'))

    def test_a_shot_record_reaches_no_written_file(self):
        """Item 7: a reference's shot record (P4's) is private: on PRIVATE_KEYS, refused anywhere in a record, and a
        shot canary in the spec's refs or the result reaches no written file."""
        self.assertIn('shot', RR.PRIVATE_KEYS)
        shot = {'shot_m1_v1': CANARY + 'shot', 'camera': {'yaw_deg': CANARY_NUM}}
        with self.pinned():
            w = self.r3a_writer()
            res, spec, task = ep('full')
            r = as_r3a(res)
            r['scene'] = dict(r['scene'], refs=[{'image_id': 'ref1', 'shot': shot}])
            spec = dict(spec, refs=[{'image_id': 'ref1', 'view': 'front', 'size': [48, 64], 'file': '/nonexistent',
                                     'shot': shot}])
            rec, why = w.add(r, spec, task)
            self.assertIsNone(why)
            with mock.patch.object(RR.RecordWriter, 'meta_of', lambda self, x: dict(x['meta'], x=[{'shot': {}}])):
                self.assertEqual(w.add(as_r3a(res), *ep('full')[1:]), (None, 'private'))
        text = self.files_text(w)
        self.assertNotIn(CANARY, text)
        self.assertNotIn(str(CANARY_NUM), text)

    def test_refused_calls_are_counted(self):
        """Items 5/6: the calls mode 'r3a' refused (the result's refused_calls, from the end state) are in
        meta.runner and summed in the report."""
        with self.pinned():
            w = self.r3a_writer()
            res, spec, task = ep('small')
            for rc in ({'face.fit_measured': 2, 'face.start_from': 1}, {'face.start_from': 1}):
                r = as_r3a(res)
                r['refused_calls'] = dict(rc)
                rec, why = w.add(r, spec, task)
                self.assertIsNone(why)
                self.assertEqual(rec['meta']['runner']['refused_calls'], rc)
            r = as_r3a(res)
            r['refused_calls'] = None                                   # the end state was not read
            rec, why = w.add(r, spec, task)
            self.assertIsNone(rec['meta']['runner']['refused_calls'])
        self.assertEqual(w.report()['refused_calls'], {'face.fit_measured': 2, 'face.start_from': 2})


# ------------------------------------------------------------------------------------------------ N3 the store
REW = {'version': 'p25_reward_v1', 'R': 0.5, 'valid': True, 'why': None, 'terms': {'shape': 0.5},
       'weights': {'shape': 1.0}, 'p_tokens': 0.0, 'r_no_hair': 0.5, 'shape_in': True, 'look_mode': 'neutral',
       'look_regions': None, 'look_target_dropped': None, 'look_cand_refused': None}


class TestP25RecordTies(Case):
    """P25 fix round. S2: in r3a the record's final front is the result's own render (its sha256 is
    res['final_front']['sha256']), never another image the caller passes. NIT 2: an r3a record carries the kept
    pair's verdict (meta.runner.rebuild, status ok, differs or guard; 'no_pair' is dev's only), and a full episode's
    reward is valid only on status 'ok'."""

    def test_the_front_is_the_results_own(self):
        other = front_jpeg(colour=(10, 200, 10))
        oth = {'bytes': other, 'sha256': hashlib.sha256(other).hexdigest()}
        with self.pinned():
            w = self.r3a_writer()
            res, spec, task = ep('small')
            self.assertEqual(w.add(as_r3a(res), spec, task, final_front=dict(oth)), (None, 'final_front'))
            for rff in (None, {}, {'sha256': 'x'}, dict(FF, sha256=oth['sha256']), 'x'):
                r = as_r3a(res)
                r['final_front'] = rff
                self.assertEqual(w.add(r, spec, task), (None, 'final_front'), str(rff)[:40])
            rec, why = w.add(as_r3a(res), spec, task)
            self.assertIsNone(why)
            self.assertEqual(rec['meta']['runner']['final_front']['sha256'], FF['sha256'])
        self.assertEqual(w.report()['excluded'], {'final_front': 6})
        dw = self.dev_writer(root='out_dev', run_log=self.out('rl_dev.jsonl'))     # dev: not tied to a P25 render
        rec, why = dw.add(*ep('small'), final_front=dict(oth))
        self.assertIsNone(why)

    def test_r3a_needs_the_kept_pairs_verdict(self):
        want = ("r3a: meta.runner.rebuild is required, its status one of ok, differs, guard (P25's final step; "
                "NIT 2)")
        with self.pinned():
            w = self.r3a_writer()
            res, spec, task = ep('small')
            rec, why = w.add(as_r3a(res), spec, task)
            self.assertIsNone(why)
            rb = rec['meta']['runner']['rebuild']
            self.assertEqual(rb['status'], 'ok')
            for bad in (None, dict(rb, status='no_pair')):
                b = copy.deepcopy(rec)
                b['meta']['runner']['rebuild'] = bad
                self.assertEqual(RR.check_record(b, 'r3a'), want)
            for st in RR.REBUILD_STATUSES_R3A:
                b = copy.deepcopy(rec)
                b['meta']['runner']['rebuild'] = dict(rb, status=st)
                self.assertIsNone(RR.check_record(b, 'r3a'))
            for fin in (None, dict(OK_FINAL, status='no_pair')):
                r = as_r3a(res)
                r['final'] = fin
                self.assertEqual(w.add(r, spec, task), (None, 'fields'))
        self.assertEqual(set(RR.REBUILD_STATUSES) - set(RR.REBUILD_STATUSES_R3A), {'no_pair'})
        dw = self.dev_writer(root='out_dev', run_log=self.out('rl_dev.jsonl'))     # dev keeps both
        rec, why = dw.add(*ep('small'))
        self.assertIsNone(why)
        self.assertIsNone(rec['meta']['runner']['rebuild'])
        b = copy.deepcopy(rec)
        b['meta']['runner']['rebuild'] = dict(OK_FINAL, status='no_pair', same=True, rebuild_ok=True)
        self.assertIsNone(RR.check_record(b, 'dev'))

    def test_a_full_reward_is_valid_only_on_ok(self):
        with self.pinned():
            w = self.r3a_writer()
            res, spec, task = ep('full')
            rec, why = w.add(as_r3a(res), spec, task)
            self.assertIsNone(why)
            self.assertEqual(rec['task']['kind'], 'full')
            rb = rec['meta']['runner']['rebuild']
            msg = ("r3a: a full episode's reward is valid only when its rebuild status is 'ok' (a differs or guard "
                   "rebuild fails validity; NIT 2)")
            for st, valid, ok in (('ok', True, True), ('ok', False, True), ('ok', None, True),
                                  ('differs', False, True), ('guard', False, True),
                                  ('differs', True, False), ('guard', True, False), ('differs', None, False),
                                  ('guard', None, False)):
                b = copy.deepcopy(rec)
                b['meta']['runner']['rebuild'] = dict(rb, status=st)
                b['meta']['runner']['reward'] = dict(REW, valid=valid)
                with self.subTest(status=st, valid=valid):
                    self.assertEqual(RR.check_record(b, 'r3a'), None if ok else msg)
            b = copy.deepcopy(rec)                                  # no reward block: nothing to compare
            b['meta']['runner']['rebuild'] = dict(rb, status='differs')
            self.assertIsNone(RR.check_record(b, 'r3a'))
            small, why = w.add(as_r3a(ep('small')[0]), *ep('small')[1:])
            self.assertIsNone(why)
            b = copy.deepcopy(small)                                # the rule is kind 'full''s (reward_v2's)
            b['meta']['runner']['rebuild'] = dict(rb, status='differs')
            b['meta']['runner']['reward'] = dict(REW, valid=True)
            self.assertIsNone(RR.check_record(b, 'r3a'))


class TestStoreLinks(Case):
    """Fix round N3: a symlinked images/ folder or records.jsonl stops the writer, at start or later, and a link planted
    at a temporary file's name is never followed (O_EXCL | O_NOFOLLOW)."""

    def test_a_symlinked_images_folder_or_records_file(self):
        outside = self.out('outside')
        os.makedirs(outside)
        for what in ('images', 'records'):
            with self.subTest(what=what), self.pinned():
                root = self.out(f'o_{what}')
                run = os.path.join(root, 'p24-test')
                os.makedirs(run)
                if what == 'images':
                    os.symlink(outside, os.path.join(run, RR.IMAGES_DIR))
                else:
                    os.symlink(os.path.join(outside, 'r.jsonl'), os.path.join(run, RR.RECORDS_NAME))
                self.raises('a symlink is refused', lambda: FrontWriter(root, self.r3a_cfg(), mode='r3a',
                                                                            run_log=self.out(f'rl_{what}.jsonl')))
        self.assertEqual(os.listdir(outside), [])

    def test_links_planted_after_start(self):
        outside = self.out('outside')
        os.makedirs(outside)
        res, spec, task = ep('full')
        res = as_r3a(res)
        with self.pinned():
            w = self.r3a_writer()
            os.rename(w.images_dir, w.images_dir + '.real')
            os.symlink(outside, w.images_dir)
            self.raises('a symlink is refused', lambda: w.add(res, spec, task))
            os.unlink(w.images_dir)
            os.rename(w.images_dir + '.real', w.images_dir)
            target = os.path.join(outside, 'r.jsonl')
            with open(target, 'w') as f:
                f.write('keep\n')
            os.symlink(target, w.records_path)
            self.raises('a symlink is refused', lambda: w.add(res, spec, task))
            os.unlink(w.records_path)
            self.assertIsNone(w.add(res, spec, task)[1])
        with open(target) as f:
            self.assertEqual(f.read(), 'keep\n')
        self.assertEqual(sorted(os.listdir(outside)), ['r.jsonl'])
        self.assertEqual(len(self.lines(w)), 1)

    def test_a_link_at_a_temporary_name_is_not_followed(self):
        res, spec, task = ep('full')
        res = as_r3a(res)
        h = RR.image_items({'turns': RR.turns_of(res)[0]})[0][0]
        victim = self.out('victim.txt')
        with open(victim, 'w') as f:
            f.write('untouched')
        with self.pinned():
            w = self.r3a_writer()
            tmp = os.path.join(w.images_dir, f'{h}.jpg.tmp{os.getpid()}')
            os.symlink(victim, tmp)
            self.raises('cannot create it', lambda: w.add(res, spec, task))
            os.unlink(tmp)
            rtmp = f'{w.report_path}.tmp{os.getpid()}'
            os.symlink(victim, rtmp)
            self.raises('cannot create it', lambda: w.add(dict(res, error='x'), spec, task))    # the report's tmp
            os.unlink(rtmp)
        with open(victim) as f:
            self.assertEqual(f.read(), 'untouched')
        self.assertFalse(os.path.exists(os.path.join(w.images_dir, f'{h}.jpg')))
        self.assertEqual(self.lines(w), [])


# ------------------------------------------------------------------------------------------------ B9 R-2
class TestQuarantine(Case):
    def rec(self, **kw):
        r = {'provenance': {'model': 'm', 'run_id': 'r2-run', 'seed': 1, 'world': 'real',
                            'licence_tag': PINS.R2_LICENCE_TAG},
             'meta': {'person_id': 'p', 'library': 'identity_v22'}}
        for k, v in kw.items():
            r[k] = dict(r[k], **v)
        return r

    def test_each_marker_refuses(self):
        rows = [{'run_id': 'r3a-run', 'mode': 'r3a'}, {'run_id': 'r2-run', 'mode': 'r2'}]
        self.assertIsNone(PINS.quarantine_problem(self.rec(), rows, r3a_tag=TAG))
        cases = {'tag': self.rec(provenance={'licence_tag': TAG}),
                 'run': self.rec(meta={'run': 'r3a'}),
                 'run_deep': self.rec(meta={'face': {'run': 'r3a'}}),
                 'library': self.rec(meta={'library': 'identity_v21'}),
                 'library_version': self.rec(meta={'library': 'identity_v21_s075'}),
                 'library_deep': self.rec(meta={'face': {'library': 'identity_v21'}}),
                 'run_log': self.rec(provenance={'run_id': 'r3a-run'})}
        for name, r in cases.items():
            self.assertIsNotNone(PINS.quarantine_problem(r, rows, r3a_tag=TAG), name)
        other = 'R3a tag of another PREREG'                              # an unpinned tag matches nothing
        self.assertIsNone(PINS.quarantine_problem(self.rec(provenance={'licence_tag': other}), rows))
        with mock.patch.object(PINS, 'LICENCE_TAG_R3A', other):
            self.assertIsNotNone(PINS.quarantine_problem(self.rec(provenance={'licence_tag': other}), rows))
        # P24c: r3a_markers' ruled tag is a marker whatever the pin (unpinned, or pinned to another tag)
        with mock.patch.object(PINS, 'LICENCE_TAG_R3A', None):
            self.assertIsNotNone(PINS.quarantine_problem(self.rec(provenance={'licence_tag': M.LICENCE_TAG}), rows))
        self.assertIsNotNone(PINS.quarantine_problem(self.rec(provenance={'licence_tag': M.LICENCE_TAG}), rows,
                                                     r3a_tag=other))
        self.assertIsNotNone(PINS.quarantine_problem('x'))

    def test_an_r3a_record_carries_every_marker(self):
        """Each of the four markers on its own (the other three stripped) refuses a written r3a record."""
        with self.pinned():
            w = self.r3a_writer()
            r = as_r3a(ep('small')[0])
            r['meta'].pop('run')                                         # the writer sets meta.run itself
            rec, why = w.add(r, *ep('small')[1:])
            self.assertIsNone(why)
            rows = PINS.run_log_rows(self.run_log())

            def only(keep):
                r = copy.deepcopy(rec)
                if keep != 'tag':
                    r['provenance']['licence_tag'] = PINS.R2_LICENCE_TAG
                r['meta'] = {k: v for k, v in r['meta'].items() if k not in ('run', 'library') or k == keep}
                return r, (rows if keep == 'rows' else [])
            self.assertIsNone(PINS.quarantine_problem(*only(None)))          # all four stripped: no marker left
            for keep in ('tag', 'run', 'library', 'rows'):
                self.assertIsNotNone(PINS.quarantine_problem(*only(keep)), keep)
        self.assertEqual((rec['meta']['run'], rec['meta']['library']), ('r3a', 'identity_v21'))

    def test_too_deep_counts_as_found(self):
        """Fix round S3: r3a_pins._has's depth rule on its own (inside export_file the exporter's has_stamp depth rule
        fires first and masks it): a meta nested past MAX_DEPTH counts as holding the marker."""
        def nest(n, leaf):
            o = leaf
            for _ in range(n):
                o = {'x': o}
            return o
        is_r3a = (lambda v: v == 'r3a')
        self.assertTrue(PINS._has(nest(3, {'run': 'r3a'}), 'run', is_r3a))
        self.assertFalse(PINS._has(nest(3, {'run': 'r2'}), 'run', is_r3a))
        self.assertFalse(PINS._has(nest(PINS.MAX_DEPTH - 1, {'run': 'r2'}), 'run', is_r3a))   # values at depth 64
        self.assertTrue(PINS._has(nest(PINS.MAX_DEPTH, {'run': 'r2'}), 'run', is_r3a))        # at 65: too deep, found
        self.assertTrue(PINS._has([nest(PINS.MAX_DEPTH + 1, {})], 'library', lambda v: False))
        self.assertIsNotNone(PINS.quarantine_problem(self.rec(meta={'deep': nest(PINS.MAX_DEPTH + 2, {})})))

    def test_file_problem_and_the_run_log(self):
        p = self.out('f.jsonl')
        with open(p, 'w') as f:
            f.write(json.dumps(self.rec()) + '\n' + json.dumps(self.rec(provenance={'run_id': 'r3a-run'})) + '\n')
        log = self.out('rl.jsonl')
        with open(log, 'w') as f:
            f.write(json.dumps({'run_id': 'r3a-run', 'mode': 'r3a', 'out_root': '/x'}) + '\nnot json\n')
        with mock.patch.dict(os.environ, {PINS.RUN_LOG_ENV: log}):
            self.assertEqual(PINS.file_problem(p), "record 2: R-2: the run_id is an R3a run's (its run-log row has "
                                                   "mode 'r3a')")
        with mock.patch.dict(os.environ, {PINS.RUN_LOG_ENV: ''}):
            self.assertIsNone(PINS.file_problem(p))
            self.assertIsNotNone(PINS.file_problem(p, log))
            self.assertIsNotNone(PINS.file_problem(p, {'r3a-run': {'mode': 'r3a'}}))
            self.assertIsNotNone(PINS.file_problem(self.out('missing.jsonl')))

    def test_pin_problems(self):
        good = dict(R3A)
        self.assertEqual(PINS.pin_problems(good), [])
        for over, why in ((dict(LICENCE_TAG_R3A='test'), 'may not be'),
                          (dict(LICENCE_TAG_R3A=PINS.R2_LICENCE_TAG), 'may not be'),
                          (dict(LICENCE_TAG_R3A=' x'), 'outer spaces'), (dict(LICENCE_TAG_R3A=''), 'non-empty'),
                          (dict(PREREG_R3A_SHA256='x'), 'PREREG_R3A_SHA256 is not'),
                          (dict(SYSTEM_PINS_R3A={}), 'SYSTEM_PINS_R3A'),
                          (dict(SYSTEM_PINS_R3A={'a.txt': 'nothex'}), 'SYSTEM_PINS_R3A'),
                          (dict(K_TABLE_R3A_SHA256='x'), 'K_TABLE')):
            probs = PINS.pin_problems(dict(good, **over))
            self.assertTrue(any(why in p for p in probs), (over, probs))
        self.assertEqual(PINS.pins(good)['LICENCE_TAG_R3A'], TAG)


# ------------------------------------------------------------------------------------------------ B10 report
class TestReport(Case):
    def test_counts_and_the_infra_rate(self):
        with self.pinned():
            w = self.r3a_writer()
            res, spec, task = ep('small')
            r = as_r3a(res)
            r['recovered_faults'] = {'n': 2, 'kinds': {'gpu_oom': 2}}
            self.assertIsNone(w.add(r, spec, task)[1])
            self.assertEqual(w.add(dict(as_r3a(res), error='infra: x'), spec, task), (None, 'infra'))
            self.assertEqual(w.add(dict(as_r3a(res), error='x'), spec, task), (None, 'error'))
            self.assertEqual(w.add(dict(as_r3a(res), invalid=True), spec, task), (None, 'invalid'))
        rep = w.report()
        with open(w.report_path) as f:
            self.assertEqual(json.load(f), rep)
        self.assertEqual((rep['episodes'], rep['written'], rep['infra'], rep['infra_rate']), (4, 1, 1, 0.25))
        self.assertEqual(rep['excluded'], {'infra': 1, 'error': 1, 'invalid': 1})
        self.assertEqual((rep['recovered_retries'], rep['recovered_kinds']), (2, {'gpu_oom': 2}))
        self.assertTrue(rep['local_only'])


class TestCheckRecord(Case):
    def test_the_read_side_rules(self):
        with self.pinned():
            rec, _ = self.r3a_writer().add(as_r3a(ep('instructed')[0]), *ep('instructed')[1:])
            self.assertIsNone(RR.check_record(rec, 'r3a'))
            for f, why in ((lambda r: r.pop('meta'), 'exactly'), (lambda r: r['provenance'].update(x=1), 'exactly'),
                           (lambda r: r['undo_evidence'][0].update(kind='state'), 'only'),
                           (lambda r: r['meta'].update(scene={}), 'private key'),
                           (lambda r: r['provenance'].update(licence_tag='test'), 'licence'),
                           (lambda r: r['provenance'].update(world='sim2'), 'real'),
                           (lambda r: r['meta'].update(run='r2'), 'meta.run'),
                           (lambda r: r['meta'].update(library='identity_v22'), 'identity_v21'),     # S2
                           (lambda r: r['meta'].update(face_error_mm_privileged=0.4), 'allowlist'),  # S5
                           (lambda r: r['meta'].update(k='3'), 'meta.k'),
                           (lambda r: r['meta'].update(not_for_training='x'), 'allowlist'),          # r3a: no stamp
                           (lambda r: r['meta'].pop('runner'), "'runner' block")):
                bad = copy.deepcopy(rec)
                f(bad)
                self.assertIn(why, RR.check_record(bad, 'r3a') or '', why)
        with self.pinned(PREREG_R3A_SHA256=None):
            self.assertIn('pins', RR.check_record(rec, 'r3a'))        # unpinned module: refused
        self.assertIn('test tag', RR.check_record(rec, 'dev'))
        dev, why = self.dev_writer(root='out_dev', run_log=self.out('rl_dev.jsonl')).add(*ep('small'))
        self.assertIsNone(why)
        self.assertIsNone(RR.check_record(dev, 'dev'))                # dev: the stamp is the writer's own key
        bad = copy.deepcopy(dev)
        bad['meta']['target_mm'] = 1.0
        self.assertIn('allowlist', RR.check_record(bad, 'dev'))


if __name__ == '__main__':
    try:
        unittest.main(verbosity=2)
    finally:
        T.cleanup()
