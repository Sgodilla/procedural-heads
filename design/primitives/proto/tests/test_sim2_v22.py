"""AW13: Sim2 refuses v22 faces, refusal only (R2_RULINGS 2026-11-14, AW13 rulings Q1-Q6, 15 Nov 15:00;
PREREG_anthro_v22 SV7 and its AW13 row; R2_RULINGS C7). Sim2 models the identity_v21 library and no other.

  Helper       make_example.sim2_check_library, the one check: identity_v21 passes; every other version (each _v22
               one, v1, v2, unknown strings, non-strings, str subclasses) raises Sim2VersionError (a ValueError) that
               names the caller, the version, the known set, the reason and the rulings.
  WorldBuild   Sim2(library=...) and sim2_post_e7(library=...): the library is checked first, before any draw and
               before the rules; identity_v21 (the default) builds the same world, byte for byte; nothing is stored.
  ApiPin       SIM2_API_PIN, over the canonical parsed form of Sim2's world values from api.json (the 13 pool boxes,
               SIM2_ADJ, SIM2_FIT_ARGS: Q3's list, R2_RULINGS 16:09; and the fit ranges and adjust delta ranges a
               session is clamped by, 18:13 ruling 2, which are the server's own), holds on this api.json. Changed
               copies of those values (in memory), and a moved pool box, a fit range or an adjust delta range edited
               in a temp copy of the prototype's api.json (a child process), make every Sim2 world refuse, a subclass's
               too; the import, the cheat sheets and the tool lists still load. The refusal texts follow api.json but
               are outside the pin: edited alone, in memory or in a temp copy's api.json, they build the same world.
               api.json itself is never edited.
  FaceReaders  sim2_face, Sim2.face_error and Sim2(look=...): a string 'library' or 'version' must be identity_v21; a
               dict that carries neither must be Sim2's own (a snapshot, a draw_look look), else it is refused;
               documents and Sim2's own snapshots read exactly as before.
  AgentCalls   whole agent sessions on Sim2 never reach the check: no Sim2VersionError inside an agent call.
  TaskBuild    r2/drive.py's task_world, episode_world, dry_world and full_example (R2_RULINGS 18:13 ruling 1), in a
               fresh child that loads r2/ in dev mode on this tree: the task is checked first. Its own keys and its
               target's must be on the allow-lists (the keys today's builders write, which the child re-measures), or
               'library' or 'version' holding exactly identity_v21; any other key is refused (the review's probe keys,
               schema_version until it is allow-listed). At any depth (start[0].args, lists, dicts in lists), a key
               whose words (snake_case and camelCase split) name a library, version, person, face, identity, subject,
               head or state is refused, except exactly 'library' or 'version' holding identity_v21 (18:13 ruling 3).
               No library, or identity_v21, builds the same world; a tripped pin stops every builder's E7World; inputs
               whose make_example has no check (E7's) refuse any task that needs a judgement.
  SourceScan   every call of E7World(, Sim2( or sim2_post_e7( in r2/ sits in a function whose body first calls
               sim2_task_check (or dry_world) on one of its parameters (18:13 ruling 1).
               TaskBuild and SourceScan are skipped where the tree has no r2/ (mutate.py's prototype copies).

Synthetic faces only (ids syn_*); no MetaHuman data. Each test writes only under its own temp folder, which setUp
checks: session folders, a child's files, the prototype copy. No unittest subTest (run_tests.py records no row for a
failed subtest; see Base.case), and a refusal where Sim2 must accept fails as an assertion (Base.accepted). Run with
the suite's interpreter:
    run_tests.py -k test_sim2_v22
"""
import ast
import contextlib
import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

from common import HERE, PROTO, Local, S

import make_example as ME

R2 = os.path.join(HERE, 'r2')
_ROOT = os.path.dirname(os.path.dirname(HERE))            # the repository root (testneeds.py)
if _ROOT not in sys.path:
    sys.path.append(_ROOT)
from testneeds import needs_lfm3  # noqa: E402
KNOWN = 'identity_v21'
V22 = ('identity_v22', 'e2_face_edit_v22', 'anything_v22', 'identity_v21_v22')
OTHER = ('identity_v1', 'identity_v2', 'v1', 'v2', 'identity_v3', 'e2_face_edit_v21', 'e2_face_edit_v2', 'IDENTITY_V21',
         'identity_v21 ', '', 'identity_V22')


class StrSub(str):
    pass


NON_STR = (None, 21, 2.1, True, b'identity_v21', ['identity_v21'], {'library': 'identity_v21'}, StrSub(KNOWN))
REFUSED = V22 + OTHER + NON_STR
JSON_REFUSED = V22 + OTHER + (None, 21, 2.1, True, ['identity_v21'], {'library': 'identity_v21'})
CITES = ("Sim2 models only ('identity_v21',)", 'AW13: Sim2 refuses v22, refusal only',
         'R2_RULINGS 2026-11-14, AW13 rulings Q1-Q6, 15 Nov 15:00', 'PREREG_anthro_v22 SV7: Sim2 fails closed',
         'R2_RULINGS C7: Sim2 serves only dry runs and R1 pre-checks')
NO_VERSION = ('a face, person or state record with no version string (Sim2 reads only its own documents, their '
              'snapshots and draw_look looks)')
CHILD_ENV_DROP = ('R2_INPUTS', 'R2_INPUTS_PIN', 'R2_INPUTS_MODE', 'E7_INPUTS', 'PROTO_DIR', 'CHARGEN_BOX',
                  'CHARGEN_ONE_EPISODE', 'CHARGEN_BOX_LOCK')
COPY_FILES = ('dsl.py', 'api.json', 'make_example.py', 'cheatsheet.txt', 'cheatsheet_xml.txt', 'skills.md')


WRITE_HOOK = r'''
import os as _os, sys as _sys
WROTE = []
_W = _os.O_WRONLY | _os.O_RDWR | _os.O_CREAT | _os.O_APPEND | _os.O_TRUNC


def _hook(ev, args):
    if ev == 'open' and isinstance(args[0], str) and (any(c in (args[1] or '') for c in 'wax+') or
                                                      (isinstance(args[2], int) and args[2] & _W)):
        WROTE.append(args[0])
    elif ev in ('os.mkdir', 'os.rename', 'os.replace', 'os.remove', 'os.rmdir', 'os.symlink', 'os.link',
                'os.truncate', 'os.chmod', 'os.utime', 'shutil.rmtree', 'shutil.copyfile', 'shutil.copytree',
                'shutil.move', 'tempfile.mkdtemp', 'tempfile.mkstemp') and isinstance(args[0], str):
        WROTE.append(args[0])


_sys.addaudithook(_hook)
'''


def reason(v):
    if type(v) is str:
        return 'a v22 version (it ends in _v22)' if v.endswith('_v22') else 'a version Sim2 does not model'
    return f'not a version string (a {type(v).__name__})'


def syn_face(fid, version=None, **blocks):
    """A synthetic library-face record (no MetaHuman data): an id, patch weights over syn presets, extra blocks."""
    d = {'id': fid, 'patch_weights': {g: {f'syn{j:02d}': 1.0 / 3 for j in (1, 5, 9)} for g in ('scalp', 'eyes')},
         **blocks}
    if version is not None:
        d['version'] = version
    return d


def fp(w):
    """A world's fingerprint: every attribute, its fit arguments, references and record metadata, canonical JSON."""
    return json.dumps({'vars': vars(w), 'fit_args': w.fit_args(), 'refs': w.refs(), 'meta': w.record_meta()},
                      sort_keys=True, default=repr)


def ok(r):
    if 'error' in r:
        raise AssertionError(r['error'])
    return r['ok']


def pin_why(sha):
    return (f"api.json's Sim2 world values (the 13 pool boxes, SIM2_ADJ, SIM2_FIT_ARGS, the fit ranges and the adjust "
            f'delta ranges) have sha256 {sha}, not the identity_v21 pin SIM2_API_PIN {ME.SIM2_API_PIN}: Sim2 is not '
            'ported to them (AW13 Q3: a ruling ports, freezes or retires it)')


def changed_ranges():
    """[(module global, a changed copy)]: a fit range moved (the review's probe: jaw_width_mm [130, 150]) and an
    adjust delta range halved (nose_length +-5 mm), each of which changes a Sim2 session (probe_api_edits)."""
    return [('SIM2_FIT_RANGES', dict(ME.SIM2_FIT_RANGES, jaw_width_mm=[130.0, 150.0])),
            ('SIM2_ADJ_RANGES', dict(ME.SIM2_ADJ_RANGES, nose_length=[-5.0, 5.0]))]


def world_sha(w):
    """sha256 of fp(w), comparable across processes."""
    return hashlib.sha256(fp(w).encode()).hexdigest()


def child_env(tmp):
    env = {k: v for k, v in os.environ.items() if k not in CHILD_ENV_DROP}
    env.update(CHARGEN_LAPTOP='1', CHARGEN_SESSION_BASE=os.path.join(tmp, 'sess'), TMPDIR=tmp)
    return env


class Base(unittest.TestCase):
    """A temp folder per test; the session folders go under it ($CHARGEN_SESSION_BASE patched for the test)."""

    def setUp(self):
        self.tmp = os.path.realpath(tempfile.mkdtemp(prefix='aw13-'))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.sess = os.path.join(self.tmp, 'sess')
        patch = mock.patch.dict(os.environ, {'CHARGEN_SESSION_BASE': self.sess})
        patch.start()
        self.addCleanup(patch.stop)
        for p in self.paths():
            self.assertTrue(self.under(p), f'{p} is outside the test folder {self.tmp}')

    def paths(self):
        return [self.sess, os.environ['CHARGEN_SESSION_BASE']]

    def under(self, p):
        p = os.path.realpath(p)
        return p == self.tmp or p.startswith(self.tmp + os.sep)

    def server(self, **kw):
        srv = S.Server(self.world(**kw), budget=400)
        self.addCleanup(srv.close)
        return srv

    def assert_wrote_under(self, srv):
        self.assertTrue(srv.root is None or self.under(srv.root), srv.root)

    def assertRefusal(self, msg, what, version, why):
        self.assertTrue(msg.startswith(f'{what}: library version {version!r} refused: {why}. '), msg)
        for c in CITES:
            self.assertIn(c, msg)

    def refused(self, fn, what, version, why):
        """fn() must raise Sim2VersionError itself (another exception, or none, fails the test), with the
        message assertRefusal expects. Returns the message."""
        try:
            fn()
        except Exception as e:      # noqa: BLE001  (judged below, so a wrong one fails as an assertion)
            err = e
        else:
            self.fail(f'{what}: nothing raised for {version!r}')
        self.assertIs(type(err), ME.Sim2VersionError, f'{what}: {type(err).__name__}: {err}')
        self.assertRefusal(str(err), what, version, why)
        return str(err)

    def accepted(self, fn, what):
        """fn() must not refuse: a Sim2VersionError fails the test as an assertion (any other exception stays an
        error). Returns fn()'s value."""
        try:
            return fn()
        except ME.Sim2VersionError as e:
            self.fail(f'{what}: refused where Sim2 must accept: {e}')

    def world(self, make=None, **kw):
        """make(**kw) (default ME.Sim2), which must build: a refusal fails the test as an assertion."""
        make = make or ME.Sim2
        return self.accepted(lambda: make(**kw), f'{make.__name__}(**{kw!r})')

    @contextlib.contextmanager
    def case(self, **label):
        """One labelled case of a looped test. Not unittest's subTest: run_tests.py's Result has no addSubTest, so
        a failed subtest leaves no row, and --json and the exit status read clean. Here the first failing case fails
        the whole test, with its label added to the exception as a note."""
        try:
            yield
        except Exception as e:
            e.add_note(f'case: {label!r}')
            raise


class Helper(Base):
    def test_known_set(self):
        self.assertEqual(ME.SIM2_LIBRARIES, ('identity_v21',))
        self.assertEqual(ME.SIM2_LIBRARY, KNOWN)
        self.assertIsNone(ME.sim2_check_library(KNOWN, 'test'))

    def test_error_is_a_value_error(self):
        self.assertTrue(issubclass(ME.Sim2VersionError, ValueError))
        self.assertEqual(ME.Sim2VersionError.__module__, ME.__name__)

    def test_every_other_version_is_refused_by_name(self):
        for v in REFUSED:
            with self.case(v=v):
                self.refused(lambda: ME.sim2_check_library(v, 'caller X'), 'caller X', v, reason(v))

    def test_a_reason_refuses_even_the_known_version(self):
        self.refused(lambda: ME.sim2_check_library(KNOWN, 'caller Y', why='a test reason'), 'caller Y', KNOWN,
                     'a test reason')


class WorldBuild(Base):
    KWS = (dict(seed=5), dict(seed=12, age='old', light='window'), dict(seed=4, rules='v3.4'),
           dict(seed=3, form='pair'), dict(seed=4, age='middle', look=ME.Sim2.draw_look(99)))

    def test_library_refused(self):
        for v in REFUSED:
            with self.case(v=v):
                self.refused(lambda: ME.Sim2(seed=5, library=v), 'Sim2(library=...)', v, reason(v))
                self.refused(lambda: ME.sim2_post_e7(seed=5, library=v), 'Sim2(library=...)', v, reason(v))

    def test_library_first_before_any_draw_and_the_rules(self):
        drew = mock.Mock(side_effect=AssertionError('Sim2 drew before its library check'))
        with mock.patch.object(ME, 'random', types.SimpleNamespace(Random=drew)):
            for v in ('identity_v22', 'identity_v1', None):
                self.refused(lambda: ME.Sim2(seed=5, library=v), 'Sim2(library=...)', v, reason(v))
            with self.assertRaisesRegex(AssertionError, 'drew before'):      # the control: a known library draws
                ME.Sim2(seed=5, library=KNOWN)
        self.assertEqual(drew.call_count, 1)
        self.refused(lambda: ME.Sim2(rules='v9.9', library='identity_v22'), 'Sim2(library=...)', 'identity_v22',
                     reason('identity_v22'))
        self.refused(lambda: ME.Sim2(look=syn_face('syn_9101', 'identity_v22'), library='identity_v1'),
                     'Sim2(library=...)', 'identity_v1', reason('identity_v1'))
        with self.assertRaisesRegex(ValueError, 'Sim2 rules are one of'):
            ME.Sim2(rules='v9.9', library=KNOWN)

    def test_known_library_builds_the_same_world(self):
        for kw in self.KWS:
            with self.case(kw=kw):
                a, b = self.world(**kw), self.world(library=KNOWN, **kw)
                self.assertEqual(fp(a), fp(b))
                self.assertNotIn('library', vars(a))
        self.assertEqual(fp(self.world()), fp(self.world(library=KNOWN)))
        self.assertEqual(fp(self.world(ME.sim2_post_e7, seed=5, library=KNOWN)),
                         fp(self.world(ME.sim2_post_e7, seed=5)))
        self.assertEqual(fp(self.world(ME.sim2_post_e7, seed=5)), fp(self.world(seed=5, rules=ME.SIM2_RULES_POST_E7)))

    def test_a_subclass_is_named(self):
        class SubWorld(ME.Sim2):
            pass
        self.refused(lambda: SubWorld(seed=1, library='identity_v22'), 'SubWorld(library=...)', 'identity_v22',
                     reason('identity_v22'))
        self.assertEqual(fp(self.world(SubWorld, seed=1)), fp(self.world(SubWorld, seed=1, library=KNOWN)))

    def test_the_pin_trips_on_a_subclass(self):
        """R2_RULINGS 18:13 ruling 4 (SHOULD-3): a subclass (r2's E7World is one; TaskBuild trips it there) checks the
        pin too, with its own name."""
        class SubWorld(ME.Sim2):
            pass
        base = fp(self.world(SubWorld, seed=1))
        boxes = copy.deepcopy(ME.SIM2_POOL_BOXES)
        boxes['jaw_width'] = [125.0, 141.0]
        for name, val in changed_ranges() + [('SIM2_POOL_BOXES', boxes)]:
            with self.case(name=name), mock.patch.object(ME, name, val):
                sha = ME.sim2_api_sha(ME.sim2_api_form())
                self.assertNotEqual(sha, ME.SIM2_API_PIN)
                self.refused(lambda: SubWorld(seed=1), 'SubWorld()', KNOWN, pin_why(sha))
                self.refused(lambda: SubWorld(seed=1, library=KNOWN), 'SubWorld()', KNOWN, pin_why(sha))
        self.assertEqual(fp(self.world(SubWorld, seed=1)), base)


IMPORT_CHILD = WRITE_HOOK + r'''
import hashlib, json, os, sys
root = sys.argv[1]
sys.path.insert(0, root)
import make_example as ME
assert os.path.dirname(os.path.realpath(ME.__file__)) == os.path.realpath(root), ME.__file__
out = {'cheat': len(ME.CHEAT), 'cheat_xml': len(ME.CHEAT_XML), 'tools': len(ME.TOOLS_REPL),
       'prims': len(ME.PRIM_TOOLS), 'jaw': list(ME.SIM2_POOL['jaw_width']), 'sha': ME.sim2_api_sha(ME.sim2_api_form()),
       'pin': ME.SIM2_API_PIN, 'texts': [ME.SIM2_NOT_BUILT, ME.SIM2_MIX_REFUSED],
       'jaw_range': ME.SIM2_FIT_RANGES.get('jaw_width_mm'), 'nose_range': ME.SIM2_ADJ_RANGES.get('nose_length')}
for name, make in (('Sim2', lambda: ME.Sim2(seed=5)), ('sim2_post_e7', lambda: ME.sim2_post_e7(seed=5))):
    try:
        w = make()
        out[name] = ['built', hashlib.sha256(json.dumps({'vars': vars(w), 'fit_args': w.fit_args(), 'refs': w.refs(),
                     'meta': w.record_meta()}, sort_keys=True, default=repr).encode()).hexdigest()]
    except Exception as e:
        out[name] = [type(e).__name__, isinstance(e, ValueError), str(e)]
out['wrote'] = sorted(set(WROTE))
print(json.dumps(out))
'''


class ApiPin(Base):
    def test_the_pin_holds_on_this_api_json(self):
        form = ME.sim2_api_form()
        self.assertEqual(ME.sim2_api_sha(form), ME.SIM2_API_PIN)
        self.assertIsNone(ME.sim2_check_api('test'))
        canon = json.dumps(form, sort_keys=True, separators=(',', ':'))
        self.assertEqual(hashlib.sha256(canon.encode()).hexdigest(), ME.SIM2_API_PIN)
        # Q3's list (16:09: no texts) and the ranges (18:13 ruling 2)
        self.assertEqual(sorted(form), ['adjust', 'adjust_ranges', 'fit_args', 'fit_ranges', 'pool_boxes'])
        self.assertEqual(ME.SIM2_API_PIN, '1caabfb10ddfa87d581df9af8cd3585cf0d7b03ce5407812b39ca8c6912c5bdc')
        self.assertEqual({k: len(v) for k, v in form.items()},
                         {'pool_boxes': 13, 'adjust': 36, 'fit_args': 26, 'fit_ranges': 26, 'adjust_ranges': 36})
        self.assertEqual(sorted(form['pool_boxes']), sorted(ME.SIM2_OBS))
        self.assertEqual(ME._sim2_pool(form['pool_boxes']), ME.SIM2_POOL)       # the pool comes from the pinned boxes
        self.assertEqual(ME._sim2_pool(), ME.SIM2_POOL)
        self.assertEqual((form['adjust'], form['fit_args']), (ME.SIM2_ADJ, ME.SIM2_FIT_ARGS))
        self.assertEqual((form['fit_ranges'], form['adjust_ranges']), (ME.SIM2_FIT_RANGES, ME.SIM2_ADJ_RANGES))
        self.assertEqual(list(form['fit_ranges']), ME.SIM2_FIT_ARGS)
        self.assertEqual(list(form['adjust_ranges']), ME.SIM2_ADJ)
        form['pool_boxes']['jaw_width'][0] = 0.0
        form['adjust'].append('x')
        form['fit_ranges']['jaw_width_mm'][0] = 0.0
        form['adjust_ranges']['nose_length'][1] = 0.0
        self.assertEqual(ME.sim2_api_sha(ME.sim2_api_form()), ME.SIM2_API_PIN)     # a new dict on every call

    def test_the_pinned_ranges_are_the_ones_the_server_clamps_by(self):
        """The fit ranges and the adjust delta ranges in the pin are the prototype server's own (S.LANG, which
        dsl.check_value and the summed-edit clamp read), each [lo, hi] with lo < hi, as api.json gives them."""
        self.assertEqual(ME.SIM2_FIT_RANGES,
                         {a: S.LANG.prims['face.fit_measured'][a]['range'] for a in ME.SIM2_FIT_ARGS})
        self.assertEqual(ME.SIM2_ADJ_RANGES, {f: S.LANG.prims[f'face.adjust_{f}']['delta_mm']['range']
                                              for f in ME.SIM2_ADJ})
        for r in list(ME.SIM2_FIT_RANGES.values()) + list(ME.SIM2_ADJ_RANGES.values()):
            self.assertTrue(isinstance(r, list) and len(r) == 2 and r[0] < r[1], r)
        self.assertEqual(ME.SIM2_FIT_RANGES['jaw_width_mm'], [127.65, 152.78])     # the review's probe values
        self.assertEqual(ME.SIM2_ADJ_RANGES['nose_length'], [-18.56, 18.56])

    def changed_forms(self):
        f = ME.sim2_api_form()
        out = []

        def ch(label, fn):
            g = copy.deepcopy(f)
            fn(g)
            out.append((label, g))
        ch('a pool box moved', lambda g: g['pool_boxes']['jaw_width'].__setitem__(0, 125.0))
        ch('a pool box dropped', lambda g: g['pool_boxes'].pop('iris_spacing'))
        ch('a 14th pool box', lambda g: g['pool_boxes'].__setitem__('mouth_width', [44.0, 58.0]))
        ch('an adjust name added', lambda g: g['adjust'].append('cheek_volume'))
        ch('an adjust name dropped', lambda g: g['adjust'].pop())
        ch('a fit argument renamed', lambda g: g['fit_args'].__setitem__(0, g['fit_args'][0] + '_v22'))
        ch('a fit argument dropped', lambda g: g['fit_args'].pop())
        ch('a fit range moved', lambda g: g['fit_ranges'].__setitem__('jaw_width_mm', [130.0, 150.0]))
        ch('a fit SE range moved', lambda g: g['fit_ranges']['jaw_width_se_mm'].__setitem__(1, 5.0))
        ch('a fit range dropped', lambda g: g['fit_ranges'].pop('iris_spacing_mm'))
        ch('an adjust delta range halved', lambda g: g['adjust_ranges'].__setitem__('nose_length', [-9.28, 9.28]))
        ch('an adjust delta range one-sided', lambda g: g['adjust_ranges']['nose_length'].__setitem__(0, 0.0))
        ch('an adjust delta range dropped', lambda g: g['adjust_ranges'].pop('nose_length'))
        return out

    def test_a_changed_copy_of_the_parsed_values_is_refused(self):
        before = ME.sim2_api_form()
        for label, g in self.changed_forms():
            with self.case(change=label):
                sha = ME.sim2_api_sha(g)
                self.assertNotEqual(sha, ME.SIM2_API_PIN)
                msg = self.refused(lambda: ME.sim2_check_api('Sim2()', g), 'Sim2()', KNOWN, pin_why(sha))
                self.assertIn(sha, msg)
        self.assertEqual(ME.sim2_api_form(), before)
        self.assertIsNone(self.accepted(lambda: ME.sim2_check_api('Sim2()', before), 'sim2_check_api(this form)'))

    def test_every_world_refuses_while_the_parsed_values_differ(self):
        boxes = copy.deepcopy(ME.SIM2_POOL_BOXES)
        boxes['jaw_width'] = [125.0, 141.0]
        for name, val in [('SIM2_POOL_BOXES', boxes), ('SIM2_ADJ', ME.SIM2_ADJ + ['cheek_volume']),
                          ('SIM2_FIT_ARGS', ME.SIM2_FIT_ARGS[:-1])] + changed_ranges():
            with self.case(name=name), mock.patch.object(ME, name, val):
                sha = ME.sim2_api_sha(ME.sim2_api_form())
                self.assertNotEqual(sha, ME.SIM2_API_PIN)
                for make in (lambda: ME.Sim2(seed=5), lambda: ME.sim2_post_e7(seed=5),
                             lambda: ME.Sim2(seed=5, library=KNOWN)):
                    self.refused(make, 'Sim2()', KNOWN, pin_why(sha))
        self.assertEqual(fp(self.world(seed=5)), fp(self.world(seed=5, library=KNOWN)))      # the module is as it was

    def test_the_refusal_texts_are_outside_the_pin(self):
        """R2_RULINGS 16:09: the pin guards Sim2's world, not its message text. With a refusal text edited alone (as
        an api.json note edit would), the pin holds and Sim2 builds the same world."""
        base = fp(self.world(seed=5))
        for name in ('SIM2_NOT_BUILT', 'SIM2_MIX_REFUSED'):
            with self.case(name=name), mock.patch.object(ME, name, getattr(ME, name) + ' (edited)'):
                self.assertNotIn(getattr(ME, name), json.dumps(ME.sim2_api_form()))
                self.assertEqual(ME.sim2_api_sha(ME.sim2_api_form()), ME.SIM2_API_PIN)
                self.assertIsNone(self.accepted(lambda: ME.sim2_check_api('Sim2()'), 'sim2_check_api'))
                self.assertEqual(fp(self.world(seed=5)), base)
                self.assertEqual(fp(self.world(ME.sim2_post_e7, seed=5)), fp(self.world(seed=5, rules='v3.4')))

    def test_a_rederived_api_json_trips_the_pin(self):
        """api.json's jaw_width box moved in a copy of the parsed api.json (in memory), parsed as at import."""
        api = copy.deepcopy(ME.API)
        n = 0
        for p in api['primitives']:
            for a in p['args'] if p['name'] == 'face.fit_measured' else ():
                if a['name'] == 'jaw_width_mm':
                    a['note'], k = re.subn(r'pool p1-p99 \[[-0-9.]+, [-0-9.]+\]', 'pool p1-p99 [125.0, 141.0]',
                                           a['note'])
                    n += k
        self.assertEqual(n, 1)
        with mock.patch.object(ME, 'API', api):
            boxes = ME._sim2_pool_boxes()
        self.assertEqual(boxes['jaw_width'], [125.0, 141.0])
        self.assertEqual(ME._sim2_pool(boxes)['jaw_width'], (133.0, 16.0 / (2 * 2.3263)))
        form = dict(ME.sim2_api_form(), pool_boxes=boxes)
        self.refused(lambda: ME.sim2_check_api('Sim2()', form), 'Sim2()', KNOWN, pin_why(ME.sim2_api_sha(form)))

    def api_md5(self):
        with open(os.path.join(HERE, 'api.json'), 'rb') as f:
            return hashlib.md5(f.read()).hexdigest()

    def copy_child(self, label, edit=None):
        """A temp copy of the prototype (proto/ and the files mutate.py copies) under the test folder, its api.json
        changed by edit(api), which returns its count of changes (no edit: the control); a fresh child imports the
        copy (IMPORT_CHILD) and its report is returned. This tree's api.json is only read."""
        root = os.path.join(self.tmp, label, 'primitives')
        self.assertTrue(self.under(root), root)
        shutil.copytree(PROTO, os.path.join(root, 'proto'), ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        for fn in COPY_FILES:
            shutil.copy(os.path.join(HERE, fn), os.path.join(root, fn))
        if edit:
            with open(os.path.join(root, 'api.json')) as f:
                api = json.load(f)
            self.assertGreater(edit(api), 0, f'{label}: the edit changed nothing')
            with open(os.path.join(root, 'api.json'), 'w') as f:
                json.dump(api, f, indent=1)
        r = subprocess.run([sys.executable, '-I', '-B', '-c', IMPORT_CHILD, root], env=child_env(self.tmp),
                           capture_output=True, text=True, timeout=600, cwd=self.tmp)
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])
        row = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertEqual([p for p in row['wrote'] if not self.under(p)], [])
        return row

    def test_a_changed_api_json_copy_stops_worlds_not_the_import(self):
        """A temp copy whose api.json has the jaw_width box moved: the child imports it, loads the cheat sheets and
        tool lists, and every Sim2 world refuses. The unchanged copy is the control, and builds the worlds built here.
        """
        md5 = self.api_md5()

        def move(api):
            n = 0
            for p in api['primitives']:
                for a in p['args'] if p['name'] == 'face.fit_measured' else ():
                    if a['name'] == 'jaw_width_mm':
                        a['note'], k = re.subn(r'pool p1-p99 \[[-0-9.]+, [-0-9.]+\]', 'pool p1-p99 [125.0, 141.0]',
                                               a['note'])
                        n += k
            return n
        c, m = self.copy_child('control'), self.copy_child('moved', move)
        self.assertEqual((c['Sim2'], c['sim2_post_e7']), (['built', world_sha(self.world(seed=5))],
                                                          ['built', world_sha(self.world(ME.sim2_post_e7, seed=5))]))
        self.assertEqual((c['sha'], c['pin']), (ME.SIM2_API_PIN, ME.SIM2_API_PIN))
        self.assertEqual([m[k] for k in ('cheat', 'cheat_xml', 'tools', 'prims')],
                         [c[k] for k in ('cheat', 'cheat_xml', 'tools', 'prims')])
        self.assertGreater(m['cheat'], 0)
        self.assertEqual(m['jaw'], [133.0, 16.0 / (2 * 2.3263)])
        self.assertNotEqual(m['sha'], m['pin'])
        for name in ('Sim2', 'sim2_post_e7'):
            self.assertEqual(m[name][:2], ['Sim2VersionError', True], m[name])     # ['built', sha] when nothing refused
            self.assertRefusal(m[name][2], 'Sim2()', KNOWN, pin_why(m['sha']))
        self.assertEqual(self.api_md5(), md5)

    def test_a_range_edit_in_an_api_json_copy_trips_the_pin(self):
        """R2_RULINGS 18:13 ruling 2: temp copies whose api.json changes only a fit range (jaw_width_mm [130, 150])
        or only an adjust delta range (nose_length +-5 mm), as the review's probe did: the pool boxes stay, and every
        Sim2 world refuses."""
        md5 = self.api_md5()

        def fit_range(api):
            n = 0
            for p in api['primitives']:
                for a in p['args'] if p['name'] == 'face.fit_measured' else ():
                    if a['name'] == 'jaw_width_mm':
                        a['range'], n = [130.0, 150.0], n + 1
            return n

        def delta_range(api):
            n = 0
            for p in api['primitives']:
                if p['name'] == 'face.adjust_nose_length':
                    p['args'][0]['range'], n = [-5.0, 5.0], n + 1
            return n
        for label, edit, key, val in (('fit_range', fit_range, 'jaw_range', [130.0, 150.0]),
                                      ('delta_range', delta_range, 'nose_range', [-5.0, 5.0])):
            with self.case(edit=label):
                m = self.copy_child(label, edit)
                self.assertEqual(m[key], val)                                   # the child parsed the edit
                self.assertEqual(m['jaw'], list(ME.SIM2_POOL['jaw_width']))     # the pool boxes are unchanged
                self.assertGreater(m['cheat'], 0)
                self.assertNotEqual(m['sha'], m['pin'])
                for name in ('Sim2', 'sim2_post_e7'):
                    self.assertEqual(m[name][:2], ['Sim2VersionError', True], m[name])
                    self.assertRefusal(m[name][2], 'Sim2()', KNOWN, pin_why(m['sha']))
        self.assertEqual(self.api_md5(), md5)

    def test_a_refusal_text_edit_in_an_api_json_copy_keeps_the_pin(self):
        """R2_RULINGS 16:09: a temp copy whose api.json edits only the expr.* and face.mix_region tier-1 refusal texts
        (a note edit): the child's texts follow it, the pin holds, and both worlds build exactly as here."""
        md5 = self.api_md5()

        def edit(api):
            n = 0
            for p in api['primitives']:
                texts = p['name'].startswith('expr.') or p['name'] == 'face.mix_region'
                if texts and isinstance(p.get('tier1'), str):
                    p['tier1'], k = re.subn(r'refused with "([^"]+)"', r'refused with "\1 (edited)"', p['tier1'])
                    n += k
            return n
        t = self.copy_child('texts', edit)
        self.assertEqual(t['texts'], [ME.SIM2_NOT_BUILT + ' (edited)', ME.SIM2_MIX_REFUSED + ' (edited)'])
        self.assertEqual((t['jaw_range'], t['nose_range']), (ME.SIM2_FIT_RANGES['jaw_width_mm'],
                                                             ME.SIM2_ADJ_RANGES['nose_length']))
        self.assertEqual((t['sha'], t['pin']), (ME.SIM2_API_PIN, ME.SIM2_API_PIN))
        self.assertEqual((t['Sim2'], t['sim2_post_e7']), (['built', world_sha(self.world(seed=5))],
                                                          ['built', world_sha(self.world(ME.sim2_post_e7, seed=5))]))
        self.assertGreater(t['cheat'], 0)
        self.assertEqual(self.api_md5(), md5)


class FaceReaders(Base):
    def session(self, rules='v3.4'):
        srv = self.server(seed=4, rules=rules)
        L = Local(srv)
        ok(L.one('face.start_from'))
        ids = [x['image_id'] for x in ok(L.one('render', views=['match:ref1', 'match:ref3'], tier='P2'))]
        fa = ok(L.one('measure.compare_shape', refs=['ref1', 'ref3'], renders=ids))['value']['fit_args']
        ok(L.one('face.fit_measured', **fa))
        ok(L.one('face.adjust_nose_length', delta_mm=1.5))
        self.assert_wrote_under(srv)
        return srv, srv.images[ids[0]]['state']

    def read(self, x):
        """ME.sim2_face(x), which must read: a refusal fails the test as an assertion."""
        return self.accepted(lambda: ME.sim2_face(x), f'sim2_face({x!r:.150})')

    def test_a_named_version_is_refused(self):
        _, snap = self.session()
        for v in V22 + OTHER:
            with self.case(v=v):
                for state in (syn_face('syn_9101', v, anthro={'u': -0.05}), dict(snap, version=v), {'version': v},
                              dict(snap, library=v), syn_face('syn_9102', library=v)):
                    self.refused(lambda: ME.sim2_face(state), 'sim2_face', v, reason(v))
                self.refused(lambda: ME.sim2_face(dict(snap, library=KNOWN, version=v)), 'sim2_face', v, reason(v))
                self.refused(lambda: ME.sim2_face(dict(snap, library=v, version=KNOWN)), 'sim2_face', v, reason(v))

    def test_a_record_with_no_version_is_refused(self):
        _, snap = self.session()
        for state in (syn_face('syn_9013'), {'person': 'syn_9013'}, dict(snap, person=syn_face('syn_9014')),
                      {'id': 'syn_9015', 'version': 21}, {'version': None}, {'version': True}, {'version': 2.0},
                      dict(snap, version=None),
                      {'face_fit': None, 'library': None}, {'face_fit': None, 'library': 21}):
            with self.case(state=state):
                self.refused(lambda: ME.sim2_face(state), 'sim2_face', state.get('version'), NO_VERSION)
        sub = StrSub('identity_v22')
        self.refused(lambda: ME.sim2_face(dict(snap, version=sub)), 'sim2_face', sub, reason(sub))

    def test_a_look_is_not_a_face(self):
        """NIT-1 (R2_RULINGS 18:13 ruling 5): a draw_look look is Sim2's own as a look (Sim2(look=...)) but not as a
        face: sim2_face and face_error refuse it, as any dict that is not a snapshot."""
        srv, _ = self.session()
        for look in (ME.Sim2.draw_look(99), ME.Sim2.draw_look(5, ['s1', 's2']), srv.sim.look):
            with self.case(look=look):
                self.assertTrue(look and look.keys() <= ME.SIM2_LOOK_KEYS, look)
                self.refused(lambda: ME.sim2_face(look), 'sim2_face', None, NO_VERSION)
                self.refused(lambda: srv.sim.face_error(look), 'Sim2.face_error', None, NO_VERSION)
                self.refused(lambda: ME.sim2_face(dict(look, face_fit=None)), 'sim2_face', None, NO_VERSION)

    def test_own_snapshots_documents_and_known_versions_read_as_before(self):
        srv, snap = self.session()
        mean = self.read({})
        self.assertEqual(set(mean), set(ME.SIM2_ADJ) | set(ME.SIM2_OBS))
        self.assertEqual({x: mean[x] for x in ME.SIM2_OBS}, {x: ME.SIM2_POOL[x][0] for x in ME.SIM2_OBS})
        now = srv._state()
        self.assertEqual(self.read(srv.doc), self.read(now))
        self.assertEqual(self.read(dict(now, version=KNOWN)), self.read(now))
        self.assertEqual(self.read(dict(now, library=KNOWN)), self.read(now))
        self.assertEqual(self.read({'face_start': now['face_start'], 'face_fit': now['face_fit']}),
                         self.read({k: now[k] for k in ('face_start', 'face_fit')}))
        self.assertEqual(self.read(syn_face('syn_9007', KNOWN)), mean)      # a v2.1 record: as before AW13
        self.assertEqual(self.read(snap), mean)                     # rendered right after the start
        self.assertNotEqual(self.read(now), mean)                   # after the fit and the delta
        for obj in (types.SimpleNamespace(version=3), types.SimpleNamespace(version=KNOWN), None):
            self.assertEqual(self.read(obj), mean)                       # objects read by attribute, as before

    def test_objects_naming_a_version(self):
        for v in V22 + OTHER:
            with self.case(v=v):
                for obj in (types.SimpleNamespace(version=v), types.SimpleNamespace(library=v, face_fit=None),
                            types.SimpleNamespace(library=KNOWN, version=v)):
                    self.refused(lambda: ME.sim2_face(obj), 'sim2_face', v, reason(v))
        self.refused(lambda: ME.sim2_face(types.SimpleNamespace(version=StrSub(KNOWN))), 'sim2_face', StrSub(KNOWN),
                     reason(StrSub(KNOWN)))

    def test_face_error(self):
        srv, snap = self.session()
        for v in V22 + OTHER:
            with self.case(v=v):
                self.refused(lambda: srv.sim.face_error(syn_face('syn_9101', v)), 'Sim2.face_error', v, reason(v))
                self.refused(lambda: srv.sim.face_error(dict(snap, version=v)), 'Sim2.face_error', v, reason(v))
        self.refused(lambda: srv.sim.face_error(syn_face('syn_9013')), 'Sim2.face_error', None, NO_VERSION)
        f = self.read(srv.doc)
        err = self.accepted(lambda: srv.sim.face_error(srv.doc), 'Sim2.face_error(the document)')
        self.assertEqual(err, {x: round(abs(f[x] - srv.sim.target[x]), 3) for x in ME.SIM2_OBS})
        self.assertEqual(err, self.accepted(lambda: srv.sim.face_error(dict(srv._state(), version=KNOWN)),
                                            'Sim2.face_error(a snapshot naming identity_v21)'))

    def test_look(self):
        look = ME.Sim2.draw_look(99)
        for v in V22 + OTHER:
            with self.case(v=v):
                for bad in (dict(look, version=v), dict(look, library=v), syn_face('syn_9101', v, hair_style='x'),
                            types.SimpleNamespace(version=v)):
                    self.refused(lambda: ME.Sim2(seed=4, look=bad), 'Sim2(look=...)', v, reason(v))
        for bad in ({'person': 'syn_9013'}, syn_face('syn_9013'), dict(look, version=3), dict(look, version=None),
                    dict(look, face_fit={'jaw_width_mm': 140.0})):
            with self.case(bad=bad):
                self.refused(lambda: ME.Sim2(seed=4, look=bad), 'Sim2(look=...)', bad.get('version'), NO_VERSION)
        self.assertEqual(fp(self.world(seed=4, look=look)), fp(self.world(seed=4, look=dict(look), library=KNOWN)))
        self.assertEqual(self.world(seed=4, look=look).look, look)
        self.assertEqual(self.world(seed=4, look=dict(look, version=KNOWN)).look, dict(look, version=KNOWN))
        self.assertEqual(fp(self.world(seed=4, look={})), fp(self.world(seed=4)))
        self.assertEqual(fp(self.world(seed=4, look={'hair_style': 'syn_style'})),
                         fp(self.world(seed=4, look={'hair_style': 'syn_style'}, library=KNOWN)))

    def test_own_keys_are_the_servers_and_draw_looks(self):
        """A snapshot's keys are Server._state()'s and a look's draw_look's: a key added there must be added to
        SIM2_SNAPSHOT_KEYS or SIM2_LOOK_KEYS, or Sim2 would refuse its own snapshots inside agent calls."""
        srv, snap = self.session()
        self.assertEqual(set(srv._state()), ME.SIM2_SNAPSHOT_KEYS)
        self.assertEqual(set(snap), ME.SIM2_SNAPSHOT_KEYS)
        for seed in (1, 99, 20261112):
            self.assertEqual(set(ME.Sim2.draw_look(seed)), ME.SIM2_LOOK_KEYS)


class AgentCalls(Base):
    def test_no_refusal_inside_an_agent_call(self):
        for rules in ME.SIM2_RULE_SETS:
            with self.case(rules=rules):
                srv = self.server(seed=7, rules=rules)
                L = Local(srv)
                with mock.patch.object(ME, 'sim2_check_library', wraps=ME.sim2_check_library) as chk, \
                        mock.patch.object(ME, 'sim2_face', wraps=ME.sim2_face) as face:
                    rs = [L.one('face.start_from')]
                    rs.append(L.one('render', views=['match:ref1', 'match:ref2', 'match:ref3'], tier='P2'))
                    ids = [x['image_id'] for x in ok(rs[-1])]          # ok(): an error reply fails as an assertion
                    rs.append(L.one('measure.compare_shape', refs=['ref1', 'ref2', 'ref3'], renders=ids))
                    rs.append(L.one('face.fit_measured', **ok(rs[-1])['value']['fit_args']))
                    rs.append(L.one('doc.checkpoint', name='a'))
                    rs.append(L.one('face.adjust_nose_length', delta_mm=2.0))
                    rs.append(L.one('face.mix_region', region='nose', preset='pr0003', share=0.4))
                    rs.append(L.one('render', views=['front'], tier='P1'))
                    rs.append(L.one('measure.compare_shape', refs=['ref1'], renders=[ok(rs[-1])[0]['image_id']]))
                    rs.append(L.one('measure.hair', image=ids[0]))
                    rs.append(L.one('expr.blink'))
                    rs.append(L.one('doc.restore', name='a'))
                    rs.append(L.one('face.fit_measured', **srv.sim.fit_args()))
                    rs.append(L.one('doc.undo', cells=1))
                self.assertEqual(chk.call_count, 0)
                self.assertGreater(face.call_count, 4)
                self.assertTrue(all('ok' in rs[i] for i in (0, 1, 2, 3, 5)), [rs[i] for i in (0, 1, 2, 3, 5)])
                for r in rs:
                    self.assertNotIn('Sim2 models only', json.dumps(r, default=repr))
                self.assert_wrote_under(srv)


R2_CHILD = WRITE_HOOK + r'''
import copy, hashlib, importlib, importlib.util, json, os, random, sys, types
R2, CASES, OUT = sys.argv[1:4]
spec = importlib.util.spec_from_file_location('r2', os.path.join(R2, '__init__.py'), submodule_search_locations=[R2])
pkg = importlib.util.module_from_spec(spec)
sys.modules['r2'] = pkg
spec.loader.exec_module(pkg)
D = importlib.import_module('r2.drive')
MT = sys.modules['r2.families']
ME = D.ME
assert os.path.realpath(D.__file__) == os.path.realpath(os.path.join(R2, 'drive.py')), D.__file__
assert os.path.dirname(os.path.realpath(ME.__file__)) == os.path.dirname(os.path.realpath(R2)), ME.__file__
BASE = {'task_world': D.dry_tasks()[0],
        'episode_world': {'id': 'syn_full_1', 'target': {'source': 'syn', 'age': 'young', 'seed': 5}},
        'dry_world': D.full_pool(1, 7)[0], 'full_example': D.full_pool(1, 7)[0]}


def yaw_dict(t):
    t['yaw'].append({})
    return t['yaw'][-1]


NESTED = {'task_world': lambda t: t['start'][0]['args'], 'episode_world': lambda t: t.setdefault('score', {}),
          'dry_world': yaw_dict, 'full_example': yaw_dict}


class Stop(Exception):
    pass


def fp(w):
    return hashlib.sha256(json.dumps({'vars': vars(w), 'fit_args': w.fit_args(), 'refs': w.refs()}, sort_keys=True,
                                     default=repr).encode()).hexdigest()


def build(entry, t):
    # entry's world for t; full_example's as built, then its episode is stopped (E7World patched to raise once built)
    if entry != 'full_example':
        return getattr(D, entry)(t)
    made, orig = [], D.E7World

    def probe(*a, **k):
        made.append(orig(*a, **k))
        raise Stop
    D.E7World = probe
    try:
        D.full_example(1, 'code', t, None, D.STUDIO)
    except Stop:
        return made[0]
    finally:
        D.E7World = orig
    raise AssertionError('full_example returned without building its world')


def outcome(fn):
    try:
        return {'outcome': 'built', 'fp': fp(fn())}
    except Exception as e:
        return {'outcome': type(e).__name__, 'value_error': isinstance(e, ValueError), 'message': str(e)}


def fp_of(fn):
    # the world's fingerprint, or what stopped it (so a refused base world fails a test, not the child)
    o = outcome(fn)
    return o['fp'] if o['outcome'] == 'built' else f"{o['outcome']}: {o['message'][:300]}"


def same(*fns):
    # every world is built and all have one fingerprint
    outs = [outcome(fn) for fn in fns]
    return all(o['outcome'] == 'built' and o['fp'] == outs[0]['fp'] for o in outs)


def run(case):
    t = copy.deepcopy(BASE[case['entry']])
    if 'task' in case:
        t = case['task']
    if 'target' in case:
        t['target'] = case['target']
    where = case.get('where')
    d = None
    if isinstance(t, dict):
        d = t.get('target') if where == 'target' else NESTED[case['entry']](t) if where == 'nested' else t
    if isinstance(d, dict):
        for k in case.get('drop', ()):
            del d[k]
        d.update(case.get('set', {}))
    return outcome(lambda: build(case['entry'], t))


rows = []
with open(CASES) as f:
    cases = json.load(f)
for case in cases:
    if case.get('old_inputs'):                # drive.py sees inputs whose make_example has no check (E7's)
        D.ME = types.SimpleNamespace(**{k: v for k, v in vars(ME).items() if k != 'sim2_check_library'})
        try:
            rows.append(run(case))
        finally:
            D.ME = ME
    else:
        rows.append(run(case))

# the allow-lists against the keys today's builders write (r2's own seed; r1_codeact's dry_draw shapes, as written)
small = MT.relabel(MT.small_tasks(random.Random(D.DRY_SEED)), 'aw13', D.DRY_SEED)
full = MT.full_episodes(random.Random(D.DRY_SEED))
pool = D.full_pool(12, 7)
r1_small = [dict(t, id=f'r1dry_{k:02d}', source_seed=D.DRY_SEED, budget=24) for k, t in enumerate(D.dry_tasks())]
r1_full = [{'id': f'r1dry_full_{i}', 'target': {'seed': s['seed'], 'age': s['age']}, 'fault': None,
            'fault_cell': s['fault_cell'], 'budget': 24} for i, s in enumerate(pool[:2])]
built = {'task_world': [outcome(lambda: D.task_world(t))['outcome'] for t in small + r1_small],
         'episode_world': [outcome(lambda: D.episode_world(e))['outcome'] for e in full + r1_full],
         'dry_world': [outcome(lambda: D.dry_world(s))['outcome'] for s in pool],
         'full_example': [outcome(lambda: build('full_example', s))['outcome'] for s in pool]}
keys = {'task': sorted({k for t in small + full + pool + r1_small + r1_full for k in t}),
        'target': sorted({k for t in full + r1_full for k in t['target']})}
allow = {'task': sorted(D.SIM2_TASK_KEYS), 'target': sorted(D.SIM2_TARGET_KEYS),
         'words': {k: sorted(D.sim2_key_words(k)) for k in D.SIM2_TASK_KEYS | D.SIM2_TARGET_KEYS}}

# a key outside the allow-list is refused until it is allow-listed (then only its value is scanned)
later = {'refused': run({'entry': 'task_world', 'set': {'schema_version': 2}})}
saved = D.SIM2_TASK_KEYS
D.SIM2_TASK_KEYS = saved | {'schema_version'}
try:
    later['allow_listed'] = run({'entry': 'task_world', 'set': {'schema_version': 2}})
    later['allow_listed_v22'] = run({'entry': 'task_world', 'set': {'schema_version': {'library': 'identity_v22'}}})
finally:
    D.SIM2_TASK_KEYS = saved

# the pin, tripped in memory, stops r2's own class (E7World) at every builder (SHOULD-3)
pin = {}
for name, val in (('SIM2_FIT_RANGES', dict(ME.SIM2_FIT_RANGES, jaw_width_mm=[130.0, 150.0])),
                  ('SIM2_ADJ_RANGES', dict(ME.SIM2_ADJ_RANGES, nose_length=[-5.0, 5.0]))):
    saved = getattr(ME, name)
    setattr(ME, name, val)
    try:
        pin[name] = {'sha': ME.sim2_api_sha(ME.sim2_api_form()), 'rows': {e: run({'entry': e}) for e in BASE},
                     'E7World': outcome(lambda: D.E7World(seed=5))}
    finally:
        setattr(ME, name, saved)
with open(OUT, 'w') as f:
    json.dump({'rows': rows, 'base_fp': {k: fp_of(lambda: build(k, copy.deepcopy(v))) for k, v in BASE.items()},
               'after_pin': {e: run({'entry': e}) for e in BASE}, 'pin': pin, 'later': later,
               'built': built, 'keys': keys, 'allow': allow,
               'dry_tasks': [same(lambda: D.task_world(t), lambda: D.task_world(dict(t, library='identity_v21')))
                             for t in D.dry_tasks()],
               'full_pool': [same(lambda: D.dry_world(s), lambda: D.dry_world(dict(s, version='identity_v21')))
                             for s in pool],
               'full_example_pool': [same(lambda: build('full_example', s), lambda: D.dry_world(s),
                                          lambda: build('full_example', dict(s, library='identity_v21')))
                                     for s in pool[:4]],
               'wrote': sorted(set(WROTE))}, f)
'''
SYN = {'id': 'syn_9101', 'version': 'identity_v22', 'patch_weights': {'eyes': {'syn01': 0.5, 'syn05': 0.5}}}
SYN21 = dict(SYN, id='syn_9007', version='identity_v21')
# keys whose words name a library or version (the review's probe keys libraryVersion, faceLibrary, lib and libVersion
# among them); a key with both kinds of words is judged as a version key
VERSION_KEYS = ('Library', 'VERSION', 'library_version', 'face_library', 'libraries', 'versions', 'library2',
                'api-version', 'libraryVersion', 'faceLibrary', 'lib', 'libVersion', 'LIB', 'schema_version',
                'apiVersion', 'library_id')
# keys whose words name a person, face, identity, subject, head or state record (the probe keys personId, faceId,
# identityId, subject and head; NIT-2's identities)
RECORD_KEYS = ('person', 'persons', 'people', 'face', 'faces', 'state', 'states', 'face_state', 'identity',
               'identity_id', 'identities', 'rest', 'world_rest', 'target_person', 'Person', 'start_face', 'FACE',
               'person1', 'face-id', 'personId', 'faceId', 'identityId', 'subject', 'subjects', 'subject_id', 'head',
               'heads', 'headYaw')
PLAIN_KEYS = ('interest', 'restart', 'facet', 'statement', 'personality', 'librarian', 'versioned', 'surface',
              'headline', 'subjective', 'liberal', 'facade')       # words that only contain one
UNKNOWN_KEYS = ('mesh', 'foo', 'Seed', 'seed ', 'targets', 'yaws')
PROBE_KEYS = ('libraryVersion', 'faceLibrary', 'lib', 'libVersion', 'personId', 'faceId', 'identityId', 'subject',
              'head')
WHERES = (('task_world', 'task'), ('episode_world', 'task'), ('episode_world', 'target'), ('dry_world', 'task'),
          ('full_example', 'task'), ('task_world', 'nested'), ('episode_world', 'nested'), ('dry_world', 'nested'),
          ('full_example', 'nested'))
NEEDED = {('task_world', 'task'): 'id', ('episode_world', 'task'): 'target', ('episode_world', 'target'): 'seed',
          ('dry_world', 'task'): 'seed', ('full_example', 'task'): 'seed'}
NESTED_AT = {'task_world': "task['start'][0]['args']", 'episode_world': "task['score']", 'dry_world': "task['yaw'][2]",
             'full_example': "task['yaw'][2]"}
ENTRIES = ('task_world', 'episode_world', 'dry_world', 'full_example')
# the keys today's builders write (measured on 1e8c022: small_tasks, relabel, dry_tasks, full_episodes, full_pool,
# dry_specs and r1_codeact's dry_draw); the child re-measures them
TASK_KEYS = sorted(['age', 'budget', 'cells', 'check', 'family', 'fault', 'fault_cell', 'fixtures', 'history',
             'history_tokens', 'history_xml', 'id', 'instruction', 'kind', 'oracle', 'params', 'refs', 'score', 'seed',
             'source_seed', 'start', 'target', 'teaches', 'template', 'yaw'])
TARGET_KEYS = sorted(['age', 'seed', 'source'])
KEY_WORDS = {'lib', 'libs', 'library', 'libraries', 'version', 'versions', 'person', 'persons', 'people', 'face',
             'faces', 'identity', 'identities', 'subject', 'subjects', 'head', 'heads', 'state', 'states', 'rest'}


def bad(v):
    return ('refused', v, reason(v))


def unknown(where, k):
    name, label = ('target', 'SIM2_TARGET_KEYS') if where == 'target' else ('task', 'SIM2_TASK_KEYS')
    return ('refused', None, f'the {name} key {k!r} is not one that the task builders write ({label}): an unknown '
            'key is refused, fail closed')


def named(k, at):
    return ('refused', None, f"the key {k!r} at {at} names a library or version: only a key that is exactly "
            "'library' or 'version' may, holding identity_v21")


def record(k, at):
    return ('refused', None, f'a person, face or state record (the key {k!r} at {at}): Sim2 has no loader for library '
            'faces')


def r2_cases():
    """[(case, expected)]: expected is ('built',) (the base world), ('refused', version, why), ('crash', name) or
    ('old', name)."""
    out = []
    built = ('built',)
    for entry, where in WHERES:
        def c(expect, **kw):
            out.append((dict(entry=entry, where=where, **kw), expect))
        c(built)
        for k in ('library', 'version'):                        # exactly these, holding exactly identity_v21
            c(built, set={k: KNOWN})
            for v in JSON_REFUSED:
                c(bad(v), set={k: v})
        c(built, set={'library': KNOWN, 'version': KNOWN})
        if where != 'nested':                                   # own keys: the allow-list
            for k in VERSION_KEYS + RECORD_KEYS + PLAIN_KEYS + UNKNOWN_KEYS:
                for v in (KNOWN, SYN21):
                    c(unknown(where, k), set={k: v})
            c(built, set={'source': 'syn2'} if where == 'target' else {'budget': 24, 'source_seed': 7})
            # NIT-3: a known library first, then a key the check must still see
            c(unknown(where, 'person'), set={'library': KNOWN, 'person': SYN21})
            c(unknown(where, 'faceId'), set={'version': KNOWN, 'faceId': 'syn_9101'})
            c(bad('identity_v22'), set={'library': KNOWN, 'version': 'identity_v22'})
            c(bad('identity_v1'), set={'version': KNOWN, 'library': 'identity_v1'})
            need = NEEDED[(entry, where)]
            c(('crash', 'KeyError'), drop=[need])                           # the control: the builder needs it
            c(bad('identity_v22'), drop=[need], set={'library': 'identity_v22'})
            c(unknown(where, 'person'), drop=[need], set={'person': SYN21})
            c(built, old_inputs=True)
            c(('old', 'RuntimeError'), old_inputs=True, set={'library': KNOWN})
            c(('old', 'RuntimeError'), old_inputs=True, set={'person': SYN21})
            if where == 'target':                               # the target's allow-list is its own
                for k in ('budget', 'yaw', 'id', 'target'):
                    c(unknown(where, k), set={k: 1})
                at = "task['target']['source']"                # and the target's values are scanned too
                c(record('faceId', at), set={'source': {'faceId': 'syn_9101'}})
                c(bad('identity_v22'), set={'source': {'library': 'identity_v22'}})
                c(built, set={'source': {'library': KNOWN, 'interest': 1}})
            continue
        at = NESTED_AT[entry]                                   # any depth: the scan of keys
        for k in VERSION_KEYS:
            for v in (KNOWN, 'identity_v22'):
                c(named(k, at), set={k: v})
        for k in RECORD_KEYS:
            for v in (SYN21, 'syn_9101', None):
                c(record(k, at), set={k: v})
        for k in PLAIN_KEYS + UNKNOWN_KEYS:
            c(built, set={k: 'identity_v22'})
        deep = at + "['deep'][0]['x']"
        c(built, set={'deep': [{'x': {'interest': 1, 'library': KNOWN}}]})
        c(bad('identity_v22'), set={'deep': [{'x': {'library': 'identity_v22'}}]})
        c(named('libVersion', deep), set={'deep': [{'x': {'libVersion': KNOWN}}]})
        c(record('faceId', deep), set={'deep': [{'x': {'faceId': 'syn_9101'}}]})
        c(record('identities', deep), set={'deep': [{'x': {'identities': [SYN21]}}]})
        c(bad('identity_v22'), set={'payload': SYN})            # a record's own version string, under a plain key
        # NIT-3: a known library first, then a key the scan must still see
        c(record('person', at), set={'library': KNOWN, 'person': SYN21})
        c(record('identities', at), set={'version': KNOWN, 'identities': [SYN21]})
        c(named('faceLibrary', at), set={'library': KNOWN, 'faceLibrary': KNOWN})
        c(bad('identity_v22'), set={'version': KNOWN, 'library': 'identity_v22'})
        c(('old', 'RuntimeError'), old_inputs=True, set={'library': KNOWN})
    for entry in ENTRIES:
        for b in (['syn_9101'], 'syn_9101', None, 5):
            out.append(({'entry': entry, 'task': b},
                        ('refused', None, f'the task is not a dict (a {type(b).__name__})')))
    for entry in ('episode_world', 'dry_world', 'full_example'):
        for b in (['syn_9101'], 'syn_9101', None):
            out.append(({'entry': entry, 'target': b},
                        ('refused', None, f'the target is not a dict (a {type(b).__name__})')))
    return out


@unittest.skipUnless(os.path.isdir(R2), 'no r2/ beside make_example.py (a prototype copy)')
@needs_lfm3()                    # the child loads r2 in dev mode, which checks the LFM3 tokenizer and chat template
class TaskBuild(unittest.TestCase):
    """One fresh child (python -I -B) loads r2/ in dev mode on this tree and runs every case; each test reads its
    entry point's rows."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = os.path.realpath(tempfile.mkdtemp(prefix='aw13r2-'))
        cls.cases = r2_cases()
        cls.case_file = os.path.join(cls.tmp, 'cases.json')
        cls.out_file = os.path.join(cls.tmp, 'rows.json')
        with open(cls.case_file, 'w') as f:
            json.dump([c for c, _ in cls.cases], f)
        cls.proc = subprocess.run([sys.executable, '-I', '-B', '-c', R2_CHILD, R2, cls.case_file, cls.out_file],
                                  env=child_env(cls.tmp), capture_output=True, text=True, timeout=900, cwd=cls.tmp)
        cls.res = None
        if cls.proc.returncode == 0:
            with open(cls.out_file) as f:
                cls.res = json.load(f)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        for p in (self.case_file, self.out_file, os.path.join(self.tmp, 'sess')):
            self.assertTrue(os.path.realpath(p).startswith(self.tmp + os.sep), p)
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr[-3000:])
        self.assertEqual(len(self.res['rows']), len(self.cases))
        self.assertEqual([p for p in self.res['wrote'] if not os.path.realpath(p).startswith(self.tmp + os.sep)], [])
        self.assertIn(self.out_file, self.res['wrote'])                 # the hook sees writes

    def judge(self, entry, row, expect, label):
        what = f'r2 drive.{entry}'
        if expect[0] == 'built':
            self.assertEqual(row, {'outcome': 'built', 'fp': self.res['base_fp'][entry]}, label)
        elif expect[0] == 'refused':
            self.assertEqual((row['outcome'], row.get('value_error')), ('Sim2VersionError', True),
                             f"{label}: {row.get('message', '')[:400]}")
            msg = row['message']
            self.assertTrue(msg.startswith(f'{what}: library version {expect[1]!r} refused: {expect[2]}. '),
                            f'{label}: {msg[:400]}')
            for cite in CITES:
                self.assertIn(cite, msg, label)
        elif expect[0] == 'crash':
            self.assertEqual(row['outcome'], expect[1], label)
        else:
            self.assertEqual(row['outcome'], expect[1], label)
            self.assertIn(f"{what}: the inputs' make_example has no sim2_check_library (it predates AW13)",
                          row.get('message', ''), label)

    def check(self, entry):
        n = 0
        for (case, expect), row in zip(self.cases, self.res['rows']):
            if case['entry'] == entry:
                n += 1
                self.judge(entry, row, expect, json.dumps(case, sort_keys=True)[:300])
        return n

    def test_task_world(self):
        self.assertGreater(self.check('task_world'), 300)
        self.assertEqual(self.res['dry_tasks'], [True] * 8)

    def test_episode_world(self):
        self.assertGreater(self.check('episode_world'), 500)

    def test_dry_world(self):
        self.assertGreater(self.check('dry_world'), 300)
        self.assertEqual(self.res['full_pool'], [True] * 12)

    def test_full_example(self):
        """MUST-1 (R2_RULINGS 18:13 ruling 1): full_example checks its spec first, as dry_world does, and builds
        dry_world's world (its episode is stopped once its E7World is built)."""
        self.assertGreater(self.check('full_example'), 300)
        self.assertEqual(self.res['base_fp']['full_example'], self.res['base_fp']['dry_world'])
        self.assertEqual(self.res['full_example_pool'], [True] * 4)

    def test_the_review_probe_keys(self):
        """SHOULD-2: each of the review's probe keys, alone, is refused at every entry and place (an own key of the
        task or target; nested, e.g. start[0].args for task_world), and start[0].args.library names the library."""
        seen = {}
        for (case, expect), row in zip(self.cases, self.res['rows']):
            ks = list(case.get('set', {}))
            if len(ks) == 1 and ks[0] in PROBE_KEYS and not case.get('old_inputs'):
                self.assertEqual(row['outcome'], 'Sim2VersionError', json.dumps(case)[:300])
                self.assertEqual(expect[0], 'refused')
                seen.setdefault(ks[0], set()).add((case['entry'], case['where']))
        self.assertEqual(seen, {k: set(WHERES) for k in PROBE_KEYS})
        lib = [(case['set']['library'], row['outcome']) for (case, _), row in zip(self.cases, self.res['rows'])
               if (case['entry'], case.get('where')) == ('task_world', 'nested') and not case.get('old_inputs')
               and list(case.get('set', {})) == ['library'] and case['set']['library'] in (KNOWN, 'identity_v22')]
        self.assertEqual(lib, [(KNOWN, 'built'), ('identity_v22', 'Sim2VersionError')])

    def test_the_allow_lists_are_the_keys_todays_builders_write(self):
        """The allow-lists are exactly the keys today's builders and pools write (re-measured by the child), every
        builder's task builds, and no allow-listed key names a library, version or record."""
        self.assertEqual(self.res['keys'], {'task': TASK_KEYS, 'target': TARGET_KEYS})
        for entry in ENTRIES:                                           # each entry's base task builds
            self.assertRegex(self.res['base_fp'][entry], '^[0-9a-f]{64}$', entry)
        self.assertEqual({k: self.res['allow'][k] for k in ('task', 'target')}, self.res['keys'])
        for entry, outs in self.res['built'].items():
            self.assertGreater(len(outs), 1, entry)
            self.assertEqual(outs, ['built'] * len(outs), entry)
        self.assertEqual(sorted(self.res['built']), sorted(ENTRIES))
        self.assertEqual({k: w for k, w in self.res['allow']['words'].items() if set(w) & KEY_WORDS}, {})

    def test_an_unknown_key_is_refused_until_it_is_allow_listed(self):
        """A future schema_version key is refused; once allow-listed it builds, and its value is still scanned."""
        later = self.res['later']
        self.judge('task_world', later['refused'], unknown('task', 'schema_version'), 'schema_version')
        self.judge('task_world', later['allow_listed'], ('built',), 'schema_version allow-listed')
        self.judge('task_world', later['allow_listed_v22'], bad('identity_v22'), 'schema_version allow-listed, v22')

    def test_the_pin_trips_on_e7world(self):
        """SHOULD-3 (R2_RULINGS 18:13 ruling 4): with a fit range or an adjust delta range changed in memory, r2's
        own world class refuses at every builder (each names E7World), and builds the same worlds once restored."""
        self.assertEqual(sorted(self.res['pin']), ['SIM2_ADJ_RANGES', 'SIM2_FIT_RANGES'])
        for name, got in self.res['pin'].items():
            self.assertNotEqual(got['sha'], ME.SIM2_API_PIN, name)
            self.assertEqual(sorted(got['rows']), sorted(ENTRIES))
            for entry, row in list(got['rows'].items()) + [('E7World', got['E7World'])]:
                self.assertEqual((row['outcome'], row.get('value_error')), ('Sim2VersionError', True),
                                 f'{name} {entry}: {row}')
                self.assertTrue(row['message'].startswith(f"E7World(): library version {KNOWN!r} refused: "
                                                          f"{pin_why(got['sha'])}. "), row['message'][:400])
        self.assertEqual(self.res['after_pin'],
                         {e: {'outcome': 'built', 'fp': self.res['base_fp'][e]} for e in ENTRIES})


WORLD_CALLS = ('E7World', 'Sim2', 'sim2_post_e7')
TASK_CHECKS = ('sim2_task_check', 'dry_world')
CHECKED = [('drive.py', 'dry_world'), ('drive.py', 'episode_world'), ('drive.py', 'full_example'),
           ('drive.py', 'task_world')]


def call_name(node):
    f = node.func
    return f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None


def world_sites(src):
    """[(function name, problem or None)] for each call of E7World(, Sim2( or sim2_post_e7( in src: the call must sit
    in a def whose body, before the statement that holds the call, has a statement that is a call of sim2_task_check
    or dry_world with one of the def's parameters as its first argument."""
    calls = []

    def visit(node, fn):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                visit(child, child)
                continue
            if isinstance(child, ast.Call) and call_name(child) in WORLD_CALLS:
                calls.append((fn, child))
            visit(child, fn)
    visit(ast.parse(src), None)
    out = []
    for fn, call in calls:
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append((getattr(fn, 'name', None), f'line {call.lineno}: not in a def'))
            continue
        params = {a.arg for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs}
        at = next(i for i, st in enumerate(fn.body) if any(n is call for n in ast.walk(st)))
        ok = any(isinstance(st, ast.Expr) and isinstance(st.value, ast.Call) and call_name(st.value) in TASK_CHECKS
                 and st.value.args and isinstance(st.value.args[0], ast.Name) and st.value.args[0].id in params
                 for st in fn.body[:at])
        out.append((fn.name, None if ok else f'line {call.lineno}: no task check on a parameter before it'))
    return out


@unittest.skipUnless(os.path.isdir(R2), 'no r2/ beside make_example.py (a prototype copy)')
class SourceScan(unittest.TestCase):
    """R2_RULINGS 18:13 ruling 1: every r2 function that constructs E7World or Sim2 checks its task first. The r2
    sources are read as text (ast), never imported."""

    def test_every_world_build_in_r2_follows_a_check(self):
        found = {}
        for d, dirs, files in os.walk(R2):
            dirs[:] = sorted(x for x in dirs if x != '__pycache__')
            for fn in sorted(files):
                if fn.endswith('.py'):
                    with open(os.path.join(d, fn)) as f:
                        for name, problem in world_sites(f.read()):
                            found.setdefault((os.path.relpath(os.path.join(d, fn), R2), name), []).append(problem)
        self.assertEqual({k: v for k, v in found.items() if any(v)}, {})
        self.assertEqual(sorted(found), CHECKED)
        self.assertEqual(sum(len(v) for v in found.values()), 4)

    def test_the_scan_sees_unchecked_builds(self):
        """The scan itself, on small sources: only a check on a parameter, as an earlier statement of the same def,
        counts."""
        good = ('def a(spec):\n    sim2_task_check(spec, "a")\n    return R.E7World(seed=1)\n'
                'def b(spec):\n    """doc"""\n    dry_world(spec)\n    w = ME.Sim2(seed=2)\n    return w\n')
        self.assertEqual(world_sites(good), [('a', None), ('b', None)])
        bad_src = {'unchecked': 'def f(spec):\n    return E7World(seed=1)\n',
                   'check after': ('def f(spec):\n    w = E7World(seed=1)\n    sim2_task_check(spec, "f")\n'
                                   '    return w\n'),
                   'check in an if': ('def f(spec):\n    if spec:\n        sim2_task_check(spec, "f")\n'
                                      '    return Sim2()\n'),
                   'not a parameter': 'def f(spec):\n    sim2_task_check(OTHER, "f")\n    return E7World(seed=1)\n',
                   'same statement': 'def f(spec):\n    return (sim2_task_check(spec, "f"), E7World(seed=1))\n',
                   'module level': 'W = sim2_post_e7(seed=1)\n',
                   'a lambda': 'def f(spec):\n    sim2_task_check(spec, "f")\n    return lambda: E7World(seed=1)\n',
                   'an inner def': ('def f(spec):\n    sim2_task_check(spec, "f")\n    def g():\n'
                                    '        return E7World()\n    return g\n'),
                   'a class body': 'class K:\n    W = Sim2()\n'}
        for label, src in bad_src.items():
            sites = world_sites(src)
            self.assertEqual(len(sites), 1, label)
            self.assertIsNotNone(sites[0][1], label)


if __name__ == '__main__':
    unittest.main()
