"""M1 exit 10: the state cues of the face calls (R2 ruling C4's 'state' kind; BUILD_PLAN M1 exit 10, branch (b) ruled
15 Nov). Chargen P8, 16 Nov 2026. Claude-written test code. Plain Python.

    cd procedural-heads && nice -n 19 <the pinned venv python> -I -B scene_server/tests/m1_state_cue_test.py

The counts:
  - start_from's replaced_edits is the N of its pinned warning. Its reply stays {ok}.
  - fit_measured's cleared_deltas is a key of its reply. The prototype's TestSim has no reply, so there
    the count is the N of the fit's own note.
Both are ints: the face edits or deltas the call dropped, and 0 when nothing was lost.

  Reader   The pinned-pattern reader (the exporter's branch (b) patterns):
             - backend.py's "face.start_from: replaced the loaded face <lib>/<id> and its N face edits (...)" reads
               as N (one start pool: a restart is always the same start, so proto/server.py has no replaced form);
             - "replaced the loaded face <lib>/<id> (...)", the same-start "kept" note and no note read as 0;
             - a 'replaced' note that matches neither pattern refuses (CueError: fail closed);
             - so do two 'replaced' notes and a malformed count.
           The fit's note and its reply's cleared_deltas must agree, and so must its reply text.
  Cases    Run on three servers, each case on a new server. Expected counts:
             - start_from after 0 face edits: 0 (a first start and a restart);
             - the start again after 3 edits, or after a fit and 1 delta: 0 (the edits stay: the "kept" note, and 3 edits after the call);
             - load_face then start_from, real server only: 0 bare, 2 after two edits, read from backend.py's form;
             - a fit after 0 and after 2 deltas: 0 and 2;
             - a fit after a fit: the deltas made between them (0 and 2).
           Each count above 0 is also checked against the doc: cg.doc.undo(cells=1) brings back exactly that many
           edits or deltas, as the note says.
           The three servers:
             - the prototype server on its tests' TestSim world;
             - Sim2 (make_example.Sim2, seed 5);
             - the real server (backend.BlenderBackend in generator mode, the M0/M1 face authority; no worker, no
               Blender), which skips without the MetaHuman data on D:.
  Parity   The real server's count equals Sim2's, and Sim2's equals the prototype's, case by case. Both fit replies'
           cleared_deltas are equal (R2 gate G1).
"""
import os
import sys

TESTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TESTS)
from m0_common import B, S, SMOKE_FACES, Driver, data_ok, face_authority, new_server  # noqa: E402 (BLAS env first)
import importlib.util  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import unittest  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(TESTS))
PRIM = os.path.join(ROOT, 'design', 'primitives')
FIT = 'face.fit_measured'
START = 'face.start_from'


def _proto_world():
    """The prototype tests' TestSim (proto/tests/common.py) and make_example (Sim2), imported with sys.path restored
    after: common.py puts the prototype first on sys.path, and the other M1 tests run in this process."""
    saved = list(sys.path)
    try:
        spec = importlib.util.spec_from_file_location('p8_proto_tests_common',
                                                      os.path.join(PRIM, 'proto', 'tests', 'common.py'))
        pc = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pc)
        import make_example as me
    finally:
        sys.path[:] = saved
    if pc.S is not S:
        raise RuntimeError('the prototype tests and the scene server load two different server modules')
    return pc.TestSim, me.Sim2


TestSim, Sim2 = _proto_world()


# ------------------------------------------------------------------------------------------------- the pinned reader
class CueError(ValueError):
    """A state-cue note no pinned pattern reads: the record is refused (fail closed)."""


_N = r'(0|[1-9][0-9]*)'
_REF = r'([A-Za-z0-9_]+)/([A-Za-z0-9_]+)'
_BACK = r'\(cg\.doc\.undo\(cells=1\) brings them back\)'
START_LOADED_N = re.compile(rf'face\.start_from: replaced the loaded face {_REF} and its {_N} face edits {_BACK}')
START_LOADED_0 = re.compile(rf'face\.start_from: replaced the loaded face {_REF} '
                            r'\(cg\.doc\.undo\(cells=1\) brings it back\)')                          # backend.py
START_KEPT = re.compile(rf'face\.start_from: the face already starts from the start pool; your {_N} face edits are kept '
                        r'\(doc\.undo, reset_region or a new fit drop edits\)')
FIT_N = re.compile(rf'face\.fit_measured: cleared {_N} face deltas \(the fit replaces them; mixes stay; '
                   r'cg\.doc\.undo\(cells=1\) brings them back\)')
FIT_TEXT_N = re.compile(rf'face\.fit_measured: the head moved [0-9]+\.[0-9]{{2}} mm \(p95\) from the face before this '
                        rf'call; cleared {_N} face deltas; ')


def replaced_edits(notes):
    """(N, form) of start_from's pinned warning among one call's notes. form: 'loaded', 'loaded_bare',
    'kept' or None (no note). A start_from note that says 'replaced' or 'kept' and matches no pattern, and two such
    notes on one call, raise CueError. Notes of other calls are not read."""
    hits = []
    for n in notes:
        if not isinstance(n, str):
            raise CueError('a note is not a string')
        if not n.startswith(START + ':'):
            continue
        m = START_LOADED_N.fullmatch(n)
        if m:
            hits.append((int(m.group(3)), 'loaded'))
            continue
        if START_LOADED_0.fullmatch(n):
            hits.append((0, 'loaded_bare'))
            continue
        if START_KEPT.fullmatch(n):
            hits.append((0, 'kept'))
            continue
        if 'replaced' in n.casefold() or 'kept' in n.casefold():
            raise CueError('a start_from note matches no pinned pattern: the record is refused')
    if len(hits) > 1:
        raise CueError(f'{len(hits)} start_from state notes on one call: the record is refused')
    return hits[0] if hits else (0, None)


def cleared_deltas(notes, reply=None):
    """face.fit_measured's count. reply: the fit's reply dict (the real server and Sim2), whose cleared_deltas must be
    an int >= 0, equal to its text's count and to the note's N (no note: 0); None (TestSim): the note's N. A fit
    note that says 'cleared' and matches no pattern raises CueError."""
    got = []
    for n in notes:
        if not isinstance(n, str):
            raise CueError('a note is not a string')
        if not n.startswith(FIT + ':'):
            continue
        m = FIT_N.fullmatch(n)
        if m:
            got.append(int(m.group(1)))
        elif 'cleared' in n.casefold():
            raise CueError('a fit_measured note matches no pinned pattern: the record is refused')
    if len(got) > 1:
        raise CueError(f'{len(got)} fit_measured state notes on one call: the record is refused')
    note_n = got[0] if got else 0
    if reply is None:
        return note_n
    c = reply.get('cleared_deltas') if isinstance(reply, dict) else None
    if type(c) is not int or c < 0:
        raise CueError("the fit's reply has no int cleared_deltas >= 0")
    m = FIT_TEXT_N.match(reply.get('text') or '')
    if not m or int(m.group(1)) != c:
        raise CueError("the fit's reply text does not carry its cleared_deltas")
    if c != note_n:
        raise CueError(f"the fit's reply says {c} cleared deltas and its note {note_n}")
    return c


# ------------------------------------------------------------------------------------------------- the cases
DELTAS = ('face.adjust_nose_width', 'face.adjust_jaw_width', 'face.adjust_mouth_width')
A = {}


def fit_kw():
    import m0_face_test
    return m0_face_test.fit_args(random.Random(7))


def d(i):
    return (DELTAS[i % len(DELTAS)], {'delta_mm': 0.5 + 0.25 * (i % 3)})


START_A, F_ = (START, A), (FIT, None)
LOAD = ('LOAD', None)
# name: (the cells before the counted call, one call each; the counted call; expected count; real server only)
CASES = {
    'first_start': ((), START_A, 0, False),
    'restart_after_0_edits': ((START_A,), START_A, 0, False),
    'restart_after_fit_and_1_delta': ((START_A, F_, d(0)), START_A, 0, False),
    'same_start_after_3_edits': ((START_A, d(0), d(1), d(2)), START_A, 0, False),
    'load_then_start_bare': ((LOAD,), START_A, 0, True),
    'load_then_start_after_2_edits': ((LOAD, d(0), d(1)), START_A, 2, True),
    'fit_after_0_deltas': ((START_A,), F_, 0, False),
    'fit_after_2_deltas': ((START_A, d(0), d(1)), F_, 2, False),
    'fit_after_fit': ((START_A, F_), F_, 0, False),
    'fit_after_fit_and_2_deltas': ((START_A, F_, d(0), d(1)), F_, 2, False),
}
LOAD_LIB = 'identity_v1'


def run_case(make, name, kw_fit):
    """One case on a new server from make() -> (server, backend or None). Returns {'n', 'form', 'reply_n', 'undo_n',
    'edits_after'}: the count, the note form read, the fit reply's cleared_deltas (None without a reply), the edits or
    deltas that doc.undo(cells=1) brought back, and the doc's face edits after the call."""
    pre, (call, kw), _, _ = CASES[name]
    srv, b = make()
    drv = Driver(srv)
    for c, ckw in pre:
        if c == 'LOAD':
            b.load_face(SMOKE_FACES[0], LOAD_LIB)
            continue
        out, _ = drv.cell([(c, dict(kw_fit if c == FIT else ckw))])
        if 'error' in out[0]:
            raise AssertionError(f'{name}: a setup call {c} was refused: {str(out[0]["error"])[:200]}')
    before = srv.doc.n_face_edits() if call == START else len(srv.doc.face_ops)
    out, end = drv.cell([(call, dict(kw_fit if call == FIT else kw))])
    if 'error' in out[0]:
        raise AssertionError(f'{name}: the counted call {call} was refused: {str(out[0]["error"])[:200]}')
    reply = out[0].get('ok')
    res = {'reply_n': None, 'form': None, 'edits_after': srv.doc.n_face_edits(), 'refused': None}
    try:
        if call == START:
            res['n'], res['form'] = replaced_edits(end['notes'])
        else:
            res['n'] = cleared_deltas(end['notes'], reply if isinstance(reply, dict) else None)
    except CueError as e:                     # the reader refused the record: a case result, asserted by the tests
        res['n'], res['refused'] = None, str(e)
    if call == FIT:
        res['reply_n'] = reply.get('cleared_deltas') if isinstance(reply, dict) else None
    res['before'] = before
    drv.one('doc.undo', cells=1)
    res['undo_n'] = srv.doc.n_face_edits() if call == START else len(srv.doc.face_ops)
    return res


def make_proto():
    return S.Server(TestSim(), budget=400), None


def make_sim2():
    return S.Server(Sim2(seed=5), budget=400), None


def make_real():
    return new_server(mode='generator', budget=400)


def v2_ok():
    return data_ok() and os.path.isfile(os.path.join(B.FL.library_root('identity_v2'), 'placement_table_v2.json'))


V2_WHY = (f'needs the MetaHuman library, the face-control data and the v2 library: {B.MH_LIB}/face_model_presets.npz, '
          f'{B.E2_OUT}/controls_anchored.npz or '
          f'{os.path.join(B.FL.library_root("identity_v2"), "placement_table_v2.json")} is missing '
          '(set $CHARGEN_MH_LIB, $CHARGEN_E2_OUT and $CHARGEN_MH_LIB_V2 to the folders)')


_RESULTS = {}


def results(world):
    if world not in _RESULTS:
        make = {'proto': make_proto, 'sim2': make_sim2, 'real': make_real}[world]
        kw = fit_kw()
        _RESULTS[world] = {n: run_case(make, n, kw) for n, c in CASES.items() if world == 'real' or not c[3]}
    return _RESULTS[world]


# ------------------------------------------------------------------------------------------------- the tests
class Reader(unittest.TestCase):
    def test_the_pinned_forms_read_their_counts(self):
        self.assertEqual(replaced_edits(['face.start_from: replaced the loaded face identity_v2/L2_0001 and its 12 '
                                         'face edits (cg.doc.undo(cells=1) brings them back)']), (12, 'loaded'))
        self.assertEqual(replaced_edits(['face.start_from: replaced the loaded face identity_v1/L2_0001 '
                                         '(cg.doc.undo(cells=1) brings it back)']), (0, 'loaded_bare'))
        self.assertEqual(replaced_edits(['face.start_from: the face already starts from the start pool; your 3 face edits '
                                         'are kept (doc.undo, reset_region or a new fit drop edits)']), (0, 'kept'))
        self.assertEqual(replaced_edits([]), (0, None))
        self.assertEqual(replaced_edits(['face.adjust_nose_width: delta_mm 9 clamped to 5: ...']), (0, None))
        self.assertEqual(cleared_deltas(['face.fit_measured: cleared 2 face deltas (the fit replaces them; mixes '
                                         'stay; cg.doc.undo(cells=1) brings them back)']), 2)
        self.assertEqual(cleared_deltas([]), 0)

    def test_a_replaced_note_no_pattern_reads_is_refused(self):
        bad = ['face.start_from: replaced 3 face edits',
               'face.start_from: replaced 3 face edits (cg.doc.undo(cells=2) brings them back)',
               'face.start_from: Replaced 3 face edits (cg.doc.undo(cells=1) brings them back)',
               'face.start_from: replaced  3 face edits (cg.doc.undo(cells=1) brings them back)',
               'face.start_from: replaced -3 face edits (cg.doc.undo(cells=1) brings them back)',
               'face.start_from: replaced 03 face edits (cg.doc.undo(cells=1) brings them back)',
               'face.start_from: replaced three face edits (cg.doc.undo(cells=1) brings them back)',
               'face.start_from: replaced 3 face edits (cg.doc.undo(cells=1) brings them back) ',
               'face.start_from: replaced the loaded face L2_0001 and its 2 face edits (cg.doc.undo(cells=1) brings '
               'them back)',
               'face.start_from: replaced the loaded face identity_v1/L2_0001 and its 2 face edits',
               'face.start_from: your 3 face edits are kept',
               'face.start_from: the face already starts from the start pool; your 3 face edits are kept']
        for n in bad:
            with self.subTest(n[:70]):
                with self.assertRaises(CueError):
                    replaced_edits([n])
        ok = 'face.start_from: replaced 3 face edits (cg.doc.undo(cells=1) brings them back)'
        with self.assertRaises(CueError):
            replaced_edits([ok, ok.replace('3', '2')])
        with self.assertRaises(CueError):
            replaced_edits([ok, None])

    def test_a_fit_note_or_reply_that_disagrees_is_refused(self):
        note = ('face.fit_measured: cleared 2 face deltas (the fit replaces them; mixes stay; cg.doc.undo(cells=1) '
                'brings them back)')
        text = ('face.fit_measured: the head moved 0.33 mm (p95) from the face before this call; cleared 2 face '
                'deltas; residual ...')
        self.assertEqual(cleared_deltas([note], {'cleared_deltas': 2, 'text': text}), 2)
        self.assertEqual(cleared_deltas([], {'cleared_deltas': 0, 'text': text.replace('cleared 2', 'cleared 0')}), 0)
        for notes, reply in (([note], {'cleared_deltas': 1, 'text': text.replace('cleared 2', 'cleared 1')}),
                             ([], {'cleared_deltas': 2, 'text': text}),
                             ([note], {'cleared_deltas': 2, 'text': text.replace('cleared 2', 'cleared 3')}),
                             ([note], {'cleared_deltas': 2.0, 'text': text}),
                             ([note], {'cleared_deltas': True, 'text': text}),
                             ([note], {'text': text}),
                             ([note], {'cleared_deltas': -1, 'text': text}),
                             ([note], 'not a dict'),
                             ([note.replace('mixes stay', 'mixes go')], {'cleared_deltas': 2, 'text': text}),
                             ([note, note], {'cleared_deltas': 2, 'text': text})):
            with self.subTest(notes=len(notes), reply=str(reply)[:60]):
                with self.assertRaises(CueError):
                    cleared_deltas(notes, reply)

    def test_the_patterns_are_the_servers_own_forms(self):
        """The sources still write the forms the reader pins (a changed form must change the reader with it)."""
        with open(os.path.join(PRIM, 'proto', 'server.py')) as f:
            proto = f.read()
        with open(os.path.join(os.path.dirname(TESTS), 'backend.py')) as f:
            backend = f.read()
        self.assertIn("f'face.start_from: the face already starts from the start pool; your '", proto)
        self.assertNotIn('face.start_from: replaced {n} face edits', proto)
        self.assertIn("f'{name}: cleared {len(doc.face_ops)} face deltas (the fit replaces them; mixes stay; '", proto)
        self.assertIn("(f'face.start_from: replaced the loaded face {face} and its {n} face edits '", backend)
        self.assertIn("f'face.start_from: replaced the loaded face {face} (cg.doc.undo(cells=1) brings it back)'",
                      backend)


class Cases:
    WORLD = None
    REPLY = False                         # the fit's reply carries cleared_deltas

    def res(self):
        return results(self.WORLD)

    def test_every_case_reads_its_expected_count(self):
        for name, r in self.res().items():
            with self.subTest(name):
                self.assertIsNone(r['refused'], 'the pinned reader refused the record')
                self.assertEqual(r['n'], CASES[name][2])
                self.assertIs(type(r['n']), int)

    def test_the_undo_brings_back_what_the_count_says(self):
        for name, r in self.res().items():
            with self.subTest(name):
                if r['n']:
                    self.assertEqual(r['undo_n'], r['n'])
                    self.assertEqual(r['before'], r['n'])

    def test_the_same_start_keeps_the_edits(self):
        r = self.res()['same_start_after_3_edits']
        self.assertEqual(r['form'], 'kept')
        self.assertEqual(r['edits_after'], 3)

    def test_the_start_forms(self):
        r = self.res()
        self.assertEqual(r['restart_after_fit_and_1_delta']['form'], 'kept')
        self.assertIsNone(r['first_start']['form'])
        self.assertIsNone(r['restart_after_0_edits']['form'])

    def test_the_fit_replies(self):
        for name, r in self.res().items():
            if CASES[name][1][0] != FIT:
                continue
            with self.subTest(name):
                if self.REPLY:
                    self.assertEqual(r['reply_n'], CASES[name][2])
                else:
                    self.assertIsNone(r['reply_n'])


class Proto(Cases, unittest.TestCase):
    WORLD = 'proto'


class Sim2World(Cases, unittest.TestCase):
    WORLD = 'sim2'
    REPLY = True


@unittest.skipUnless(v2_ok(), V2_WHY)
class Real(Cases, unittest.TestCase):
    WORLD = 'real'
    REPLY = True

    def test_load_face_reads_backend_s_form(self):
        r = self.res()
        self.assertEqual(r['load_then_start_bare']['form'], 'loaded_bare')
        self.assertEqual(r['load_then_start_after_2_edits']['form'], 'loaded')
        self.assertEqual(r['load_then_start_after_2_edits']['n'], 2)

    def test_the_authority_is_the_m1_one(self):
        fa = face_authority()
        self.assertIsInstance(fa, B.FaceAuthority)
        for f in DELTAS:
            self.assertIn(f[len('face.adjust_'):], fa.controls())


@unittest.skipUnless(v2_ok(), V2_WHY)
class Parity(unittest.TestCase):
    def test_real_equals_sim2_equals_proto(self):
        real, sim2, proto = results('real'), results('sim2'), results('proto')
        self.assertEqual(set(sim2), set(proto))
        self.assertEqual(set(real) - set(sim2), {n for n, c in CASES.items() if c[3]})
        for name in sim2:
            with self.subTest(name):
                self.assertEqual(real[name]['n'], sim2[name]['n'])
                self.assertEqual(sim2[name]['n'], proto[name]['n'])
                self.assertEqual(real[name]['form'], sim2[name]['form'])
                self.assertEqual(sim2[name]['form'], proto[name]['form'])
                self.assertEqual(real[name]['reply_n'], sim2[name]['reply_n'])     # G1: both fit replies


class SimParity(unittest.TestCase):
    """Without the D: data: Sim2 still equals the prototype case by case."""

    def test_sim2_equals_proto(self):
        sim2, proto = results('sim2'), results('proto')
        self.assertEqual(set(sim2), set(proto))
        for name in sim2:
            with self.subTest(name):
                self.assertEqual((sim2[name]['n'], sim2[name]['form']), (proto[name]['n'], proto[name]['form']))


if __name__ == '__main__':
    unittest.main(verbosity=2)
