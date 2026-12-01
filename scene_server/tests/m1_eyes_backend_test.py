"""P5 backend-level tests of the eyes part (the backend-turn patch: backend.py, episode.py, proto server.py's
REPLAY_CALLS line). P5 PREREG draft 2 §8.1b (BK-1 .. BK-9). chargen scene_server, 15 Nov 2026. Plain Python, no
Blender (worker=None: the authority side and the rebuild's replay); reads D: (face data, the pattern index).

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_eyes_backend_test.py

BK-4 is phase 2 Q1's must: the world.* slot leaves the replay document's program and scene key unchanged, while gen
and the eyes spec key change. Start draws: N5's topo / eyes-built cases (BK-8). On the rebase over P6's commit
: BK-11 .. BK-13, the 12:59 must's start row (eyes.set_sclera_brightness at its api default in every
eyes-built start, no iris row) and its START_DRAWS carry through a build script; BK-11 is also "skipping eyes moves no
other part's draw". Seeds: 20261556 with episode ids "p5_bk1N_kkkk" (P5 block).
"""
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import unittest

TESTS = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(TESTS)
ROOT = os.path.dirname(SS)
sys.path.insert(0, TESTS)
if ROOT not in sys.path:
    sys.path.append(ROOT)
from m0_common import B, S, SD, Driver, data_ok, new_server, snapshot  # noqa: E402
from prim import eyes as E  # noqa: E402
from testneeds import dir_reason, needs_modules  # noqa: E402

# m0_common.data_ok's two files: the face model of the MetaHuman library and the face controls built from it
FACE_DATA = '; '.join(r for r in (
    dir_reason('CHARGEN_MH_LIB', B.MH_LIB, 'the MetaHuman library', ('face_model_presets.npz',)),
    dir_reason('CHARGEN_E2_OUT', B.E2_OUT, 'the face controls built from the MetaHuman library',
               ('controls_anchored.npz',))) if r) or 'needs the MetaHuman library and the face controls built from it'

PATTERNS_DIR = os.path.join(B.MH_LIB, 'eyes', 'patterns')
HAVE_TABLE = os.path.isfile(os.path.join(PATTERNS_DIR, E.INDEX_FILE))
START = ('face.start_from', {})
ROW_CALLS = [('eyes.set_iris_melanin', {'od550': 2.5}), ('eyes.set_iris_pheomelanin', {'share': 0.4}),
             ('eyes.set_iris_scatter', {'strength': 1.5, 'power': 2.0}),
             ('eyes.set_iris_ring', {'od550': 1.0, 'radius_share': 0.5}),
             ('eyes.set_limbal_ring', {'width_share': 0.2, 'strength': 0.3}),
             ('eyes.set_iris_pattern', {'pattern': 'Iris003', 'rotation_deg': 45.0}),
             ('eyes.set_iris_texture', {'fibre_contrast': 1.4, 'radial_keep': 0.3}),
             ('eyes.set_sclera_brightness', {'gain': 1.1})]


def eyes_server(mode='generator', built=('face', 'eyes')):
    return new_server(built=built, mode=mode, patterns_dir=PATTERNS_DIR)


def replay_server(b_live, gen):
    """A fresh replay server as rebuild() makes one (worker None), sharing the live backend's face authority."""
    b = B.BlenderBackend(face=b_live.face, mode='rebuild', template=b_live.template, built=b_live.built,
                         patterns_dir=b_live.patterns_dir, gen=gen)
    s = S.Server(b, budget=0, publish=False, replay=True)
    b.bind(s)
    return s, b


@unittest.skipUnless(data_ok(), FACE_DATA)
class Topo(unittest.TestCase):
    def test_bk1_topo_sends_no_eyes_and_refuses_eye_calls(self):
        """BK-1: default_built is the face on topo and face + eyes on the MetaHuman template; a topo backend
        sends no eyes spec, refuses every eye row with NOT_ON_TEMPLATE and the pupil with the tier1 text; a refused
        call changes nothing."""
        self.assertEqual(B.default_built({'kind': 'topo'}), ('face',))
        self.assertEqual(B.default_built({'kind': 'mh'}), ('face', 'eyes', 'skin'))      # P6's skin beside the eyes
        self.assertEqual(B.default_built(None), ('face',))
        bt = B.BlenderBackend(face=None, template={'kind': 'topo', 'face': 'L2_1048'})
        self.assertEqual(bt.built, {'face'})
        self.assertIsNone(bt.patterns_dir)
        s, b = new_server()
        d = Driver(s)
        d.cell([START])
        self.assertNotIn('eyes', b.specs())
        for n, kw in ROW_CALLS:
            before = snapshot(s)
            r = d.one(n, **kw)
            self.assertEqual(r.get('error'), E.NOT_ON_TEMPLATE.format(name=n), n)
            self.assertEqual(snapshot(s)[:2], before[:2], n)
        r = d.one('eyes.set_pupil_diameter', mm=4.0)
        self.assertEqual(r.get('error'), E.PUPIL_REFUSAL)
        self.assertEqual(b.find(E.FIND_KIND, 'iris'), [])
        self.assertIsNone(b.catalogue(E.FIND_KIND))


@unittest.skipUnless(data_ok(), FACE_DATA)
class EyesBuilt(unittest.TestCase):
    def setUp(self):
        # review NIT 6, Q11's rule: with the MetaHuman library present, a missing pinned index fails
        self.assertTrue(HAVE_TABLE, f'the pinned iris pattern index is missing: {E.INDEX_FILE}')

    def test_bk2_rows_reply_none_and_spec_follows_the_document(self):
        """BK-2 (S-13): with eyes built every iris row's reply is None and specs()['eyes'] is prim/eyes.eyes_spec of
        the document; the pupil is refused with exactly the text api.json's tier1 field quotes."""
        self.assertEqual(sorted(n for n, _ in ROW_CALLS), sorted(E.ROWS))
        s, b = eyes_server(mode='agent')
        d = Driver(s)
        d.cell([START])
        for n, kw in ROW_CALLS:
            r = d.one(n, **kw)
            self.assertNotIn('error', r, (n, r))
            self.assertIsNone(r['ok'], n)
        sp = b.specs()['eyes']
        self.assertEqual(sp, E.eyes_spec(s.doc.slots, b.gen, E.load_table(PATTERNS_DIR)))
        self.assertEqual(sp['iris']['pattern'], 'Iris003')
        self.assertEqual(sp['iris']['melanin'], 2.5)
        before = snapshot(s)
        r = d.one('eyes.set_pupil_diameter', mm=4.0)
        self.assertEqual(r.get('error'), E.PUPIL_REFUSAL)
        self.assertEqual(snapshot(s)[:2], before[:2])
        with open(os.path.join(ROOT, 'design', 'primitives', 'api.json')) as f:
            api = json.load(f)
        pupil = [p for p in api['primitives'] if p.get('name') == 'eyes.set_pupil_diameter']
        self.assertEqual(len(pupil), 1)
        self.assertEqual(pupil[0]['tier1'], f'not built until M1b: refused with "{E.PUPIL_REFUSAL}"')

    def test_bk3_control_op(self):
        """BK-3: set_eye_occlusion is the generator's control op: refused in agent mode and on a backend without
        eyes; values refused out of range, never clamped (gen unchanged); a partial call keeps the other value;
        gen and the eyes spec key change, the program and the scene key do not; a defaults-only call equals none."""
        s, b = eyes_server()
        Driver(s).cell([START] + ROW_CALLS[:2])
        d0 = b.digests()
        prog, sk = s.doc.program(SD.CHAR_NS), s.scene.key()
        R = S.Refused
        for bad in ({'top_strength': 1.5}, {'bottom_strength': -0.1}, {'top_strength': 'x'},
                    {'top_strength': float('nan')}, {'top': 0.5}, {}):
            with self.assertRaises(R, msg=repr(bad)):
                b.set_eye_occlusion(bad)
            self.assertNotIn(E.GEN_KEY, b.gen)
        v = b.set_eye_occlusion({'top_strength': 0.0})
        self.assertEqual(v, {'top_strength': 0.0, 'bottom_strength': 0.25})
        self.assertEqual(b.gen[E.GEN_KEY], v)
        d1 = b.digests()
        self.assertEqual(d1['gen'][E.GEN_KEY], v)
        self.assertNotEqual(d1['spec_keys']['eyes'], d0['spec_keys']['eyes'])
        self.assertEqual(d1['spec_keys']['face'], d0['spec_keys']['face'])
        self.assertEqual((s.doc.program(SD.CHAR_NS), s.scene.key()), (prog, sk))
        b.set_eye_occlusion({'bottom_strength': 0.5})
        self.assertEqual(b.gen[E.GEN_KEY], {'top_strength': 0.0, 'bottom_strength': 0.5})
        b.set_eye_occlusion(dict(E.OCC_DEFAULT))
        self.assertNotIn(E.GEN_KEY, b.gen)
        self.assertEqual(b.digests(), d0)
        sa, ba = eyes_server(mode='agent')
        with self.assertRaisesRegex(R, 'not available to the agent'):
            ba.set_eye_occlusion({'top_strength': 0.1})
        st, bt = new_server(mode='generator')
        with self.assertRaisesRegex(R, 'not built on this template'):
            bt.set_eye_occlusion({'top_strength': 0.1})

    def test_bk4_replay_slot_leaves_program_and_scene_key(self):
        """BK-4 (phase 2 Q1 must): the rebuild replays gen's occlusion through REPLAY_CALLS; its document gets the
        world.* slot, yet the program and the scene key equal the live ones and a replay without the call, while
        gen and the eyes spec key carry the change."""
        s, b = eyes_server()
        Driver(s).cell([START] + ROW_CALLS)
        b.set_eye_occlusion({'top_strength': 0.3, 'bottom_strength': 0.0})
        same, detail, text = s.verify_replay()
        self.assertTrue(same, detail)
        rb = b.rebuild(text)
        self.assertNotIn('error', rb)
        live = b.digests()
        self.assertEqual(rb['program'], s.doc.program(SD.CHAR_NS))
        self.assertEqual(rb['scene_key'], s.scene.key())
        self.assertEqual(rb['digests']['gen'], live['gen'])
        self.assertEqual(rb['digests']['spec_keys'], live['spec_keys'])
        calls = SD.parse_program(text)
        self.assertNotIn(E.OCC_CALL, [n for n, _ in calls])              # the file never carries the world call
        out = {}
        for tag, occ in (('with', b.gen[E.GEN_KEY]), ('without', None)):
            gen = {k: v for k, v in b.gen.items() if k != E.GEN_KEY}
            s2, b2 = replay_server(b, gen)
            tok = s2.attach('replay')
            s2.begin('replay', client=tok)
            if occ is not None:
                r = s2.handle(E.OCC_CALL, dict(occ), client=tok)
                self.assertNotIn('error', r, r)
            for n, kw in calls:
                r = s2.handle(n, kw, client=tok)
                self.assertNotIn('error', r, (n, r))
            s2.end(True)
            b2.update_face()
            out[tag] = {'slot': (E.OCC_CALL, ()) in s2.doc.slots, 'program': s2.doc.program(SD.CHAR_NS),
                        'scene_key': s2.scene.key(), 'gen': dict(b2.gen),
                        'eyes_key': b2.digests()['spec_keys']['eyes']}
        self.assertTrue(out['with']['slot'])
        self.assertFalse(out['without']['slot'])
        self.assertEqual(out['with']['program'], out['without']['program'])
        self.assertEqual(out['with']['scene_key'], out['without']['scene_key'])
        self.assertNotEqual(out['with']['gen'], out['without']['gen'])
        self.assertNotEqual(out['with']['eyes_key'], out['without']['eyes_key'])
        self.assertEqual(out['with']['eyes_key'], live['spec_keys']['eyes'])

    def test_bk5_replay_never_clamps(self):
        """BK-5: on a replay server an out-of-range or malformed world.set_eye_occlusion is refused (never clamped
        with a note) and changes nothing; an in-range partial call keeps the other default."""
        s, b = eyes_server()
        Driver(s).cell([START])
        s2, b2 = replay_server(b, {})
        tok = s2.attach('replay')
        s2.begin('replay', client=tok)
        for bad in ({'top_strength': 1.5, 'bottom_strength': 0.2}, {'top_strength': -1e-9},
                    {'bottom_strength': 'high'}, {'top_strength': 0.5, 'extra': 1}):
            before = snapshot(s2)
            r = s2.handle(E.OCC_CALL, bad, client=tok)
            self.assertIn('error', r, bad)
            self.assertEqual(snapshot(s2), before, bad)
            self.assertNotIn(E.GEN_KEY, b2.gen, bad)
        r = s2.handle(E.OCC_CALL, {'top_strength': 0.5}, client=tok)
        self.assertNotIn('error', r, r)
        self.assertEqual(b2.gen[E.GEN_KEY], {'top_strength': 0.5, 'bottom_strength': 0.25})
        s2.end(True)

    def test_bk6_agent_endpoint_still_refuses(self):
        """BK-6: REPLAY_CALLS opens world.set_eye_occlusion to replay servers only; the agent endpoint refuses it with
        the proto's words and nothing changes."""
        self.assertIn(E.OCC_CALL, S.REPLAY_CALLS)
        self.assertEqual(sorted(S.REPLAY_ARGS[E.OCC_CALL]), sorted(E.OCC_ARGS))
        s, b = eyes_server(mode='agent')
        d = Driver(s)
        d.cell([START])
        before = snapshot(s)
        r = d.one(E.OCC_CALL, top_strength=0.5)
        self.assertEqual(r.get('error'), f'{E.OCC_CALL} is not available to the agent')
        self.assertEqual(snapshot(s)[:2], before[:2])
        self.assertNotIn(E.GEN_KEY, b.gen)

    @needs_modules(('jinja2', 'tokenizers'))          # make_example (Sim2) imports both
    def test_bk7_find_is_sim2s(self):
        """BK-7: find('iris_pattern', q) equals Sim2's sim2_find for the same names and query."""
        import make_example
        s, b = eyes_server(mode='agent')
        self.assertEqual(b.catalogue(E.FIND_KIND), list(E.PATTERNS))
        for q in ('', 'iris', 'Iris003', 'iris 7', 'blue', 'IRIS00'):
            self.assertEqual(b.find(E.FIND_KIND, q), make_example.sim2_find(E.FIND_KIND, q), q)

    def test_bk8_start_rows_follow_built(self):
        """BK-8 (N5, backend level): a topo backend draws no iris rows; an eyes-built backend draws draw_iris's 6."""
        st, bt = new_server()
        self.assertEqual(bt.start_iris_rows(20261555, 'p5_bk8_0000', 'T2_medium'), [])
        s, b = eyes_server()
        self.assertEqual(b.start_iris_rows(20261555, 'p5_bk8_0000', 'T2_medium'),
                         E.draw_iris(20261555, 'p5_bk8_0000', 'T2_medium'))

    def test_bk9_episode_control_routes(self):
        """BK-9: Episode.control's set_eye_occlusion reaches the backend (no worker: the Episode object is made
        without __init__); an agent-mode backend refuses it."""
        import episode as EP
        s, b = eyes_server()
        ep = EP.Episode.__new__(EP.Episode)
        ep.backend = b
        out = ep.control({'op': 'set_eye_occlusion', 'id': 7, 'top_strength': 0.1})
        self.assertEqual(out, {'top_strength': 0.1, 'bottom_strength': 0.25})
        self.assertEqual(b.gen[E.GEN_KEY], out)
        s2, b2 = eyes_server(mode='agent')
        ep.backend = b2
        with self.assertRaises(S.Refused):
            ep.control({'op': 'set_eye_occlusion', 'top_strength': 0.1})



@unittest.skipUnless(data_ok(), FACE_DATA)
class TableUnreadable(unittest.TestCase):
    def test_bk10_no_pinned_table_refuses_every_eye_call(self):
        """BK-10 (review SHOULD 1): an eyes-built backend whose pattern table cannot be read, on (a) an empty
        patterns folder and (b) a synthetic index whose sha256 is not the pinned one, refuses all 8 rows (the
        sclera row and set_iris_pattern('own') included) with the fixed text and no path, leaves the document as it
        was, and refuses specs() and find('iris_pattern') (kills R-03's {} fallback and R-17's dropped call-time
        spec)."""
        calls = ROW_CALLS + [('eyes.set_iris_pattern', {'pattern': 'own'})]
        self.assertEqual(sorted({n for n, _ in calls}), sorted(E.ROWS))
        for case in ('empty', 'wrong_sha'):
            d0 = tempfile.mkdtemp(prefix='p5bk10-', dir=os.environ.get('TMPDIR') or '/var/tmp')
            self.addCleanup(shutil.rmtree, d0, True)
            if case == 'wrong_sha':
                with open(os.path.join(d0, E.INDEX_FILE), 'w') as f:
                    json.dump({'variants': {n: '0' * 64 for n in E.PATTERNS}}, f)
            s, b = new_server(built=('face', 'eyes'), mode='agent', patterns_dir=d0)
            d = Driver(s)
            d.cell([START])
            for n, kw in calls:
                before = snapshot(s)
                r = d.one(n, **kw)
                err = r.get('error') or ''
                self.assertRegex(err, '^' + re.escape(n) + r': the iris pattern table could not be read on this '
                                 r'server \(ref d\d+\)$', (case, n, kw))
                self.assertNotIn('/', err, (case, n))
                self.assertNotIn(E.INDEX_FILE, err, (case, n))
                self.assertEqual(snapshot(s)[:2], before[:2], (case, n))
            with self.assertRaises(S.Refused, msg=case) as cm:
                b.specs()
            self.assertRegex(str(cm.exception), r'^materialize: the iris pattern table could not be read on this '
                             r'server \(ref d\d+\)$')
            with self.assertRaises(S.Refused, msg=case) as cm:
                b.find(E.FIND_KIND, '')
            self.assertRegex(str(cm.exception), r'^find: the iris pattern table could not be read on this server '
                             r'\(ref d\d+\)$')


SEED = 20261556
EYE_ROW = ('eyes.set_sclera_brightness', {'gain': 1.0})
MH = {'kind': 'mh', 'char': 'x', 'id': 'mh:x'}
# m1_skin_start_test.PINNED[0]: P6's start for (seed, id) with no task calls, on a backend that builds skin (re-pinned
# with it when a build's start began to draw its texture from prim/skin.START_TEXTURES; see there)
P6_PIN = (20261454, 'p6-n5-a', 'd44a463979ce90dd842e6e1f405d6f285144eb17cadc438a745ce1365840d4b3')
# P6b moved both texts: the per-call carry names the kept rows ("them"/"it"), and skin keeps its default offset row
KEPT_EYES = "the start's eyes.set_sclera_brightness was kept (the script did not set it)"
KEPT_SKIN = ("the start's skin.set_texture, skin.set_tone and skin.set_tone_offset were kept (the script did not set "
             "them)")
DEFAULTS = ['skin.set_tone_offset', 'eyes.set_sclera_brightness']     # P6b's one record form: every default row


def p6_view(out):
    """P6b: start_calls' output without the rows set at their api defaults (rec['defaults']) and its 'defaults' key:
    the view P6's N5 pin holds on (m1_skin_start_test.legacy; P6b's one record form replaces 'eyes' {defaulted})."""
    calls, rec = out
    dflt = set(rec.get('defaults', ()))
    return [c for c in calls if c[0] not in dflt], {k: v for k, v in rec.items() if k != 'defaults'}


def sha(out):
    return hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()


def sim2_episode(built):
    """An Episode without a worker (m1_skin_start_test.fake_episode, with this built set): the real start / begin /
    call / end code on a Sim2 server."""
    import types
    import episode as EP
    import make_example as ME
    ep = EP.Episode.__new__(EP.Episode)
    ep.server = S.Server(ME.Sim2(seed=3), budget=10, publish=False)
    ep.backend = types.SimpleNamespace(commit_checks=(), built=frozenset(built))
    ep._end = ep.server.end
    ep.server.end = ep.end
    ep.tok = ep.server.attach('control')
    ep.start_info = None
    return ep


def real_episode(built, template):
    """Episode.start on a real BlenderBackend and proto Server (m1_skin_start_test's real_episode; no worker)."""
    import episode as EP
    s, b = new_server(worker=None, built=built, template=template)
    ep = EP.Episode.__new__(EP.Episode)
    ep.server, ep.backend = s, b
    ep._end = s.end
    s.end = ep.end
    ep.tok = s.attach('control')
    ep.start_info = None
    return ep


def script(ep, calls, label='build.py'):
    """A build-script cell (the harness's `python build.py`): a fresh Document from its first call."""
    ep.server.begin(label, script=True, client=ep.tok)
    out = [ep.server.handle(n, dict(kw), client=ep.tok) for n, kw in calls]
    return out, ep.end(True)


def eye_rows(ep):
    return ep.server.doc.program(('eyes',))


class StartCarry(unittest.TestCase):
    """The 12:59 must for R3a: every start of an episode that builds the eyes sets eyes.set_sclera_brightness
    (at its api default unless the task sets it) and no iris row; START_DRAWS['eyes'] keeps it through a build
    script that does not set eyes (15:02, the same failure class as P6's MUST 1); one that sets eyes replaces it."""

    def test_bk11_start_calls_set_the_sclera_row(self):
        """BK-11: start_calls adds the sclera row after skin's when the eyes are built, records it, and changes
        nothing else: P6's pinned start is byte-equal without eyes and under the eyes row; a task's own sclera row is
        kept and not defaulted; a malformed built set is refused."""
        import episode as EP
        self.assertGreaterEqual(int(EP.VERSION.rsplit('_v', 1)[1]), 2)      # P5's v2 (P3's rebase: v3, its env rows)
        self.assertEqual(EP.EYES_START, ('eyes.set_sclera_brightness',))
        self.assertEqual({k: v for k, v in EP.START_DRAWS.items() if k != 'env'},     # env: P3's rebase
                         {'skin': EP.SKIN_START, 'eyes': EP.EYES_START})
        seed, eid, pin = P6_PIN
        self.assertEqual(sha(p6_view(EP.start_calls(seed, eid, built=('face', 'skin')))), pin)     # P6b: the view
        calls, rec = EP.start_calls(seed, eid, built=B.default_built(MH))
        self.assertEqual(calls[-1], EYE_ROW)
        self.assertEqual(sha(p6_view((calls, rec))), pin)
        self.assertEqual((rec['defaults'], rec['explicit'], 'eyes' in rec), (DEFAULTS, [], False))   # P6b: one form
        task = [START, ('env.add_light', {'kind': 'area'})]
        for k in range(4):
            eid = f'p5_bk11_{k:04d}'
            for base in (('face',), ('face', 'skin')):
                off = EP.start_calls(SEED, eid, task, built=base)
                on = EP.start_calls(SEED, eid, task, built=base + ('eyes',))
                self.assertNotIn('eyes.set_sclera_brightness', off[1]['defaults'])   # without eyes: P6's record
                self.assertEqual(on[0], off[0] + [EYE_ROW], (eid, base))   # skipping eyes moves no other call
                self.assertEqual(on[1], dict(off[1], defaults=off[1]['defaults'] + ['eyes.set_sclera_brightness']))
                self.assertEqual([n for n, _ in on[0] if n.startswith('eyes.')], ['eyes.set_sclera_brightness'])
        mine = [START, ('eyes.set_sclera_brightness', {'gain': 0.9})]       # the task's own row is the task's
        calls, rec = EP.start_calls(SEED, 'p5_bk11_x', mine, built=('face', 'eyes'))
        self.assertEqual((calls, rec['defaults'], rec['explicit']), (mine, [], ['eyes.set_sclera_brightness']))
        with self.assertRaises(ValueError):
            EP.start_calls(SEED, 'p5_bk11_x', built=('face', 'eyes', 3))

    @needs_modules(('jinja2', 'tokenizers'))          # sim2_episode imports make_example (Sim2), which imports both
    def test_bk12_a_build_script_keeps_or_replaces_the_sclera_row(self):
        """BK-12 (Sim2): the start writes the sclera row; a build script with no eyes rows keeps it byte-equal and
        says so (beside skin's note); one that sets the sclera row replaces it; one that sets any other eye row keeps
        the sclera row (P6b's per-call carry, ruled 15:02; under P6's namespace rule it replaced the eyes namespace);
        a start without eyes writes and keeps no eye row."""
        ep = sim2_episode(('face', 'eyes', 'skin'))
        info = ep.start(SEED, 'p5_bk12_0000', [START])
        self.assertEqual((info['defaults'], 'eyes' in info), (DEFAULTS, False))      # P6b: one record form
        start = eye_rows(ep)
        self.assertEqual(start, [EYE_ROW])
        self.assertEqual([r for r in ep.start_rows if r[0].startswith('eyes.')], [EYE_ROW])
        for k in range(2):                                             # the same script twice: the row stays
            out, r = script(ep, [('face.start_from', {})])
            self.assertTrue(r['ok'], r)
            self.assertEqual(json.dumps(eye_rows(ep), sort_keys=True), json.dumps(start, sort_keys=True))
            self.assertIn(KEPT_EYES, r['notes'])
            self.assertIn(KEPT_SKIN, r['notes'])
        mine = [('eyes.set_sclera_brightness', {'gain': 0.9})]
        out, r = script(ep, [START] + mine)
        self.assertTrue(r['ok'], r)
        self.assertEqual(eye_rows(ep), mine)
        self.assertNotIn(KEPT_EYES, r['notes'])
        iris = [('eyes.set_iris_melanin', {'od550': 2.5})]
        out, r = script(ep, [START] + iris)
        self.assertTrue(r['ok'], r)
        self.assertEqual(sorted(eye_rows(ep)), sorted(iris + [EYE_ROW]))   # P6b: per call, the start's sclera row
        self.assertIn("eyes is back to the start's rows: eyes.set_sclera_brightness(gain=1.0); the previous "
                      "eyes.set_sclera_brightness(gain=0.9) was dropped (the script did not set it)", r['notes'])
        ep = sim2_episode(('face', 'skin'))
        info = ep.start(SEED, 'p5_bk12_0001', [START])
        self.assertNotIn('eyes.set_sclera_brightness', info['defaults'])    # P6b: one form (was: no 'eyes' key)
        out, r = script(ep, [START])
        self.assertTrue(r['ok'], r)
        self.assertEqual(eye_rows(ep), [])
        self.assertNotIn(KEPT_EYES, r['notes'])


@unittest.skipUnless(data_ok(), FACE_DATA)
class StartCarryReal(unittest.TestCase):
    def setUp(self):
        self.assertTrue(HAVE_TABLE, f'the pinned iris pattern index is missing: {E.INDEX_FILE}')

    def test_bk13_the_real_server_reads_the_sclera_row(self):
        """BK-13 (the must's reason): the real server refuses doc.get on an unset sclera row; after the start of an
        eyes-built episode on the MetaHuman template, doc.get reads 1.0, before and after a build script with no eyes
        rows, and the eyes spec equals the spec of a document without the row (the default is a no-op)."""
        s0, b0 = new_server(worker=None, built=('face', 'eyes'), template=MH)
        d = Driver(s0)
        d.cell([START])
        r = d.one('doc.get', call='eyes.set_sclera_brightness')
        self.assertIn('is not set', str(r.get('error') if isinstance(r, dict) else r))
        spec0 = b0.eyes_spec('test')
        ep = real_episode(('face', 'eyes'), MH)
        ep.start(SEED, 'p5_bk13_0000', [START])
        self.assertEqual(eye_rows(ep), [EYE_ROW])
        for k in range(2):
            out, _ = ep.cell([('doc.get', {'call': 'eyes.set_sclera_brightness'})])
            self.assertEqual(out[0].get('ok'), {'gain': 1.0}, out)
            self.assertEqual(ep.backend.eyes_spec('test'), spec0)
            if k == 0:
                out, r = script(ep, [START])
                self.assertTrue(r['ok'], r)
                self.assertIn(KEPT_EYES, r['notes'])


if __name__ == '__main__':
    unittest.main()
