"""api.json's words for face.fit_measured, face.start_from, the face.adjust_* calls and conventions.face_guards say what
the code computes (post-E7 queue items e and f and WP1's proto queue item (b); WP1 rulings notes 3 and 5; proto-gates
fix round 1), and the generated cheat sheets and library carry them (api_build.py, then proto_build.py).

  FitReturns      face.fit_measured's returns field is api_build.py's FIT_RETURNS (read by AST: no import, no D: read)
                  and starts with exactly the reply's keys, {ok, moved_mm_p95, quality, cleared_deltas, text}:
                  proto/fit_reply.py's KEYS and (when scene_server/ is beside design/) the keys of backend.py
                  FaceAuthority.fit_report's returned dict, read by AST; its facts are the code's: the rounding is
                  fit_reply.round2's, "from the face before this call" is the phrase the reply's text prints, the
                  features are the arguments' fixed order (fit_reply.OBSERVED) and 24,049 is backend.py's head vertex
                  count; it names no Sim2 (R1-N6). The notes promise no guard-scaling note, carry the real server's
                  rehearsal counts (R1-N14) and end with api_build.py's FIT_SIM2_NOTE: Sim2's 39 modelled values
                  (len(sim2_face)), its uncalibrated numbers, no refusal of a fitted face, and pre-checks on
                  mechanics only
  StartFromDoc    face.start_from's doc starts with its pinned first sentence, which names the start table's pool
                  (api_build.py's START_POOL_WORDS; facelib's identity_v21 start pins n_faces and held_back_absent,
                  read by AST when scene_server/ is here), never "1,200"; it returns {ok}, as both servers do (the
                  reply value is None, and the notes say so); the warning it quotes is the one the server prints
  AdjustReturns   the 36 face.adjust_* calls return {ok}: the proto replies None to them on Sim2 under both rule sets
                  and on the test sim
  FaceGuards      conventions.face_guards says what is built before the M1 plan: the real server's refusal text and
                  G2's bound as placed_guard.py and backend.py have them (AST and source reads, when scene_server/ is
                  here), no guard warning on the real server (its face_note returns None), Sim2's own d2 warning
                  bound, and no scale-back in the built part
  Generated       proto/chargen/face.py's docstrings are api.json's docs (proto_build.py ran after api_build.py); no
                  cheat sheet or library head says faces are "scaled back" (no server scales a face back); each cheat
                  sheet's start_from line is exactly the signature, the sheet's separator and the doc's first sentence

Nothing here imports scene_server/ or reads D:."""
import ast
import inspect
import json
import math
import os
import re
import sys
import unittest

from common import HERE, PROTO, Local, S, TestSim

ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.append(ROOT)
from testneeds import needs_modules  # noqa: E402
needs_sim2 = needs_modules(('jinja2', 'tokenizers'))         # the tests that import make_example (Sim2), which imports both
SCENE = os.path.join(ROOT, 'scene_server')
KEYS = ['ok', 'moved_mm_p95', 'quality', 'cleared_deltas', 'text']
START_FIRST = ('Reset the face to the mean face of the start pool of the 1,199 v2.1 faces (L2_0865 held back); '
               'fit_measured is then centred on this face')


def api():
    with open(os.path.join(HERE, 'api.json'), encoding='utf-8') as f:
        return {p['name']: p for p in json.load(f)['primitives']}


def api_all():
    with open(os.path.join(HERE, 'api.json'), encoding='utf-8') as f:
        return json.load(f)


def read(*rel):
    with open(os.path.join(*rel), encoding='utf-8') as f:
        return f.read()


def scene_tree(case, name):
    p = os.path.join(SCENE, name)
    if not os.path.isfile(p):
        case.skipTest('scene_server/ is not beside design/ (a mutation copy): the real server is not here')
    return ast.parse(read(p))


def build_constant(name):
    """A module-level string constant of api_build.py, read by AST (api_build.py reads D: when imported)."""
    tree = ast.parse(read(HERE, 'api_build.py'))
    found = [n.value for n in tree.body if isinstance(n, ast.Assign)
             for t in n.targets if isinstance(t, ast.Name) and t.id == name]
    assert len(found) == 1, (name, len(found))
    return ast.literal_eval(found[0])


def module_constant(tree, name):
    found = [n.value for n in tree.body if isinstance(n, ast.Assign)
             for t in n.targets if isinstance(t, ast.Name) and t.id == name]
    assert len(found) == 1, (name, len(found))
    return ast.literal_eval(found[0])


class FitReturns(unittest.TestCase):
    def test_returns_head_is_the_reply_keys(self):
        import fit_reply as FR
        r = api()['face.fit_measured']['returns']
        self.assertTrue(r.startswith('{' + ', '.join(KEYS) + '}: '), r[:90])
        self.assertEqual(list(FR.KEYS), KEYS)
        head = r.split(':', 1)[0]
        for w in ('prior_d2', 'guard_scale', 'note'):
            self.assertNotIn(w, head)
        self.assertIn('prior_d2 and guard_scale are not returned', r)

    def test_returns_is_api_builds_string(self):
        """api.json was rebuilt from api_build.py: a hand edit of api.json, or an edit of FIT_RETURNS without a
        rebuild, fails here."""
        self.assertEqual(api()['face.fit_measured']['returns'], build_constant('FIT_RETURNS'))

    def test_returns_facts_are_the_codes(self):
        """The returns' facts come from the code, not from this test: the decimals and the -0.0 rule from
        fit_reply.round2, the "before" phrase from the text fit_reply.text_of prints, the features and their order
        from fit_reply.OBSERVED and api.json's own arguments (R1-N6)."""
        import fit_reply as FR
        r = api()['face.fit_measured']['returns']
        samples = (1.23456, -2.71828, 0.125, 3.14159, -0.004, 12.3456789)
        digits = [k for k in range(6) if all(FR.round2(x) == round(x, k) + 0.0 for x in samples)]
        self.assertEqual(digits[:1], [2])
        self.assertEqual(math.copysign(1.0, FR.round2(-0.004)), 1.0)
        self.assertIn(f'are rounded to {digits[0]} decimals and are never -0.0', r)
        m = re.search(r'mm \(p95\) ([^;]+);', FR.text_of(1.0, {}, 0))
        self.assertIsNotNone(m)
        self.assertEqual(m.group(1), 'from the face before this call')
        self.assertIn(f'how far the face moved (mm), {m.group(1)} to the fitted face', r)
        self.assertIn('on the face before this call (with its fit, mixes and deltas) and on the face after it', r)
        args = [a['name'] for a in api()['face.fit_measured']['args']]
        targets = [a[:-len('_mm')] for a in args if a.endswith('_mm') and not a.endswith('_se_mm')]
        self.assertEqual(targets, list(FR.OBSERVED))
        self.assertEqual(args, [f + '_mm' for f in FR.OBSERVED] + [f + '_se_mm' for f in FR.OBSERVED])
        self.assertIn(f"(all {len(FR.OBSERVED)}, in the arguments' fixed order, {FR.OBSERVED[0]} ... "
                      f"{FR.OBSERVED[-1]})", r)
        self.assertIn('cleared_deltas: the number of face deltas this call cleared (an int)', r)
        self.assertIn("never a render's measurement", r)
        self.assertNotIn('Sim2', r)                         # R1-N6: Sim2's differences are in the notes

    def test_returns_names_the_real_head_vertex_count(self):
        tree = scene_tree(self, 'backend.py')
        counts, head = module_constant(tree, 'MESH_COUNTS'), None
        for n in tree.body:
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Tuple) and \
                    [getattr(t, 'id', None) for t in n.targets[0].elts] == ['HEAD_MESH', 'EYE_L_MESH', 'EYE_R_MESH']:
                head = ast.literal_eval(n.value)[0]
        self.assertIsNotNone(head)
        self.assertIn(f'over the {counts[head]:,} head vertices of the two rest meshes',
                      api()['face.fit_measured']['returns'])

    def test_returns_head_is_the_real_servers_keys(self):
        tree = scene_tree(self, 'backend.py')
        fn = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'fit_report']
        self.assertEqual(len(fn), 1)
        lits = [n for n in ast.walk(fn[0]) if isinstance(n, (ast.Return, ast.Assign)) and isinstance(n.value, ast.Dict)]
        self.assertEqual(len(lits), 1)
        self.assertEqual([ast.literal_eval(k) for k in lits[0].value.keys], KEYS)
        # fit_reply v2: the one other key is the iris marker, added when the fit held the iris
        subs = [ast.unparse(n) for n in ast.walk(fn[0]) if isinstance(n, ast.Assign)
                and isinstance(n.targets[0], ast.Subscript)]
        self.assertEqual(subs, ['out[IRIS_KEY] = IRIS_HELD'])

    def test_notes_promise_no_guard_scaling(self):
        p = api()['face.fit_measured']
        self.assertNotIn('note reports guard scaling', p['notes'])
        self.assertIn('neither server scales a fit back or returns prior_d2', p['notes'])

    def test_notes_carry_the_real_rehearsal(self):
        """R1-N14: next to E16r's claim, the real server's rehearsal counts (rehearsal_reply.json)."""
        n = api()['face.fit_measured']['notes']
        self.assertIn('one fit helped on 83 of 120 exact and 57 of 120 noisy targets, and no reply number predicted '
                      'whether it helped (|r| <= 0.15)', n)
        self.assertLess(n.index('13-18 % below the start'), n.index('83 of 120 exact'))

    @needs_sim2
    def test_notes_say_how_sim2_differs(self):
        """R1-1, R1-2, R1-11: the notes end with api_build.py's FIT_SIM2_NOTE; its count of modelled values is
        sim2_face's, and it states the coordinator's ruling on pre-checks."""
        import make_example as ME
        n = api()['face.fit_measured']['notes']
        note = build_constant('FIT_SIM2_NOTE')
        self.assertTrue(n.endswith(note), n[-200:])
        self.assertIn(f'over its {len(ME.sim2_face({}))} modelled feature values (it has no mesh)', note)
        for words in ('never training data', 'the 3rd-largest feature change plus a tenth of its gap to the 2nd '
                      'largest', '0.00 when one feature changes, a tenth of the smaller change when two do',
                      'from its one start', 'not calibrated to the real scale',
                      'Sim2 never refuses a fitted face, range-end targets included',
                      'A pre-check may use Sim2 fit replies for shape, flow and tool-use mechanics only',
                      "no pre-check metric or decision may depend on Sim2's fit numbers"):
            self.assertIn(words, note)


class StartFromDoc(unittest.TestCase):
    def test_doc_names_the_start_tables_pool(self):
        d = api()['face.start_from']
        self.assertTrue(d['doc'].startswith(START_FIRST + '. '), d['doc'][:160])
        words = build_constant('START_POOL_WORDS')
        self.assertEqual(words, 'the 1,199 v2.1 faces (L2_0865 held back)')
        self.assertIn(words, START_FIRST)
        self.assertNotIn('1,200', d['doc'])
        self.assertNotIn('1,200', d['notes'])
        self.assertEqual(d['returns'], '{ok}')
        self.assertIn('the reply is {ok} on both servers (the value is None)', d['notes'])
        self.assertIn("WP1's post-E7 proto queue item (b)", d['notes'])          # R1-N1
        self.assertNotIn('queue item f', d['notes'])

    def test_the_words_are_facelibs_pins(self):
        tree = scene_tree(self, 'facelib.py')
        pins = []
        for n in ast.walk(tree):
            if isinstance(n, ast.Dict):
                ks = [k.value if isinstance(k, ast.Constant) else None for k in n.keys]
                v = dict(zip(ks, n.values))
                if 'n_faces' in v and 'held_back_absent' in v and 'rule' in v and \
                        ast.literal_eval(v['rule']) == 'start_v21_pool_mean':
                    pins.append((ast.literal_eval(v['n_faces']), ast.literal_eval(v['held_back_absent'])))
        self.assertEqual(len(pins), 1, pins)
        n, held = pins[0]
        doc = api()['face.start_from']['doc']
        self.assertIn(f'{n:,} v2.1 faces', doc)
        self.assertIn(f'({", ".join(held)} held back)', doc)

    @needs_sim2
    def test_the_proto_replies_none(self):
        import make_example as ME
        srv = S.Server(ME.Sim2(seed=3), budget=10)
        L = Local(srv)
        r, end = L.cell([('face.start_from', {})])
        self.assertIsNone(r[0]['ok'])
        srv.close()

    def test_the_real_server_replaces_only_the_fits_value(self):
        """bind()'s handle wrapper puts self._reply in the reply; backend.py sets it (to anything but None) only
        under an `if` on name == 'face.fit_measured', so start_from's reply is the proto's None there too."""
        tree = scene_tree(self, 'backend.py')

        def is_none(v):
            return isinstance(v, ast.Constant) and v.value is None

        def reply_target(t):
            if isinstance(t, (ast.Tuple, ast.List)):
                return any(reply_target(e) for e in t.elts)
            if isinstance(t, ast.Starred):
                return reply_target(t.value)
            return (isinstance(t, ast.Attribute) and t.attr == '_reply') or (
                isinstance(t, ast.Subscript) and isinstance(t.slice, ast.Constant) and t.slice.value == '_reply')

        def sets_reply(n):
            # P3 backend patch: every way of binding _reply to a value, not only `x._reply = v`:
            # tuple, list and starred targets, augmented and annotated assignment, x.__dict__['_reply'] = v, and
            # setattr / __setattr__ with the literal name '_reply'. Assigning None (the hook's reset) is not a setter.
            if isinstance(n, ast.Assign):
                return any(reply_target(t) for t in n.targets) and not is_none(n.value)
            if isinstance(n, ast.AugAssign):
                return reply_target(n.target)
            if isinstance(n, ast.AnnAssign):
                return reply_target(n.target) and n.value is not None and not is_none(n.value)
            if isinstance(n, ast.Call):
                f = n.func
                name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
                if name in ('setattr', '__setattr__'):
                    k = [i for i, a in enumerate(n.args) if isinstance(a, ast.Constant) and a.value == '_reply']
                    return bool(k) and not (k[0] + 1 < len(n.args) and is_none(n.args[k[0] + 1]))
            return False
        guarded = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.If) and any(isinstance(c, ast.Constant) and c.value == 'face.fit_measured'
                                             for c in ast.walk(n.test)):
                guarded |= {id(m) for b in n.body for m in ast.walk(b) if sets_reply(m)}
        setters = [n for n in ast.walk(tree) if sets_reply(n)]
        # P3 backend patch: env.set_hdri's reply is its manifest row's (x1_expected/p3.json), set only inside
        # mirror_set_hdri, which only env.set_hdri calls (MIRRORS); start_from's reply stays the proto's None.
        # Q27: exactly one more setter, inside the module-level mirror_set_hdri; one anywhere else fails.
        hdri = {id(m) for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == 'mirror_set_hdri'
                for m in ast.walk(f) if sets_reply(m)}
        self.assertLessEqual(len(hdri), 1)
        self.assertEqual(len(setters), 1 + len(hdri))
        self.assertEqual([id(n) for n in setters if id(n) not in guarded | hdri], [])

    @needs_sim2
    def test_a_second_start_keeps_the_edits(self):
        """One start pool: start_from takes no arguments, so a second start over face edits is the start the face
        already has; it changes nothing and the server says the edits are kept (the doc promises no other warning)."""
        import make_example as ME
        doc = api()['face.start_from']
        self.assertEqual(doc['args'], [])
        self.assertNotIn('warns', doc['doc'])
        srv = S.Server(ME.Sim2(seed=3), budget=10)
        L = Local(srv)
        L.cell([('face.start_from', {}), ('face.adjust_nose_length', {'delta_mm': 1.0}),
                ('face.adjust_brow_height', {'delta_mm': 1.0})])
        r, end = L.cell([('face.start_from', {})])
        self.assertIn('face.start_from: the face already starts from the start pool; your 2 face edits are kept '
                      '(doc.undo, reset_region or a new fit drop edits)', end['notes'])
        self.assertEqual(len(srv.doc.face_ops), 2)
        srv.close()


class AdjustReturns(unittest.TestCase):
    def test_every_adjust_returns_ok(self):
        """R1-7: api.json promises what both servers return to a face delta, {ok} (the value is None)."""
        P = api()
        adj = sorted(n for n in P if n.startswith('face.adjust_'))
        self.assertEqual(len(adj), 36)
        self.assertEqual({P[n]['returns'] for n in adj}, {'{ok}'})
        self.assertEqual(build_constant('ADJUST_RETURNS'), '{ok}')

    @needs_sim2
    def test_the_proto_replies_none_to_a_delta(self):
        """Sim2 under both rule sets and the test sim: a delta's reply value is None, clamped or not (the clamp is
        reported in the cell's notes, not in the reply)."""
        import make_example as ME
        P = api()
        for sim in [ME.Sim2(seed=4, rules=r) for r in ME.SIM2_RULE_SETS] + [TestSim()]:
            srv = S.Server(sim, budget=10)
            L = Local(srv)
            self.assertIsNone(L.one('face.start_from')['ok'])
            for n in ('face.adjust_nose_width', 'face.adjust_eye_height', 'face.adjust_lip_fullness',
                      'face.adjust_ear_height'):
                if n not in P:
                    continue
                big = P[n]['args'][0]['range'][1] * 3
                replies, end = L.cell([(n, {'delta_mm': 1.0}), (n, {'delta_mm': big})])
                self.assertTrue(end['ok'], end)
                self.assertEqual([r['ok'] for r in replies], [None, None], n)
                self.assertTrue(any(x.startswith(f'{n}: delta_mm ') and ' clamped to ' in x for x in end['notes']),
                                end['notes'])
            srv.close()


class FaceGuards(unittest.TestCase):
    def guards(self):
        fg = api_all()['conventions']['face_guards']
        self.assertTrue(fg.startswith('built (14 Nov): '), fg[:80])
        built, planned = fg.split(' Planned (M1, not built): ')
        return built, planned

    def test_the_built_part_comes_first_and_scales_nothing(self):
        """R1-8: the built behaviour comes first and promises no scale-back and no 'warn above' bound (those are the
        M1 plan's); the M1 plan follows it, as it was."""
        built, planned = self.guards()
        self.assertIn('no server scales an edit back', built)
        self.assertNotIn('scale', built.replace('no server scales an edit back', ''))
        self.assertNotIn('warn above', built)
        self.assertIn('The real server prints no guard warning (its face_note is None)', built)
        self.assertIn('"face: the edited face fails its guards (...); the call changed nothing"', built)
        self.assertTrue(planned.startswith('after every face edit: joint prior d2 over 23 features'), planned[:80])
        self.assertIn('warn above 68.5, scale the edit back to 105.9', planned)

    @needs_sim2
    def test_sim2s_own_warning_bound(self):
        import make_example as ME
        built, _ = self.guards()
        self.assertIn('Sim2: its 13-feature prior d2 above its pool p99 27.7', built)
        self.assertIn("'face: prior d2 {d2:.1f} is above the pool p99 27.7 (warning)' if d2 > 27.7",
                      inspect.getsource(ME.Sim2.face_note))
        self.assertEqual(len(ME.SIM2_OBS), 13)

    def test_the_real_texts_and_bounds(self):
        built, _ = self.guards()
        pg = scene_tree(self, 'placed_guard.py')
        self.assertIn(f'G2 a predicted blink edge ratio of at most {module_constant(pg, "G2_MAX")}', built)
        self.assertIn("PlacedGuardRefusal(f'the edited face fails its guards ({bad})')", read(SCENE, 'placed_guard.py'))
        src = read(SCENE, 'backend.py')
        self.assertIn("raise PlacedFaceRefusal(f'face: {e}; the call changed nothing') from None", src)
        self.assertIn("raise _refused()(f'face: {e}; the call changed nothing')", src)
        tree = scene_tree(self, 'backend.py')
        notes = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'face_note']
        self.assertEqual(len(notes), 1)
        body = notes[0].body
        self.assertEqual(len(body), 1)
        self.assertTrue(isinstance(body[0], ast.Return) and isinstance(body[0].value, ast.Constant) and
                        body[0].value.value is None)


class Generated(unittest.TestCase):
    def test_library_docstrings_are_api_docs(self):
        P = api()
        tree = ast.parse(read(PROTO, 'chargen', 'face.py'))
        doc = {n.name: (ast.get_docstring(n, clean=False) or '').split('\n')[0] for n in tree.body
               if isinstance(n, ast.FunctionDef)}
        for name in ('start_from', 'fit_measured', 'mix_region'):
            self.assertEqual(doc[name], P['face.' + name]['doc'].strip(), name)
        head = ast.get_docstring(tree, clean=False)
        self.assertNotIn('scaled back', head)
        self.assertIn('A face edit that would break the mesh is refused, and the call changes nothing.', head)

    def test_cheat_sheets_carry_the_words(self):
        """Each sheet's start_from line (the system prompt) is exactly the signature from api.json's arguments, the
        sheet's separator and the doc's first sentence, which StartFromDoc pins."""
        d = api()['face.start_from']
        first = d['doc'][:d['doc'].index('. ')]
        self.assertEqual(first, START_FIRST)
        sig = 'face.start_from(' + ', '.join(f"{a['name']}={'|'.join(a['range'])}" for a in d['args']) + ')'
        self.assertEqual(sig, 'face.start_from()')
        for sheet, pre, sep in (('cheatsheet.txt', 'cg.', '  # '), ('cheatsheet_xml.txt', '', ': ')):
            t = read(HERE, sheet)
            self.assertNotIn('scaled back', t, sheet)
            self.assertNotIn('1,200 L2', t, sheet)
            line = [x for x in t.splitlines() if x.startswith(pre + 'face.start_from(')]
            self.assertEqual(line, [pre + sig + sep + first], sheet)
            face = [x for x in t.splitlines() if x.startswith('FACE (')]
            self.assertEqual(face, ['FACE (order: start_from, fit_measured, deltas; deltas in mm hold the other features '
                                    'and the eyeball placement; broken meshes refused)'], sheet)


if __name__ == '__main__':
    unittest.main(verbosity=2)
