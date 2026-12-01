"""v3.3 fix round (VERIFY1 P1; coordinator ruling 3): tier 1 is neutral-only until M6, and every expr.* call is refused
with api.json's canonical text. The shipped shot() skill (skills.md, proto/chargen/skills/light.py) calls
expr.set_preset only when expression != "neutral": shot() makes no expr.* call and passes, and
shot(expression="smile_mild") is refused with the exact text and its cell is undone.

NeutralOnlySim is TestSim plus the refusal that Sim2 (make_example.py) and the real backend (scene_server/backend.py)
make in their on_prim hook; this file does not import either, so it runs without WP2's or WP1's code. WP2's
test_sim2.py covers the same skill on Sim2 itself.

v3.4 (SPEC Y-8): face.mix_region is pending its region-relative redesign. Its tier1 field carries the canonical text
that the real backend and Sim2 (after E7) refuse it with, and neither cheat sheet lists a mix_region or reset_region
call. The prototype server keeps the op (BUILD_PLAN 1.2), so no refusal is tested here."""
import ast
import json
import os
import unittest

import server as S
from common import HERE, PROTO, Local, SandboxCase, TestSim

CANON = 'expr.* is not built yet: tier-1 tasks are neutral-only until M6 (SPEC v3.3 scope note)'
MIX_CANON = ('face.mix_region is pending its region-relative redesign: absolute placement can move the eyes 26 mm off '
             'the nasion (SPEC v3.4)')


class NeutralOnlySim(TestSim):
    """The tier-1 refusal of every expr.* call, from the on_prim hook (the server rolls the call back)."""

    @staticmethod
    def on_prim(name, kw, server):
        if name.startswith('expr.'):
            raise S.Refused(CANON)
        return None


def _builder_text(name='EXPR_REFUSAL'):
    """A string constant of api_build.py (EXPR_REFUSAL, MIX_REFUSAL), read from the file without importing it; None
    when the file is not there (the mutation runner's copy, tests/mutate.py FILES, has api.json but not
    api_build.py)."""
    path = os.path.join(HERE, 'api_build.py')
    if not os.path.exists(path):
        return None
    tree = ast.parse(open(path, encoding='utf-8').read())
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(getattr(t, 'id', None) == name for t in n.targets):
            return n.value.value
    raise AssertionError(f'api_build.py has no {name}')


class CanonicalText(unittest.TestCase):
    def test_mix_region_refusal_text(self):
        """v3.4: api.json's face.mix_region tier1 is 'refused with "<MIX_CANON>"', built from api_build.MIX_REFUSAL,
        and the cheat sheets list no mix_region or reset_region call."""
        built = _builder_text('MIX_REFUSAL')
        if built is not None:
            self.assertEqual(built, MIX_CANON)
        with open(os.path.join(HERE, 'api.json')) as f:
            api = json.load(f)
        rows = [p for p in api['primitives'] if p['name'] == 'face.mix_region']
        self.assertEqual(len(rows), 1)
        self.assertIn(f'refused with "{MIX_CANON}"', rows[0]['tier1'])
        for sheet in ('cheatsheet.txt', 'cheatsheet_xml.txt'):
            with open(os.path.join(HERE, sheet)) as f:
                text = f.read()
            self.assertNotIn('mix_region(', text, sheet)
            self.assertNotIn('reset_region(', text, sheet)

    def test_api_json_and_builder_carry_the_canonical_text(self):
        built = _builder_text()
        if built is not None:
            self.assertEqual(built, CANON)
        with open(os.path.join(HERE, 'api.json')) as f:
            api = json.load(f)
        rows = [p for p in api['primitives'] if p['name'].startswith('expr.')]
        self.assertTrue(rows)
        for p in rows:
            self.assertIn(f'refused with "{CANON}"', p['tier1'], p['name'])

    def test_shipped_shot_guards_the_expr_call(self):
        """The generated module, not only skills.md: every expr.* call in shot() sits under `if expression !=
        "neutral"`."""
        tree = ast.parse(open(os.path.join(PROTO, 'chargen', 'skills', 'light.py'), encoding='utf-8').read())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'shot')
        guarded = []
        for node in ast.walk(fn):
            if isinstance(node, ast.If):
                t = node.test
                neutral_test = (isinstance(t, ast.Compare) and getattr(t.left, 'id', None) == 'expression' and
                                isinstance(t.ops[0], ast.NotEq) and getattr(t.comparators[0], 'value', None) == 'neutral')
                if neutral_test:
                    guarded += [id(c) for c in ast.walk(node) if isinstance(c, ast.Call)]
        calls = [c for c in ast.walk(fn) if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
                 and getattr(c.func.value, 'id', None) == 'expr']
        self.assertTrue(calls, 'shot() still passes a non-neutral expression on (for M6)')
        self.assertTrue(all(id(c) in guarded for c in calls), 'an expr.* call in shot() runs for "neutral"')


class ShotNeutralOnly(SandboxCase):
    def _kernel(self, sim=None):
        return self.kernel(self.server(budget=24, sim=sim or NeutralOnlySim()))

    def test_shot_neutral_passes_without_expr_calls(self):
        srv, k = self._kernel()
        n0 = len(srv.log)
        r = k.run('cg.skills.shot()\ncg.skills.shot(yaw_deg=-35.0, light="hard", light_yaw_deg=-35.0)\n'
                  'r = cg.render(views=["front"], tier="P1")')
        self.assertTrue(r['ok'], r['text'])
        self.assertNotIn(CANON, r['text'])
        names = [e['name'] for e in list(srv.log)[n0:]]
        for call in ('camera.set_lens', 'camera.set_view', 'camera.set_framing', 'env.add_light'):
            self.assertIn(call, names)
        self.assertFalse(any(n.startswith('expr.') for n in names), names)
        same, detail, _ = srv.verify_replay()
        self.assertTrue(same, detail)
        self.assertEqual(srv.internal_errors, [])

    def test_shot_with_expression_refused_with_the_exact_text(self):
        srv, k = self._kernel()
        before = (srv.doc.key(), srv.scene.key(), srv.used, srv.n_render, len(srv.log))
        r = k.run('cg.skills.shot(yaw_deg=35.0, pitch_deg=5.0, light_yaw_deg=35.0, expression="smile_mild")')
        self.assertFalse(r['ok'], r['text'])
        self.assertIn(CANON, r['text'])
        self.assertEqual((srv.doc.key(), srv.scene.key(), srv.used, srv.n_render), before[:4], 'the cell is undone')
        self.assertFalse(any(e['name'].startswith('expr.') for e in srv.log))
        self.assertEqual(srv.internal_errors, [])
        r = k.run('cg.skills.shot()')
        self.assertTrue(r['ok'], r['text'])

    def test_the_call_level_refusal_is_exactly_canonical(self):
        srv = self.server(sim=NeutralOnlySim())
        L = Local(srv)
        L.one('face.start_from')
        key = (srv.doc.key(), srv.scene.key())
        self.assertEqual(L.one('expr.set_preset', name='smile_mild', intensity=1.0), {'error': CANON})
        self.assertEqual((srv.doc.key(), srv.scene.key()), key)

    def test_a_backend_without_the_refusal_still_gets_the_expression(self):
        """The guard skips only "neutral": a non-neutral expression still reaches expr.set_preset (for M6)."""
        srv, k = self._kernel(TestSim())
        n0 = len(srv.log)
        r = k.run('cg.skills.shot(expression="smile_mild")')
        self.assertTrue(r['ok'], r['text'])
        calls = [e for e in list(srv.log)[n0:] if e['name'] == 'expr.set_preset']
        self.assertEqual([c['kwargs'].get('name') for c in calls], ['smile_mild'])


if __name__ == '__main__':
    unittest.main()
