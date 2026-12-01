"""P3: the start env (draft 2 section 7.3; built in the backend turn). chargen scene_server, 16 Nov 2026.
Plain Python, no data, no Blender (the episode's server runs on Sim2, as m1_skin_start_test's); a few seconds.

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_env_start_test.py

Calls     for 50 seeds (random.Random(20261612)) and two built sets (the mh template's face, eyes and skin, and the
          topo template's face only), start_calls with env built is the call list without env plus exactly the studio
          rig's 4 rows (prim/env.start_calls) LAST, so no earlier row moves; its record is the record without env plus
          'env': {'rig': 'studio', 'explicit': []}. Without env: no env row and no 'env' key (N5). With an env call in
          the task's calls: no rig row, 'env': {'rig': None, 'explicit': [its env call names]}.
Episode   Episode.start with env built: the document's env slots are the studio rig (spec_of: the grey world at 0.35
          and the key, fill and rim lights by name), every other slot equals the start without env, and doc.undo cannot
          reach below the start (the undo floor).
Script    a build script that sets no env keeps the start's 4 env rows (START_DRAWS['env']) in the same commit and says
          so; one that sets env replaces them.
"""
import os
import random
import sys
import types
import unittest

for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
sys.dont_write_bytecode = True
TESTS = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(TESTS)
ROOT = os.path.dirname(SS)
for _p in (SS, os.path.join(ROOT, 'design', 'primitives'), TESTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if not os.environ.get('CHARGEN_SESSION_BASE'):              # this process's own, removed at exit
    import atexit
    import shutil
    import tempfile
    _OWN = os.environ['CHARGEN_SESSION_BASE'] = tempfile.mkdtemp(prefix='p3start-')
    atexit.register(shutil.rmtree, _OWN, True)

import episode as EP  # noqa: E402
import server as S  # noqa: E402
import make_example as ME  # noqa: E402
from prim import env as ENV  # noqa: E402

SEED = 20261612                                            # Q30
MH = ('face', 'eyes', 'skin')
TOPO = ('face',)
RIG = ['rig_studio_key', 'rig_studio_fill', 'rig_studio_rim']


def seeds(n=50):
    rng = random.Random(SEED)
    return [(rng.randrange(2 ** 31), f'p3-start-{i:02d}') for i in range(n)]


def env_names(calls):
    return [n for n, _ in calls if n.startswith('env.')]


def fake_episode(built):
    """An Episode without a worker: the real start / begin / call / end code on a Sim2 server (m1_skin_start_test's)."""
    ep = EP.Episode.__new__(EP.Episode)
    ep.server = S.Server(ME.Sim2(seed=3), budget=10, publish=False)
    ep.backend = types.SimpleNamespace(commit_checks=(), built=frozenset(built))
    ep._end = ep.server.end
    ep.server.end = ep.end
    ep.tok = ep.server.attach('control')
    ep.start_info = None
    return ep


def cell(ep, calls):
    ep.begin('cell')
    out = [ep.call(n, **kw) for n, kw in calls]
    return out, ep.end(True)


def script(ep, calls, label='build.py'):
    ep.server.begin(label, script=True, client=ep.tok)
    out = [ep.server.handle(n, dict(kw), client=ep.tok) for n, kw in calls]
    return out, ep.end(True)


def env_slots(doc):
    return {k: v for k, v in doc.slots.items() if k[0].startswith('env.')}


def rig_spec():
    return ENV.spec_of(_doc_of(ENV.start_calls()).slots, None)


def _doc_of(calls):
    ep = fake_episode(TOPO + ('env',))
    cell(ep, calls)
    return ep.server.doc


class Calls(unittest.TestCase):
    def test_the_rig_goes_last_and_nothing_else_moves(self):
        rig = ENV.start_calls()
        self.assertEqual([n for n, _ in rig], ['env.set_grey_world'] + ['env.add_light'] * 3)
        self.assertEqual([kw['name'] for _, kw in rig[1:]], RIG)                # named: no auto-name counter
        for built in (MH, TOPO):
            for seed, eid in seeds():
                for calls in ([], [('face.start_from', {})]):
                    with self.subTest(built=built, seed=seed, n=len(calls)):
                        c0, r0 = EP.start_calls(seed, eid, calls, built=built)
                        c1, r1 = EP.start_calls(seed, eid, calls, built=built + ('env',))
                        self.assertEqual(env_names(c0), [])
                        self.assertNotIn('env', r0)
                        self.assertEqual(c1[:len(c0)], c0)                          # rows 1..n unchanged
                        self.assertEqual(c1[len(c0):], rig)                         # rows n+1..n+4: the rig
                        self.assertEqual(r1, dict(r0, env={'rig': 'studio', 'explicit': []}))

    def test_a_task_with_an_env_call_owns_the_env(self):
        mine = [('env.set_grey_world', {'level': 0.5, 'rgb': [0.5, 0.5, 0.5]}),
                ('env.add_light', {'kind': 'softbox', 'power_w': 40.0, 'name': 'key'})]
        for task in (mine, mine[:1], mine[1:]):
            with self.subTest(task=env_names(task)):
                c0, r0 = EP.start_calls(SEED, 'p3-own', task, built=MH)
                c1, r1 = EP.start_calls(SEED, 'p3-own', task, built=MH + ('env',))
                self.assertEqual(c1, c0)                                            # no rig row
                self.assertEqual(r1, dict(r0, env={'rig': None, 'explicit': sorted(set(env_names(task)))}))

    def test_start_draws_names_the_rig_calls(self):
        self.assertEqual(EP.START_DRAWS['env'], ('env.set_grey_world', 'env.add_light'))
        self.assertEqual(EP.VERSION, 'episode_m1_v5')                 # P22 S33's v5


class Episode(unittest.TestCase):
    def test_the_start_document_holds_the_rig_and_is_the_undo_floor(self):
        for seed, eid in seeds(5):
            with self.subTest(seed=seed):
                a, b = fake_episode(MH), fake_episode(MH + ('env',))
                ia = a.start(seed, eid, [('face.start_from', {})])
                ib = b.start(seed, eid, [('face.start_from', {})])
                self.assertEqual(ib['n_calls'], ia['n_calls'] + 4)
                self.assertEqual(ib['env'], {'rig': 'studio', 'explicit': []})
                self.assertEqual(env_slots(a.server.doc), {})
                self.assertEqual({k: v for k, v in b.server.doc.slots.items() if k not in env_slots(b.server.doc)},
                                 a.server.doc.slots)
                self.assertEqual(a.server.doc.program(), b.server.doc.program())   # the character file's rows
                sp = ENV.spec_of(b.server.doc.slots, None)
                self.assertEqual(sp, rig_spec())
                self.assertEqual((sp['world']['kind'], sp['world']['level']), ('grey', 0.35))
                self.assertEqual([x['name'] for x in sp['lights']], RIG)
                before = dict(b.server.doc.slots)
                out, _ = cell(b, [('doc.undo', {})])
                self.assertIn('0 cell(s)', out[0].get('error', ''))
                self.assertEqual(b.server.doc.slots, before)


class Script(unittest.TestCase):
    def test_a_script_without_env_keeps_the_rig(self):
        ep = fake_episode(MH + ('env',))
        ep.start(SEED, 'p3-script-1', [('face.start_from', {})])
        rig = env_slots(ep.server.doc)
        self.assertEqual(len(rig), 4)
        out, r = script(ep, [('face.start_from', {})])
        self.assertTrue(r['ok'], r)
        self.assertEqual(env_slots(ep.server.doc), rig)
        self.assertIn("the start's env.add_light and env.set_grey_world were kept (the script did not set env)",
                      r['notes'])                                         # each call name once

    def test_a_script_that_sets_env_replaces_the_rig(self):
        ep = fake_episode(MH + ('env',))
        ep.start(SEED, 'p3-script-2')
        mine = ('env.set_grey_world', {'level': 0.5, 'rgb': [0.5, 0.5, 0.5]})
        out, r = script(ep, [('face.start_from', {}), mine])
        self.assertTrue(r['ok'], r)
        self.assertEqual(sorted(k[0] for k in env_slots(ep.server.doc)), ['env.set_grey_world'])
        self.assertEqual(ENV.spec_of(ep.server.doc.slots, None)['world']['level'], 0.5)
        self.assertFalse([n for n in r['notes'] if 'env' in n and 'kept' in n], r['notes'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
