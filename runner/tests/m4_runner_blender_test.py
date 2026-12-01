"""P24a's heavy test (opt-in): M4 exit 4 on real scene workers through runner/scene_proc.py.

Two real episodes on the laptop template (topo:L2_1048), one after the other, each through the runner's own episode
process (scene_server's unchanged Episode, its fresh Blender worker, the runner's ops): every episode has its own
process and its own worker (pids and /proc start times never repeat), both are gone after finish(); world 'real'; the
setup at turn -1, a render cell, submit; S73's log; the one image the model saw is the JPEG q90 of the published render
file, at the server's stated size. Peak RSS (the workers' VmHWM, the episode processes' maxrss) is printed.

P24c: no setup starts from a document start pool (face.start_from is refused in r3a). Mode 'r3a' (counted R3a is mh-only, ruled
17 Nov: topo is refused) runs the MetaHuman template RUNNER_MH_TEMPLATE (mh:<character folder>; the r3a run skips
without it) with the gated inputs of common.R3aFix over the real pooled-mean state (RUNNER_POOL_STATE, default P26a's
cache on D:, read in place): the gates pass before the process starts, scene_proc's trusted r3a_start_face is the
first logged call (turn -1), then the start rows of start_calls(start_seed, task_id) with backend.R3A_BUILT, and the
opening shows the gated reference (the bytes the model sees are the ones the gate checked). Mode 'dev' runs
topo:L2_1048 with an empty setup.

Laptop rules: one Blender at a time, -t 2, nice 19, under the slot2 lock, a hold under 20 minutes; needs D: (the face
library the template's positions come from). Opt in with RUNNER_BLENDER=1. The run's mode is RUNNER_HEAVY_MODE: 'dev'
(the default; this tree's scene_proc has no privileged measure log wired, so its stand-in is expected) or 'r3a' (a
tree with P12's measure service and p24a_p12_wiring.diff: an unwired process would refuse to start, ruled 16 Nov):

    bash <night>/slot2.sh 1100 bash <a script that runs, in the worktree:>
        RUNNER_BLENDER=1 RUNNER_TEST_TMP=/var/tmp/... nice -n 19 ~/venvs/chargen-model/bin/python -I -B \
            runner/tests/m4_runner_blender_test.py
"""
import io
import os
import sys
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as T  # noqa: E402

RE, RL, CE, D, P = T.RE, T.RL, T.CE, T.D, T.P
BLENDER = os.environ.get('RUNNER_BLENDER') == '1'
MODE = os.environ.get('RUNNER_HEAVY_MODE', 'dev')
POOL_STATE = os.environ.get('RUNNER_POOL_STATE',                # since the S2 pin: the start person's state
                            '/data/chargen_data/agent_tmp/p26b/tstart_s2_dev30100/pool_mean_state.json')   # in place
MH_TEMPLATE = os.environ.get('RUNNER_MH_TEMPLATE')       # P24c: r3a is mh-only: mh:<character folder>
RENDER_CELL = 'cg.show(*cg.render(views=["front"], tier="P1"))'


def _sproc():
    import importlib.util
    if 'runner_scene_proc' not in sys.modules:
        spec = importlib.util.spec_from_file_location('runner_scene_proc', os.path.join(T.RUNNER, 'scene_proc.py'))
        m = importlib.util.module_from_spec(spec)
        sys.modules['runner_scene_proc'] = m
        spec.loader.exec_module(m)
    return sys.modules['runner_scene_proc']


SPROC = _sproc()


def _scene():
    return SPROC._import_scene()


def data_ok(mode=None):
    try:
        B = _scene()[1]
    except Exception:                              # noqa: BLE001 - no scene server here: the test skips
        return False
    return os.path.isfile(os.path.join(B.MH_LIB, 'face_model_presets.npz')) and \
        os.path.isfile(os.path.join(B.E2_OUT, 'controls_anchored.npz')) and \
        ((mode or MODE) != 'r3a' or (os.path.isfile(POOL_STATE) and str(MH_TEMPLATE).startswith('mh:')))


def blender_why(mode=None):
    """The skip reason of BLENDER and data_ok(mode) (the folders' paths only when data_ok() has loaded the scene)."""
    lib, e2 = '$CHARGEN_MH_LIB', '$CHARGEN_E2_OUT'
    if BLENDER:
        try:
            B = _scene()[1]
            lib, e2 = B.MH_LIB, B.E2_OUT
        except Exception:                          # noqa: BLE001 - no scene server here
            pass
    why = ('needs Blender 5.2.3 and the MetaHuman data: set RUNNER_BLENDER=1 and $CHARGEN_BLENDER (one Blender at a '
           f'time), with {lib}/face_model_presets.npz and {e2}/controls_anchored.npz present (set $CHARGEN_MH_LIB and '
           '$CHARGEN_E2_OUT)')
    if (mode or MODE) == 'r3a':
        why += f', the pooled-mean state {POOL_STATE} ($RUNNER_POOL_STATE) and RUNNER_MH_TEMPLATE=mh:<character folder>'
    return why


def heavy_inputs(case, mode, i, opening=None):
    """(spec, config kwargs) of heavy episode i: r3a: the mh template (MH_TEMPLATE), a full task with R3aFix's gated
    inputs over the real pooled-mean state and the reference in the opening; dev: topo:L2_1048. No setup starts from a
    document start pool."""
    base = {'task_id': f'p24-heavy-{mode}-{i}', 'kind': 'small', 'family': 'heavy', 'setup': [], 'max_turns': 3}
    text = 'Render the front view, look at it, then submit.'
    if mode != 'r3a':
        return dict(base, template='topo:L2_1048', opening=opening or [{'user': text}], **T.r3a_extra(24)), {}
    fix = case.r3a() if getattr(case, '_r3a_fix', None) is not None else case.r3a(state=POOL_STATE)
    spec = dict(base, **fix.spec_kw(template=MH_TEMPLATE, budget=24, setup=[]))      # kind 'full', start_seed
    spec['opening'] = opening or [{'user': [{'type': 'text', 'text': text}, {'type': 'image', 'ref': 'ref1'}]}]
    return spec, fix.cfg_kw()


def RE_json(x):
    import json
    return json.loads(json.dumps(x))


def vm(pid, key):
    try:
        with open(f'/proc/{pid}/status') as f:
            for ln in f:
                if ln.startswith(key + ':'):
                    return int(ln.split()[1])
    except OSError:
        return None
    return None


class Policy:
    """Turn 0: render the front view and show it; turn 1: submit. Records the worker's VmHWM after each turn."""

    def __init__(self):
        self.n, self.hwm = 0, {}

    def __call__(self, req, ep):
        self.n += 1
        if self.n == 1:
            return P.render_calls([{'name': 'python', 'args': {'code': RENDER_CELL}}])
        return P.render_calls([{'name': 'submit', 'args': {}}])

    def after_act(self, ep):
        for k in ('pid', 'worker_pid'):
            pid = ep.info.get(k)
            if pid:
                v = vm(pid, 'VmHWM')
                if v is not None:
                    self.hwm[k] = max(self.hwm.get(k, 0), v)


@unittest.skipUnless(BLENDER and data_ok(), blender_why())
class TestRealEpisodes(T.TmpCase):
    def test_two_real_episodes_fresh_processes_and_workers(self):
        from PIL import Image
        seen, peaks = [], []
        for i in range(2):
            self.assertIn(MODE, ('dev', 'r3a'))
            spec, gates = heavy_inputs(self, MODE, i)   # the spec names its system text and budget (mode 'r3a')
            make = T.r3a_config if MODE == 'r3a' else (lambda *a, **k: RE.RunConfig(*a, mode=MODE, **k))
            cfg = make('p24-heavy', 'scripted', 1, T.TEST_TAG, world_required='real', threads=2, nice=19,
                       base_dir=self.tmp, **gates)        # r3a: under stand-in R3a pins (P24b fix round N2)
            pol = Policy()
            r = RE.run_episode(spec, cfg, pol, T.tok())
            self.assertIsNone(r['error'], r['error'])
            self.assertEqual((r['world'], r['end_reason'], r['submitted']), ('real', 'submitted', True))
            sc = r['scene']
            self.assertEqual(sc['episode_class'], 'episode.Episode')
            self.assertEqual(sc['kernel_timeout'], 120.0)
            # P24c on P3: r3a builds backend.R3A_BUILT (the mh template's parts and env); dev builds default_built
            # (topo: the face only)
            self.assertEqual(r['built'], ['env', 'eyes', 'face', 'skin'] if MODE == 'r3a' else ['face'])
            self.assertFalse(sc['stopped_by_force'])
            ep_id, w_id = (sc['episode_pid'], sc['episode_start_time']), (sc['worker_pid'], sc['worker_start_time'])
            self.assertNotEqual(ep_id[0], w_id[0])
            self.assertTrue(all(x is not None for x in ep_id + w_id), sc)
            seen.append((ep_id, w_id))
            for pid, st in (ep_id, w_id):
                self.assertFalse(os.path.exists(f'/proc/{pid}') and RL.proc_start_time(pid) == st,
                                 f'process {pid} outlived its episode')
            calls = r['server_calls']
            self.assertIn({'turn': 0, 'name': 'render', 'args': {'views': ['front'], 'tier': 'P1',
                                                                  'expression': 'neutral'}}, calls)
            imgs = [x for m in r['messages'] if isinstance(m.get('content'), list) for x in m['content']
                    if isinstance(x, dict) and x.get('type') == 'image']
            if MODE == 'r3a':                           # P24c: the trusted start first; the gated reference shown
                fix = self.r3a()
                self.assertEqual(calls[0], {'turn': -1, 'name': 'r3a_start_face', 'args': fix.start_ref()})
                EP, B = SPROC._import_scene()[:2]           # 17 Nov: then start_calls' rows, exactly
                setup = [(c['name'], dict(c['args'])) for c in spec.get('setup') or []]
                rows, _ = EP.start_calls(spec['start_seed'], spec['task_id'], setup, built=B.R3A_BUILT)
                rows = [{'turn': -1, 'name': n, 'args': kw} for n, kw in rows[len(setup):]]
                self.assertEqual(calls[1:1 + len(rows)], RE_json(rows))
                self.assertEqual(r['refused_calls'], {})
                self.assertEqual(r['start_face'], dict(fix.start_ref(), kind='pool_mean', source='start_calls',
                                                       rows_sha256=RE.rows_sha256(RE_json(
                                                           [{'name': x['name'], 'args': x['args']} for x in rows]))))
                self.assertEqual(imgs[0]['sha256'], fix.images['ref1'])
                imgs = imgs[1:]
            else:
                self.assertEqual(calls[0]['turn'], 0)   # no setup
            self.assertEqual(len(imgs), 1)
            h = imgs[0]['sha256']
            self.assertIn(h, r['images'])
            b = r['images'][h]['bytes']
            self.assertEqual(RE.sha256(b), h)
            im = Image.open(io.BytesIO(b))
            self.assertEqual((im.format, list(im.size)), ('JPEG', imgs[0]['size']))
            pv = r['privileged']
            if MODE == 'r3a':                           # wired: P12's measure service answers the privileged log
                self.assertIsNone(pv['measure_priv_standin'])
                self.assertIsInstance(r['measure_priv_log'], list)
            else:
                self.assertEqual((r['measure_priv_log'], pv['measure_priv_standin']), ([], SPROC.PRIV_STANDIN))
            self.assertIsInstance(r['h3_log'], list)
            self.assertIs(r['invalid'], False, r['validity_faults'])
            self.assertEqual(sc['stats']['infra_faults'], [])
            st = sc['stats'] or {}
            peaks.append({'episode_vmhwm_kb': pol.hwm.get('pid'), 'worker_vmhwm_kb': pol.hwm.get('worker_pid'),
                          'episode_maxrss_kb': st.get('episode_maxrss_kb'),
                          'timing': {k: r['timing'][k] for k in ('wall_s', 'tool_s', 'elapsed_s', 'start_s')}})
        self.assertEqual(len({s[0] for s in seen}), 2)
        self.assertEqual(len({s[1] for s in seen}), 2)
        self.assertEqual(self.leftovers(), [])
        print('\nHEAVY', {'mode': MODE, 'identities': seen, 'peaks': peaks}, flush=True)


if __name__ == '__main__':
    try:
        unittest.main(verbosity=2)
    finally:
        T.cleanup()
