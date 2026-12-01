"""P26a part 3: precheck_adjust against a real generator server (opt-in), 16 Nov 2026 (coordinator ruling 5).

For each plan of planned face.adjust calls on dev30600 of the checkpoint draw (the pinned person face): a fresh
r3a_render Session (generator mode, the topo template, CPU, -t 2, nice 19; smoke=True only for the refused-start
self_test problem until P13's start_problems() branch lands, ruling (c)), dev30600 loaded with doc.load_face, then
each planned call as its own cell through the server's control endpoint. After each call: accepted or refused (the
server's text), and at the end doc.face_sum and the backend's live face. precheck_adjust on its own authority
(small_start_authority, screening) must give: the same verdict for every call up to the first refusal, the same
refused call and text, the same sums (exact floats), and for a served plan the same face (FaceEval.key of the live
face). The plans cover a served plan, the per-call clamp, the sum clamp with a refused second call, a refusal by the
guard, two features, a sum back to zero, and a control the real server does not build (the first feature api.json
lists outside the authority's controls(): refused at 0 mm, and after a served call; part 3 review M1).

Laptop rules: one Blender at a time, through the slot3 lane, a hold of about a minute; needs D: (the checkpoint draw,
the pooled mean for the topo template). Opt in with RUNNER_BLENDER=1:

    bash <night>/slot3.sh 900 env RUNNER_BLENDER=1 RUNNER_TEST_TMP=... nice -n 19 \
        ~/venvs/chargen-model/bin/python -I -B runner/tests/m4_r3a_small_blender_test.py
"""
import json
import os
import sys
import unittest

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
BLENDER = os.environ.get('RUNNER_BLENDER') == '1'
P = '/data/chargen_data/agent_tmp/p26a'
CK = os.path.join(P, 'checkpoint_r3a_dev')
POOL = os.path.join(P, 'reach_cache', 'pool_mean_state.json')
DATA = os.path.isfile(os.path.join(CK, 'manifest.json')) and os.path.isfile(POOL)
EW, NOSE = 'face.adjust_eye_width', 'face.adjust_nose_length'


def adj(name, d):
    return {'name': name, 'args': {'delta_mm': d}}


def plans(unbuilt):
    return (('served', [adj(EW, 1.0), adj(EW, 1.03)]),
            ('per_call_clamp', [adj(EW, 3.0)]),
            ('sum_clamp', [adj(EW, 2.0), adj(EW, 2.0)]),
            ('guard', [adj(EW, 2.46)]),
            ('two_features', [adj(NOSE, 1.0), adj(EW, -1.0)]),
            ('back_to_zero', [adj(EW, 1.0), adj(EW, -1.0)]),
            ('unbuilt_zero', [adj(unbuilt, 0.0)]),
            ('unbuilt_after', [adj(EW, 1.0), adj(unbuilt, 0.5)]))


@unittest.skipUnless(BLENDER and DATA, 'needs Blender 5.2.3 and the checkpoint draw: set RUNNER_BLENDER=1 and '
                     f'$CHARGEN_BLENDER (one Blender at a time), with {CK}/manifest.json and {POOL} present')
class RealServer(unittest.TestCase):
    def test_plans(self):
        import runner.r3a_render as R
        import runner.r3a_small as SM
        _B, F, SD, *_ = SM._imports()
        with open(os.path.join(CK, 'manifest.json'), 'rb') as f:
            mfst = json.loads(f.read())
        row = next(r for r in mfst['people'] if r['person_id'] == 'dev30600')
        entry = {'path': os.path.join(CK, row['dir'], 'state.json'), 'sha256': row['face_state_sha256'],
                 'block': mfst['block'], 'recipe_sha256': row['recipe_sha256']}
        start = {'face': {'library': F.LIBRARY_NAME, 'id': 'dev30600', 'sha256': row['face_state_sha256']},
                 'registry_entry': {'dev30600': entry}}
        fa = SM.small_start_authority(start, screening=True)
        faces = {F.POOL_MEAN_FACE: {'path': POOL, 'sha256': F.T_START_POOL_SHA}, 'dev30600': entry}
        unbuilt = next(n for n in SD.FACE_ADJUST if n[len(SM.ADJUST):] not in set(fa.controls()))
        seen = {}
        for name, plan in plans(unbuilt):
            want = SM.precheck_adjust(fa, start, plan)
            s = R.Session(faces, f'p26a-precheck-{name}', device='CPU', threads=2, smoke=True)
            got, live = [], None
            try:
                s.load_face('dev30600', row['face_state_sha256'])
                for i, c in enumerate(plan):
                    s.server.begin(f'{name} {i}', client=s.tok)
                    r = s.server.handle(c['name'], dict(c['args']), client=s.tok)
                    if isinstance(r, dict) and 'error' in r:
                        s.end(False)
                        got.append(('refused', str(r['error'])))
                        break
                    e = s.end(True)
                    self.assertIs((e or {}).get('ok'), True, f'{name} {i}: the cell did not commit')
                    got.append(('ok', None))
                sums = {n: v for n, v in s.server.doc.face_sum.items() if v}
                live = getattr(s.backend.live, 'key', None) if getattr(s.backend, 'live', None) is not None else None
            finally:
                s.close()
            n_ok = len(plan) if want['ok'] else want['call']
            self.assertEqual([g[0] for g in got], ['ok'] * n_ok + ([] if want['ok'] else ['refused']), name)
            if not want['ok']:
                self.assertTrue(want['text'].startswith(got[-1][1][:200]), f'{name}: {got[-1][1][:120]}')
            self.assertEqual(sums, want['sums'], name)
            if want['ok'] and want['rest_key'] is not None:
                self.assertEqual(live, want['rest_key'], name)
            seen[name] = (want['ok'], want['call'], want['code'], len(want['notes']))
        print(json.dumps(seen, sort_keys=True), file=sys.stderr)
        self.assertEqual(seen['served'][:3], (True, None, ''))
        self.assertEqual(seen['per_call_clamp'][3], 1)
        self.assertEqual(seen['sum_clamp'][:3], (False, 1, 'flips'))
        self.assertEqual(seen['guard'][:2], (False, 0))
        self.assertEqual(seen['unbuilt_zero'][:3], (False, 0, 'control'))
        self.assertEqual(seen['unbuilt_after'][:3], (False, 1, 'control'))


if __name__ == '__main__':
    unittest.main()
