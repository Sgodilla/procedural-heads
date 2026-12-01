"""M1 item 8 (M0 review SHOULD): live equals rebuild with a FRESH FaceAuthority in a FRESH process.

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_fresh_rebuild_test.py

The M0 check compared a cached object with itself: rebuild() reused the live FaceAuthority and its memo cache. Here
the parent runs 46 sequences live (40 agent sequences from m0_face_test.random_cells, every 10th with a fit, plus 6
generator sequences that start from doc.load_face: v1, v2 and v2.1 faces), exports each, and a child process (python -I, the same pinned
interpreter, one BLAS thread) builds its own FaceAuthority and replays every file through BlenderBackend.rebuild,
with that authority's cache cleared before each. W, the float32 rest, the authority-side part keys, the program and
the scene key must be EQUAL BYTES (one box). The child also reports its pid, its loaded OpenBLAS thread count and
how many faces it evaluated, so the test can tell that nothing was shared or cached.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from m0_common import B, SD, Driver, data_ok, new_server  # noqa: E402   (sets the BLAS variables first)
import json  # noqa: E402
import random  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import unittest  # noqa: E402

N_AGENT, N_GEN = 40, 6
GEN_FACES = (('identity_v1', 'L2_0887'), ('identity_v1', 'L2_0528'), ('identity_v2', 'L2_0835'),
             ('identity_v2', 'L2_0078'), ('identity_v21', 'L2_0835'), ('identity_v21', 'L0_0001'))
# M1 item 1: v1 (flagged), v2 (placed, superseded) and v2.1 (placed + offset; its L0 is not v1's) loads


def live_sequences():
    from m0_face_test import random_cells
    from m0_common import face_authority
    fa = face_authority()
    rng = random.Random(20261112 + 8)
    out = []
    for k in range(N_AGENT + N_GEN):
        gen = k >= N_AGENT
        s, b = new_server(mode='generator' if gen else 'agent')
        if gen:
            lib, fid = GEN_FACES[k - N_AGENT]
            b.load_face(fid, lib)
        d = Driver(s)
        cells = random_cells(rng, fa, n_cells=4, with_fit=(k % 10 == 0))
        if gen:
            cells = [c for c in cells[1:]]                     # no start_from after a load: the load is the base
        for c in cells:
            d.cell(c)
        b.update_face()
        out.append({'text': s.export_text(), 'gen': dict(b.gen), 'live': b.digests(),
                    'program': json.loads(json.dumps(s.doc.program(SD.CHAR_NS), default=str)),
                    'scene_key': json.loads(json.dumps(s.scene.key(), default=str)), 'has_face': b.live is not None})
    return out


def child(inp, outp):
    """The fresh process: its own FaceAuthority, cleared before every replay (v1_starts and unplaced_mix, as
    m0_common's: the sequences mix and fit on v1 starts; the v2.1 start's fresh-process rebuild is
    m1_start_v21_test's)."""
    with open(inp) as f:
        seqs = json.load(f)
    fa = B.FaceAuthority(v1_starts=True, unplaced_mix=True)
    res = []
    for q in seqs:
        fa._cache.clear()
        b = B.BlenderBackend(worker=None, face=fa, mode='generator' if q['gen'] else 'agent', gen=q['gen'],
                             template={'kind': 'topo', 'face': 'L2_1048', 'id': 'topo:L2_1048'})
        n0 = fa.n_eval
        rb = b.rebuild(q['text'])
        res.append({'rebuild': json.loads(json.dumps(rb, default=str)), 'evaluated': fa.n_eval - n0})
    with open(outp, 'w') as f:
        json.dump({'pid': os.getpid(), 'blas': B.blas_runtime(), 'pins': B.pin_problems(), 'results': res}, f)


# what data_ok() checks (m0_common): the MetaHuman library and the face-control data
DATA_WHY = (f'needs the MetaHuman library and the face-control data: {B.MH_LIB}/face_model_presets.npz or '
            f'{B.E2_OUT}/controls_anchored.npz is missing (set $CHARGEN_MH_LIB and $CHARGEN_E2_OUT to the folders)')


@unittest.skipUnless(data_ok(), DATA_WHY)
class FreshProcessRebuild(unittest.TestCase):
    def test_live_equals_rebuild_in_a_fresh_process(self):
        seqs = live_sequences()
        d = tempfile.mkdtemp(prefix='m1fr-')
        self.addCleanup(shutil.rmtree, d, True)
        inp, outp = os.path.join(d, 'in.json'), os.path.join(d, 'out.json')
        with open(inp, 'w') as f:
            json.dump([{'text': q['text'], 'gen': q['gen']} for q in seqs], f)
        r = subprocess.run([sys.executable, '-I', '-B', os.path.abspath(__file__), '--child', inp, outp],
                           capture_output=True, text=True, timeout=1200, env=dict(os.environ))
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])
        with open(outp) as f:
            out = json.load(f)
        self.assertNotEqual(out['pid'], os.getpid())
        self.assertEqual(out['pins'], [])
        self.assertEqual(out['blas']['threads'], 1)
        n_face = 0
        for k, (q, c) in enumerate(zip(seqs, out['results'])):
            rb = c['rebuild']
            self.assertNotIn('error', rb, (k, rb))
            self.assertEqual(rb['digests'], q['live'], k)              # W, float32 rest, part keys, gen
            self.assertEqual(rb['program'], q['program'], k)
            self.assertEqual(rb['scene_key'], q['scene_key'], k)
            if q['has_face']:
                n_face += 1
                self.assertGreaterEqual(c['evaluated'], 1, k)          # the child computed it: no cache was shared
        self.assertGreaterEqual(n_face, 36)
        self.assertGreaterEqual(len({q['live']['face_rest32'] for q in seqs if q['has_face']}), 30)   # diverse faces
        print(f'\nfresh-process rebuild: {len(seqs)} sequences ({n_face} with a face), child pid {out["pid"]}, '
              f'OpenBLAS {out["blas"]["core"]} x{out["blas"]["threads"]}: all equal bytes', flush=True)


if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == '--child':
        child(sys.argv[2], sys.argv[3])
    else:
        unittest.main()
