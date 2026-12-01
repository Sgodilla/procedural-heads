"""M0 exits 3, 4, 5, 6 and 7 against a real Blender worker on the laptop, plus live == rebuild with the worker's
mesh digests.

    M0_BLENDER=1 nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m0_worker_test.py

The laptop rules hold: Blender -t 2 at nice 19, ONE Blender process at a time (each step closes its worker before the
next starts; the rebuild runs after the live worker is closed), and only when no other laptop Blender runs and
MemAvailable is at least 6 GB (checked before every start). The template is 'topo' (the real LOD0 topology of 9
meshes, written from L2_1048's rest; no rig, no maps): the armature-on half of exit 4 and the generator equivalence
(exit 4b) run on the box with the converter import (m0_gate.py).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# m0_common FIRST: it sets the one-BLAS-thread variables before numpy loads (a direct run of this file imported numpy
# first and the authority refused its 16-thread OpenBLAS; m0_run.py imported m0_common first and hid it)
from m0_common import B, BLENDER_OK, S, SMOKE_FACES, TEMPLATE_FACE, Driver, data_ok, face_authority  # noqa: E402
import hashlib  # noqa: E402
import random  # noqa: E402
import struct  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import unittest  # noqa: E402

import numpy as np  # noqa: E402

import worker as WK  # noqa: E402  (plain-Python parts only: to_blender, constants)

LOG_DIR = os.environ.get('M0_LOG_DIR') or None    # keep the workers' logs there; default: the session's own dir
# variables Blender 5.2.3 sets for its own bundled libraries at start (seen in the worker's hello)
BLENDER_SETS = {'SYCL_UR_USE_LEVEL_ZERO_V2', 'MATERIALX_SEARCH_PATH', 'SSL_CERT_FILE', 'OCIO',
                'PXR_MTLX_STDLIB_SEARCH_PATHS'}
TEMPLATE = {'kind': 'topo', 'face': TEMPLATE_FACE, 'id': f'topo:{TEMPLATE_FACE}'}
SHOT_FIELDS = ('ev', 'eps', 'face_box', 'camera', 'light', 'colour_model', 'clipped_share', 'face_clipped_share',
               'render_build', 'face_key', 'parts', 'shot_key', 'view', 'tier', 'res', 'spp', 'seed')


def other_blenders():
    out = subprocess.run(['ps', '-eo', 'pid,args'], capture_output=True, text=True).stdout.splitlines()[1:]
    return [ln.strip()[:120] for ln in out if '/blender ' in ln or ln.rstrip().endswith('/blender')]


def mem_available_gb():
    with open('/proc/meminfo') as f:
        for ln in f:
            if ln.startswith('MemAvailable:'):
                return int(ln.split()[1]) / 1e6
    return 0.0


def slot_free():
    if other_blenders():
        return False, f'another laptop Blender runs: {other_blenders()[:2]}'
    if mem_available_gb() < 6.0:
        return False, f'MemAvailable {mem_available_gb():.1f} GB < 6 GB'
    return True, ''


def start_worker():
    ok, why = slot_free()
    if not ok:
        raise unittest.SkipTest(f'laptop Blender slot busy ({why})')
    if LOG_DIR:
        os.makedirs(LOG_DIR, exist_ok=True)
    return B.WorkerClient.start(threads=2, nice=19, log_dir=LOG_DIR,
                                extra_args=['--device', 'CPU', '--lib', B.MH_LIB])


def png_info(path):
    with open(path, 'rb') as f:
        data = f.read()
    assert data[:8] == b'\x89PNG\r\n\x1a\n', 'not a PNG'
    i, types = 8, []
    while i < len(data):
        (n,) = struct.unpack('>I', data[i:i + 4])
        types.append(data[i + 4:i + 8].decode('latin-1'))
        i += 12 + n
    w, h = struct.unpack('>II', data[16:24])
    return (w, h), types


def backend(worker, mode='agent'):
    b = B.BlenderBackend(worker=worker, face=face_authority(), template=TEMPLATE, mode=mode,
                         worker_factory=start_worker)
    b.load_template()
    s = S.Server(b, budget=24)
    b.bind(s)
    return s, b


BLENDER_WHY = ('needs Blender 5.2.3 and the MetaHuman data: set M0_BLENDER=1 and $CHARGEN_BLENDER (one Blender at a '
               f'time), with {B.MH_LIB}/face_model_presets.npz and {B.E2_OUT}/controls_anchored.npz present (set '
               '$CHARGEN_MH_LIB and $CHARGEN_E2_OUT to the folders)')


@unittest.skipUnless(BLENDER_OK and data_ok(), BLENDER_WHY)
class WorkerM0(unittest.TestCase):
    """The steps share nothing but run in order (test_1 ... test_6); each starts and closes its own worker."""

    timings = {}

    def test_1_fuzz_in_blender(self):
        """Exit 6 in Blender's Python 3.13: of 10,000 malformed frames, every CONTENT one (classified by the real
        receiver) gets an error reply and the worker still serves; 300 requests with random arguments after begin
        too (M0 review NOTE). Then one framing frame (M1 item 8: the desync kind): one reply marked framing, the
        blob is never answered, and the worker exits with status 0. The allow-listed environment (M0 review SHOULD):
        a variable outside WORKER_ENV never reaches Blender."""
        from m0_wire_test import FRAMING, N_FUZZ, classify, desync_frame, malformed
        os.environ['CHARGEN_TEST_NOT_FOR_BLENDER'] = 'x'
        try:
            w = start_worker()
        finally:
            os.environ.pop('CHARGEN_TEST_NOT_FOR_BLENDER', None)
        try:
            self.assertNotIn('CHARGEN_TEST_NOT_FOR_BLENDER', w.hello['env_keys'])
            self.assertEqual(set(w.hello['env_keys']) - set(B.WORKER_ENV) - BLENDER_SETS, set(), w.hello['env_keys'])
            rng = random.Random('m0-fuzz-blender')
            t = time.time()
            n_content = 0
            for i in range(N_FUZZ):
                raw, k = malformed(rng, i)
                if classify(raw) == FRAMING:            # each of those would end the worker: once, below
                    continue
                n_content += 1
                w.conn.send_raw(raw, 30)
                rep, _ = w.conn.recv(timeout=30)
                self.assertIn('error', rep, (i, k, rep))
                self.assertFalse(rep.get('framing'), (i, k, rep))
            self.timings['fuzz_s'] = round(time.time() - t, 1)
            self.timings['fuzz_content_frames'] = n_content
            w.n = 0
            self.assertEqual(w.call('hello')['worker'], WK.VERSION)
            w.call('begin', episode='m1-args')
            pool = [None, 0, -1, 1.5, True, '', 'x', 'topo', 'mh', 'P0', ['front'], [], {}, '../no_such_dir',
                    {'face': 0}, [{'part': 'face'}]]          # no existing directory: 'mh' would import from it
            ops = {'materialize': ('specs', 'blob_of'), 'render': ('tier', 'views', 'out_dir'),
                   'load_template': ('kind', 'char', 'lib', 'shape_keys', 'ev', 'blob'), 'eval_mesh': ('armature',),
                   'digests': (), 'configure': ('persistent_data',)}
            for i in range(300):
                op = rng.choice(sorted(ops))
                keys = list(ops[op]) + ['zz']
                kw = {kk: rng.choice(pool) for kk in rng.sample(keys, rng.randint(0, min(4, len(keys))))}
                with self.assertRaises(B.WorkerError, msg=(op, kw)):
                    w.call(op, **kw)
            self.assertEqual(w.call('hello')['episode'], 'm1-args')
            w.conn.send_raw(desync_frame(), 30)
            rep, _ = w.conn.recv(timeout=30)
            self.assertTrue(rep.get('framing'), rep)
            with self.assertRaises((EOFError, B.wire.WireError)):
                more = w.conn.recv(timeout=30)
                self.fail(f'the worker answered after a framing error: {more}')
            w.proc.wait(60)
        finally:
            w.close()
        self.assertEqual(w.proc.returncode, 0, B.WorkerClient._tail(w.log_path))

    def test_2_smoke_three_faces_p0(self):
        """Exit 3: start, load the template, write 3 pilot L2 faces, P0 through the server: a stripped 384x512 PNG and
        a shot record per face. Exit 4 (armature off): the evaluated mesh equals the written rest, byte for byte."""
        t0 = time.time()
        w = start_worker()
        self.timings['start_s'] = round(time.time() - t0, 2)
        b = None
        try:
            w.call('begin', episode='m0-smoke')
            t0 = time.time()
            s, b = backend(w, mode='generator')
            self.timings['template_s'] = round(time.time() - t0, 2)
            d = Driver(s)
            frames, keys = [], set()
            for face in SMOKE_FACES:
                b.load_face(face, 'identity_v1')
                t0 = time.time()
                b.materialize()
                self.timings.setdefault('materialize_s', []).append(round(time.time() - t0, 3))
                meta, blobs = w.call('eval_mesh', armature=False)
                got = np.frombuffer(blobs[0], '<f4').reshape(-1, 3)
                want = WK.to_blender(b.live.rest)
                self.assertTrue(all(meta['identity_world'].values()))
                self.assertEqual(got.tobytes(), want.tobytes(), f'{face}: evaluated != written rest')
                meta2, blobs2 = w.call('eval_mesh', armature=True)
                self.assertEqual(blobs2[0], blobs[0])                    # no rig on the topo template
                frames.append(meta['frame'])
                s.begin('render', client=d.tok)
                t0 = time.time()
                r = s.handle('render', {'views': ['front'], 'tier': 'P0'}, client=d.tok)
                self.timings.setdefault('p0_s', []).append(round(time.time() - t0, 2))
                self.assertIn('ok', r, r)
                iid = r['ok'][0]['image_id']
                pub = s.handle('image_file', {'image': iid}, client=d.tok)['ok']
                s.end(True)
                size, types = png_info(pub)
                self.assertEqual(size, (384, 512))
                self.assertEqual([t for t in types if t not in ('IHDR', 'IDAT', 'IEND')], [], types)
                raw_size, raw_types = png_info(s.images[iid]['file'])
                self.assertEqual(raw_size, (384, 512))
                shot = s.images[iid]['shot']
                for k in SHOT_FIELDS:
                    self.assertIn(k, shot, k)
                # the shot names the face PART key (C1: the sha256 of the face spec), and that spec binds the rest bytes
                self.assertEqual(shot['face_key'], dict(B.C.with_keys(b.specs()))['face']['key'])
                self.assertEqual(b.specs()['face']['rest_sha256'], hashlib.sha256(b.live.rest.tobytes()).hexdigest())
                self.assertEqual((shot['tier'], shot['res'], shot['spp'], shot['clay']), ('P0', [384, 512], 16, True))
                self.assertEqual(shot['colour_model'], 'bradford')
                self.assertIsNotNone(shot['face_box'])
                keys.add(shot['face_key'])
            self.assertEqual(len(keys), 3)
            self.assertEqual(len({str(f['ctr']) for f in frames}), 3, 'head.frame was not refreshed per face')
            st = w.call('stats')
            self.timings['rss_kb'] = st['rss_kb']
            # exit 5: a second begin on one worker is refused
            with self.assertRaises(B.WorkerRefused) as cm:
                w.call('begin', episode='again')
            self.assertIn('never reused', str(cm.exception))
            # C3 in Blender: a rest blob that is not the spec's is refused, the face part is UNKNOWN until rebuilt
            specs = [sp for _, sp in B.C.with_keys(dict(b.specs(), face=dict(b.specs()['face'],
                                                                              rest_sha256='0' * 64)))]
            with self.assertRaises(B.WorkerRefused):
                w.call('materialize', blobs=[b.live.rest.tobytes()], specs=specs, blob_of={'face': 0})
            self.assertEqual(w.call('stats')['parts']['face']['status'], 'UNKNOWN')
            b.materialize()
            self.assertEqual(w.call('stats')['parts']['face']['status'], 'OK')
            # the template's own face comes back when the document has no face
            b.gen.pop('load_face')
            b.materialize()
            meta, blobs = w.call('eval_mesh', armature=False)
            fa = face_authority()
            tpl = fa.evaluate({'load': fa.load('identity_v1', TEMPLATE_FACE).ref, 'start': None, 'fit': None,
                               'mix': {}, 'sum': {}})
            self.assertEqual(blobs[0], WK.to_blender(tpl.rest).tobytes())
        finally:
            (b.close() if b is not None else w.close())

    def test_3_p0_through_the_agent_endpoint_charges_a_quarter(self):
        """Exit 7 with the real worker: begin -> handle('render', {'tier': 'P0'}) -> end charges 0.25."""
        w = start_worker()
        s = b = None
        try:
            w.call('begin', episode='m0-p0')
            s, b = backend(w)
            d = Driver(s)
            d.cell([('face.start_from', {}), ('face.adjust_nose_width', {'delta_mm': 1.5})])
            s.begin('p0', client=d.tok)
            r = s.handle('render', {'tier': 'P0'}, client=d.tok)
            e = s.end(True)
            self.assertIn('ok', r, r)
            self.assertEqual(s._used_q, 1)
            self.assertEqual(s._s_budget()['used'], 0.25)
            self.assertIn('0.25', e['status'])
        finally:
            (b.close() if b is not None else w.close())

    def test_4_live_equals_rebuild_with_mesh_digests(self):
        """X1 on the real worker (one box): the rebuild replays the exported file into a fresh worker; W, the float32
        rest, the part keys and the evaluated meshes are equal bytes. On the laptop the live worker is closed before
        the rebuild's starts (one Blender at a time); the box runs Server.verify_replay with both alive."""
        w = start_worker()
        b = None
        try:
            w.call('begin', episode='m0-x1')
            s, b = backend(w)
            d = Driver(s)
            d.cell([('face.start_from', {})])
            d.cell([('face.adjust_jaw_width', {'delta_mm': 2.25}), ('face.mix_region',
                                                                   {'region': 'nose', 'preset': face_authority()
                                                                    .presets()[3], 'share': 0.4})])
            d.cell([('face.adjust_jaw_width', {'delta_mm': -0.75}), ('face.adjust_chin_height', {'delta_mm': 1.1})])
            live = b.digests()
            text = s.export_text()
            self.assertIsNotNone(live['meshes'])
            w.close()
            t0 = time.time()
            rb = b.rebuild(text)
            self.timings['rebuild_s'] = round(time.time() - t0, 2)
            self.assertNotIn('error', rb, rb)
            self.assertEqual(rb['program'], s.doc.program(B.SD.CHAR_NS))
            self.assertEqual(rb['scene_key'], s.scene.key())
            self.assertEqual(rb['digests'], live)
        finally:
            if b is not None:
                b.close()
            else:
                w.close()

    @classmethod
    def tearDownClass(cls):
        if cls.timings:
            print('\nM0 worker timings (laptop CPU, -t 2, nice 19):', cls.timings, flush=True)


if __name__ == '__main__':
    unittest.main()
