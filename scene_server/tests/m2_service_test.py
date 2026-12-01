"""P12: the measure service as a real process on venv_tools (MediaPipe), started from this (authority) interpreter, over
its 0700 Unix socket and wire.py. M2 exits 3 and 5: the frozen files and model shas checked at start, no face-ID
runtime, one connection of our uid, fail-closed reads, a crash or a timeout taking the service down for the episode,
and the cut-D registry (only compare_shape, compare_colour, skin_colour, light and camera_pose built).

    python -I -B scene_server/tests/m2_service_test.py        ($CHARGEN_MEASURE_PYTHON: venv_tools' python)

The E9R probes read three renders in place on D: (read only) and print aggregates only; they skip when D: is absent.
"""
import hashlib
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m2_common as C  # noqa: E402
import server as S  # noqa: E402
import wire  # noqa: E402

MC, SV, rules, registry, pins = C.MC, C.SV, C.rules, C.registry, C.pins
STUB = os.path.join(C.TESTS, 'm2_service_stub.py')
TOOLS_OK = os.path.isfile(C.TOOLS_PY)
ASSETS_OK = all(os.path.isfile(os.path.join(C.MAIN_ASSETS, sub, base)) for sub, base in
                (('models/mediapipe', pins.FROZEN_MODELS['face_landmarker'][0]),
                 ('models/mediapipe', pins.FROZEN_MODELS['segmenter'][0]),
                 ('calib', pins.FROZEN_MODELS['look_v1'][0])))
TOOLS_WHY = (f'needs the measure tools Python (numpy, scipy, opencv, mediapipe): {C.TOOLS_PY} is missing '
             '(set $CHARGEN_MEASURE_PYTHON to its python)')
ASSETS_WHY = (f'needs the measure service model files: models/mediapipe/{pins.FROZEN_MODELS["face_landmarker"][0]}, '
              f'models/mediapipe/{pins.FROZEN_MODELS["segmenter"][0]} or calib/{pins.FROZEN_MODELS["look_v1"][0]} is '
              f'missing in {C.MAIN_ASSETS} (set $CHARGEN_MAIN_ASSETS to the folder)')
BOTH_WHY = TOOLS_WHY + '; or ' + ASSETS_WHY          # the reason when both are checked
E9R_WHY = f'needs the observation renders of the MetaHuman faces: {C.E9R} is missing (fixed path)'
_ASSETS = {}


def test_assets():
    """The three frozen data files copied under the temp root (sha-checked), and nothing else: no face-ID model."""
    if 'root' not in _ASSETS:
        root = C.inside(os.path.join(C.TMP(), 'assets'))
        for name, sub in (('face_landmarker', 'models/mediapipe'), ('segmenter', 'models/mediapipe'),
                          ('look_v1', 'calib')):
            base, sha = pins.FROZEN_MODELS[name]
            dst = C.inside(os.path.join(root, sub, base))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(os.path.join(C.MAIN_ASSETS, sub, base), dst)
            assert pins.sha256_file(dst) == sha, name
        for d, dirs, fs in os.walk(root):
            assert not any('buffalo' in x.lower() for x in dirs + fs)
        _ASSETS['root'] = root
    return _ASSETS['root']


def session_base():
    """CHARGEN_SESSION_BASE for the sock dirs: a 0700 folder under the temp root."""
    d = C.inside(os.path.join(C.TMP(), 'session'))
    os.makedirs(d, mode=0o700, exist_ok=True)
    os.environ['CHARGEN_SESSION_BASE'] = d
    return d


def leftover_socks():
    d = session_base()
    return sorted(x for x in os.listdir(d) if x.startswith('cgm-sock-'))


def img_msg(path, iid='r1', kind='render', tier='P1'):
    return {'id': iid, 'kind': kind, 'tier': tier, 'view': 'front', 'version': 0, 'size': None, 'shot': C.shot_m0(),
            'path': path, 'sha256': hashlib.sha256(open(path, 'rb').read()).hexdigest()}


@unittest.skipUnless(TOOLS_OK and ASSETS_OK, BOTH_WHY)
class Real(unittest.TestCase):
    """service.py itself (registry.SPECS: compare_shape built since P13 D1; its body runs in m2_shape_service_test)."""

    def setUp(self):
        session_base()
        self.tr = MC.ProcessTransport.start(python=C.TOOLS_PY, assets=test_assets(), nice=19)

    def tearDown(self):
        self.tr.close()
        self.assertIsNotNone(self.tr.proc.poll())
        self.assertEqual(leftover_socks(), [])

    def test_hello(self):
        h = self.tr.call({'op': 'hello', 'id': 0})['ok']
        self.assertEqual(h['service'], MC.SERVICE_VERSION)
        self.assertEqual(h['specs_digest'], registry.specs_digest())          # both interpreters, one table
        self.assertEqual(h['built'], ['measure.camera_pose', 'measure.compare_colour', 'measure.compare_shape',
                                      'measure.face_fit', 'measure.face_points', 'measure.hair', 'measure.light',
                                      'measure.skin_colour'])                 # fit.4: measure.hair
        self.assertEqual(h['built'], registry.built())
        self.assertTrue(h['pins_ok'])
        self.assertTrue(h['face_id_blocked'])
        self.assertEqual(h['frozen_commit'], '5b13647')
        self.assertTrue(h['python'].startswith('3.12'))
        self.assertIsNotNone(h['numpy'])
        self.assertFalse(os.path.exists(os.path.join(self.tr.sock_dir, 'measure.sock')))   # unlinked at accept

    def test_guard_clean_with_mediapipe_loaded(self):
        """Review round 2, SHOULD B: the run-time guard (import block + /proc/self/maps) holds in the real service with
        mediapipe and cv2 loaded (--warm), at hello and at close."""
        tr = MC.ProcessTransport.start(python=C.TOOLS_PY, assets=test_assets(), nice=19, args=['--warm'])
        try:
            self.assertTrue(tr.call({'op': 'hello', 'id': 0})['ok']['face_id_blocked'])
        finally:
            rep = tr.close()
        self.assertIsInstance(rep, dict)
        self.assertNotIn('fatal', rep)
        self.assertIsNotNone(tr.proc.poll())

    def test_no_second_connection(self):
        self.assertIn('ok', self.tr.call({'op': 'hello', 'id': 0}))     # the service has accepted (and unlinked)
        path = os.path.join(self.tr.sock_dir, 'measure.sock')
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        with self.assertRaises(OSError):
            s.connect(path)
        s.close()

    def test_probe_synthetic_no_face(self):
        p = C.write_png('flat64.png', 64, 64)
        rep = self.tr.call({'op': 'probe', 'id': 1, 'image': img_msg(p)})
        self.assertIn('ok', rep, rep)
        self.assertIn(rep['ok'].get('n_found', 0), (0,))

    def test_tampered_and_link_refused(self):
        p = C.write_png('tamper.png', 16, 16)
        m = img_msg(p)
        with open(p, 'ab') as f:
            f.write(b'\0')
        rep = self.tr.call({'op': 'probe', 'id': 1, 'image': m})
        self.assertEqual((rep.get('error'), rep.get('defect')), ('an input could not be read', True))
        link = C.inside(os.path.join(C.TMP(), 'tamper_link.png'))
        if not os.path.lexists(link):
            os.symlink(p, link)
        rep = self.tr.call({'op': 'probe', 'id': 2, 'image': dict(img_msg(p), path=link)})
        self.assertEqual(rep.get('error'), 'an input could not be read')
        rep = self.tr.call({'op': 'hello', 'id': 3})                         # still serving
        self.assertIn('ok', rep)

    def test_pending_measure_refused_by_service(self):
        p = C.write_png('pend.png', 16, 16)
        rep = self.tr.call({'op': 'measure', 'id': 1, 'name': 'measure.expression', 'args': {},
                            'images': {'image': [img_msg(p)]}, 'trusted': {}})       # a pending row (P14-lite)
        self.assertTrue(rep.get('refused'), rep)
        self.assertEqual(rep['error'], registry.NOT_BUILT.format(name='measure.expression'))

    def test_unknown_op_and_bad_frame(self):
        rep = self.tr.call({'op': 'exec', 'id': 1})
        self.assertNotIn('ok', rep)
        self.assertTrue(rep.get('defect') or rep.get('refused'))

    @unittest.skipUnless(C.D_OK, E9R_WHY)
    def test_probe_e9r_aggregates(self):
        out = []
        for i, rel in enumerate(C.E9R_SAMPLE):
            p = os.path.join(C.E9R, rel)
            rep = self.tr.call({'op': 'probe', 'id': 10 + i, 'image': img_msg(p, iid=f'r{i + 1}')})
            self.assertIn('ok', rep, rep.get('error'))
            out.append(rep['ok'])
        for o in out:
            self.assertTrue(o['found_plain'])
            self.assertEqual(o['n_points'], 478)
            self.assertGreaterEqual(o['n_found'], 7)
            self.assertLess(o['sd_px'], 3.0)
        print(f'  E9R probe: n={len(out)} n_found={[o["n_found"] for o in out]} '
              f'sd_px max={max(o["sd_px"] for o in out):.3f}', file=sys.stderr)


@unittest.skipUnless(TOOLS_OK, TOOLS_WHY)
class StartRefused(unittest.TestCase):
    def test_no_assets_refuses_start(self):
        session_base()
        empty = C.inside(os.path.join(C.TMP(), 'assets_empty'))
        os.makedirs(empty, exist_ok=True)
        with self.assertRaises(MC.TransportError) as cm:
            MC.ProcessTransport.start(python=C.TOOLS_PY, assets=empty, nice=19, timeout=60)
        self.assertEqual(cm.exception.kind, 'the service is not available')
        self.assertIn('frozen data files', str(cm.exception))
        self.assertEqual(leftover_socks(), [])

    def test_buffalo_beside_models_is_never_loaded(self):
        """A face-ID model folder next to the MediaPipe models changes nothing: no code path names it (S41)."""
        if not ASSETS_OK:
            self.skipTest(ASSETS_WHY)
        session_base()
        root = C.inside(os.path.join(C.TMP(), 'assets_with_decoy'))
        shutil.copytree(test_assets(), root, dirs_exist_ok=True)
        decoy = C.inside(os.path.join(root, 'models', 'buffalo_l'))
        os.makedirs(decoy, exist_ok=True)
        with open(os.path.join(decoy, 'w600k_r50.onnx'), 'wb') as f:
            f.write(b'not a model')
        tr = MC.ProcessTransport.start(python=C.TOOLS_PY, assets=root, nice=19)
        try:
            h = tr.call({'op': 'hello', 'id': 0})['ok']
            self.assertTrue(h['face_id_blocked'])
            p = C.write_png('decoy.png', 32, 32)
            self.assertIn('ok', tr.call({'op': 'probe', 'id': 1, 'image': img_msg(p)}))
        finally:
            tr.close()

    def test_assets_from_environment(self):
        """$CHARGEN_MEASURE_ASSETS stands in for --assets (a worktree or a box without <repo>/assets)."""
        if not ASSETS_OK:
            self.skipTest(ASSETS_WHY)
        session_base()
        old = os.environ.get('CHARGEN_MEASURE_ASSETS')
        os.environ['CHARGEN_MEASURE_ASSETS'] = test_assets()
        try:
            tr = MC.ProcessTransport.start(python=C.TOOLS_PY, nice=19)
        finally:
            if old is None:
                os.environ.pop('CHARGEN_MEASURE_ASSETS', None)
            else:
                os.environ['CHARGEN_MEASURE_ASSETS'] = old
        try:
            self.assertTrue(tr.call({'op': 'hello', 'id': 0})['ok']['pins_ok'])
        finally:
            tr.close()
        self.assertEqual(leftover_socks(), [])

    def test_missing_interpreter(self):
        with self.assertRaises(MC.TransportError) as cm:
            MC.ProcessTransport.start(python=C.inside(os.path.join(C.TMP(), 'no_python')))
        self.assertEqual(cm.exception.kind, 'the service is not available')


class Uid(unittest.TestCase):
    """The peer-uid check on both ends (P22's form: None or another uid is refused), on a real socket in process."""

    def test_service_refuses_other_uid(self):
        d = tempfile.mkdtemp(prefix='uid-', dir=C.TMP())
        C.inside(d)
        disp = SV.Dispatcher(specs=C.stub_specs(built=()), bodies={})
        errs = []
        orig = wire.peer_uid

        def run():
            try:
                SV.serve(d, disp, accept_timeout=10)
            except SV.StartRefused as e:
                errs.append(str(e))
        for fake in (lambda s: os.getuid() + 1, lambda s: None):
            errs.clear()
            wire.peer_uid = fake
            try:
                t = threading.Thread(target=run)
                t.start()
                path = os.path.join(d, 'measure.sock')
                t_end = time.monotonic() + 10
                while not os.path.exists(path) and time.monotonic() < t_end:
                    time.sleep(0.02)
                s = wire.connect_unix(path, timeout=2.0)
                t.join(10)
                s.close()
            finally:
                wire.peer_uid = orig
            self.assertEqual(errs, ['the peer is not our uid'])

    def serve_in_thread(self, d, accept_timeout=10):
        disp = SV.Dispatcher(specs=C.stub_specs(built=()), bodies={})
        errs = []

        def run():
            try:
                SV.serve(d, disp, accept_timeout=accept_timeout)
            except SV.StartRefused as e:
                errs.append(str(e))
        t = threading.Thread(target=run)
        t.start()
        return t, errs

    def test_service_refuses_a_peer_that_is_not_its_parent(self):
        """Review NIT f: the service takes only the process that started it (peer pid == getppid()). In process
        here, the peer is this process, not the parent; a pid the platform cannot give is refused too."""
        d = tempfile.mkdtemp(prefix='pid-', dir=C.TMP())
        C.inside(d)
        orig = wire.peer_pid
        for fake in (None, lambda s: None):
            if fake is not None:
                wire.peer_pid = fake
            try:
                t, errs = self.serve_in_thread(d)
                path = os.path.join(d, 'measure.sock')
                t_end = time.monotonic() + 10
                while not os.path.exists(path) and time.monotonic() < t_end:
                    time.sleep(0.02)
                s = wire.connect_unix(path, timeout=2.0)
                t.join(10)
                s.close()
            finally:
                wire.peer_pid = orig
            self.assertEqual(errs, ['the peer is not our parent'])

    def test_accept_timeout_removes_the_socket_dir(self):
        """Review NIT e: nobody connects in time: the service exits and leaves no socket directory behind."""
        base = session_base()
        d = tempfile.mkdtemp(prefix='cgm-sock-', dir=base)
        t, errs = self.serve_in_thread(d, accept_timeout=1)
        t.join(15)
        self.assertEqual(errs, ['no connection within 1 s'])
        self.assertFalse(os.path.exists(d))
        other = tempfile.mkdtemp(prefix='uid-', dir=C.TMP())                # not a client-made dir: left alone
        t, errs = self.serve_in_thread(other, accept_timeout=1)
        t.join(15)
        self.assertTrue(os.path.isdir(other))
        self.assertFalse(os.path.exists(os.path.join(other, 'measure.sock')))

    def test_wrong_parent_refuses_at_start(self):
        """Review round 2, n2: a service started with a --parent that is not its parent refuses at start (exit 3), never
        listens, and removes its socket directory (the watchdog would only catch it a second later)."""
        if not TOOLS_OK:
            self.skipTest(TOOLS_WHY)
        base = session_base()
        sock = tempfile.mkdtemp(prefix='cgm-sock-', dir=base)
        wrong = os.getppid() if os.getppid() != os.getpid() else 1
        p = subprocess.run([C.TOOLS_PY, '-I', '-B', STUB, '--sock', sock, '--built', '', '--accept-timeout', '20',
                            '--parent', str(wrong)], capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 3, (p.stdout[-300:], p.stderr[-300:]))
        self.assertIn('the parent process is gone', p.stderr)
        self.assertNotIn('@@MEASURE_LISTEN@@', p.stdout)
        self.assertFalse(os.path.exists(sock))

    def test_fatal_guard_reply_ends_serve(self):
        """Review round 2, SHOULD B: a failed run-time guard gives a fatal reply, and serve() exits after sending it."""
        d = tempfile.mkdtemp(prefix='fatal-', dir=C.TMP())
        C.inside(d)
        specs = C.stub_specs(built=('measure.light',))
        disp = SV.Dispatcher(specs=specs, bodies=C.stub_bodies(specs))
        orig_maps, orig_pid = SV._maps_text, wire.peer_pid
        SV._maps_text = lambda: '7f00-7f01 r-xp 0 00:00 0 /x/lib' + 'onnx' + 'runtime.so.1\n'
        wire.peer_pid = lambda s: os.getppid()                  # in process: let the peer pass as the parent
        errs = []

        def run():
            try:
                SV.serve(d, disp, accept_timeout=10)
            except SV.StartRefused as e:
                errs.append(str(e))
        t = threading.Thread(target=run, daemon=True)
        t.start()
        conn = None
        try:
            path = os.path.join(d, 'measure.sock')
            t_end = time.monotonic() + 10
            while not os.path.exists(path) and time.monotonic() < t_end:
                time.sleep(0.02)
            conn = wire.Conn(wire.connect_unix(path, timeout=2.0))
            conn.send({'op': 'hello', 'id': 0})
            h, _ = conn.recv(timeout=10)
            self.assertFalse(h['ok']['face_id_blocked'])
            conn.send({'op': 'measure', 'id': 1, 'name': 'measure.nope'})
            rep, _ = conn.recv(timeout=10)
            self.assertTrue(rep.get('fatal'), rep)
            self.assertEqual(rep.get('error'), 'the service stopped')
            t.join(10)
            self.assertFalse(t.is_alive(), 'serve() kept running after a fatal reply')
        finally:
            if conn is not None:
                conn.close()                                    # a serve() still reading gets EOF and returns
            t.join(10)
            SV._maps_text, wire.peer_pid = orig_maps, orig_pid
        self.assertEqual(errs, [])

    def test_client_refuses_a_service_that_is_not_its_child(self):
        """Review NIT f: the client takes only its own child as the peer (peer pid == proc.pid)."""
        if not TOOLS_OK:
            self.skipTest(TOOLS_WHY)
        session_base()
        orig = wire.peer_pid
        wire.peer_pid = lambda s: 1
        try:
            with self.assertRaises(MC.TransportError) as cm:
                MC.ProcessTransport.start(python=C.TOOLS_PY, script=STUB, args=['--built', ''], nice=19)
        finally:
            wire.peer_pid = orig
        self.assertIn('not our child', str(cm.exception))
        self.assertEqual(leftover_socks(), [])

    def test_client_refuses_other_uid(self):
        if not (TOOLS_OK and ASSETS_OK):
            self.skipTest(BOTH_WHY)
        session_base()
        orig = wire.peer_uid
        wire.peer_uid = lambda s: None
        try:
            with self.assertRaises(MC.TransportError) as cm:
                MC.ProcessTransport.start(python=C.TOOLS_PY, assets=test_assets(), nice=19)
        finally:
            wire.peer_uid = orig
        self.assertIn('not our uid', str(cm.exception))
        self.assertEqual(leftover_socks(), [])


@unittest.skipUnless(TOOLS_OK, TOOLS_WHY)
class StubProcess(unittest.TestCase):
    """The real process and socket with stub bodies (m2_service_stub.py): cut D, a crash, a timeout."""

    def setUp(self):
        session_base()
        tag = self.id().rsplit('.', 1)[-1]
        self.files = {k: C.write_png(f'{tag}_{k}.png', colour=c)
                      for k, c in (('ref1', (90, 70, 50)), ('r1', (100, 80, 60)), ('r2', (110, 85, 65)))}
        self.server = C.FakeServer({'r1': C.rec('r1', self.files['r1']), 'r2': C.rec('r2', self.files['r2']),
                                    'ref1': C.rec('ref1', self.files['ref1'], kind='reference')})
        self.clients = []

    def tearDown(self):
        for c in self.clients:
            t = c.transport
            c.close()
            if t is not None and t.proc is not None:
                self.assertIsNotNone(t.proc.poll())
        self.assertEqual(leftover_socks(), [])

    def client(self, built=C.CUT_D, extra=(), timeout=MC.CALL_TIMEOUT):
        specs = C.stub_specs(built=built)
        args = ['--built', ','.join(built)] + list(extra)
        faults = []
        c = MC.MeasureClient(starter=lambda: MC.ProcessTransport.start(python=C.TOOLS_PY, script=STUB, args=args,
                                                                      nice=19),
                             specs=specs, refused=S.Refused, infra_faults=faults, timeout=timeout)
        self.clients.append(c)
        return c, faults

    def refused(self, c, name, kw):
        with self.assertRaises(S.Refused) as cm:
            c.measure(name, kw, self.server)
        return str(cm.exception)

    def test_cut_d_registry_real_process(self):
        c, faults = self.client()
        for n, kw, kind in (('measure.light', {'image': 'r1'}, 'light'),
                            ('measure.camera_pose', {'image': 'r1'}, 'pose'),
                            ('measure.skin_colour', {'image': 'r1', 'region': 'cheeks'}, 'colour'),
                            ('measure.compare_colour', {'ref': 'ref1', 'render': 'r1', 'region': 'cheeks'}, 'colour'),
                            ('measure.compare_shape', {'refs': ['ref1'], 'renders': ['r1']}, 'shape')):
            out = c.measure(n, kw, self.server)
            self.assertEqual(out['kind'], kind, n)
            self.assertEqual(out['value'], C.stub_value(n), n)
        self.assertEqual(c.hello['built'], sorted(C.CUT_D))
        self.assertNotEqual(c.hello['python'], None)
        for n in ('measure.compare_edit', 'measure.expression', 'measure.skin_detail', 'measure.segment',
                  'measure.face_points', 'measure.hair', 'measure.iris_colour', 'measure.brows'):
            kw = {'image_a': 'r1', 'image_b': 'r2'} if n == 'measure.compare_edit' else {'image': 'r1'}
            self.assertEqual(self.refused(c, n, kw), registry.NOT_BUILT.format(name=n))
        self.assertEqual(faults, [])
        self.assertEqual(len(c.priv_log), 5)

    def test_crash_takes_the_service_down(self):
        c, faults = self.client(extra=['--crash', 'measure.light'])
        self.assertEqual(c.measure('measure.camera_pose', {'image': 'r1'}, self.server)['kind'], 'pose')
        tr = c.transport
        t = self.refused(c, 'measure.light', {'image': 'r1'})
        self.assertIn('(the service stopped; ref', t)
        self.assertEqual([f['kind'] for f in faults], ['measure_service'])
        self.assertEqual(tr.proc.poll(), 17)
        self.assertIsNone(c.transport)
        t2 = self.refused(c, 'measure.camera_pose', {'image': 'r1'})          # no restart
        self.assertIn('(the service is not available; ref', t2)
        self.assertEqual(len(faults), 1)

    def test_decoded_size_checked(self):
        """Review R24: a body's decode (ctx.rgb) refuses an image whose pixels are not the record's size."""
        c, faults = self.client(extra=['--rgb', 'measure.light'])
        self.assertEqual(c.measure('measure.light', {'image': 'r1'}, self.server)['kind'], 'light')
        self.server.images['r2']['size'] = [9, 6]                         # the file is 8 x 6
        t = self.refused(c, 'measure.light', {'image': 'r2'})
        self.assertIn('(an input could not be read; ref', t)
        self.assertIn('is not the record size', c.details.items[-1]['detail'])
        self.assertEqual(faults, [])

    def test_runtime_guard_takes_the_service_down(self):
        """Review round 2, SHOULD B: a body that removes the import block (operator.attrgetter('meta_' + 'path'); no
        face-ID module is loaded) is caught by the guard after its measure: nothing is served, the service goes down
        as an infra fault, and it is not restarted."""
        c, faults = self.client(extra=['--evade', 'measure.light'])
        self.assertEqual(c.measure('measure.camera_pose', {'image': 'r1'}, self.server)['kind'], 'pose')
        tr = c.transport
        t = self.refused(c, 'measure.light', {'image': 'r1'})
        self.assertIn('(the service stopped; ref', t)
        self.assertEqual([f['kind'] for f in faults], ['measure_service'])
        self.assertIn('face-ID guard', c.details.items[-1]['detail'])
        self.assertEqual(c.priv_log[-1]['name'], 'measure.camera_pose')        # the evading call was not logged
        self.assertIsNone(c.transport)
        self.assertIsNotNone(tr.proc.poll())
        self.assertIn('(the service is not available; ref', self.refused(c, 'measure.camera_pose', {'image': 'r1'}))

    def test_fresh_pycache_prefix(self):
        """Review NIT i: the service runs with -X pycache_prefix=<a fresh empty dir in its socket dir>, so no stale
        in-tree .pyc is read; nothing is written there (-B) and the dir goes with the socket dir."""
        c, faults = self.client()
        c.measure('measure.light', {'image': 'r1'}, self.server)
        tr = c.transport
        self.assertIn('-X', tr.cmd)
        i = tr.cmd.index('-X')
        opt = tr.cmd[i + 1]
        self.assertTrue(opt.startswith('pycache_prefix='))
        pyc = opt.split('=', 1)[1]
        self.assertEqual(os.path.dirname(pyc), tr.sock_dir)
        self.assertEqual(os.listdir(pyc), [])
        self.assertIn('-B', tr.cmd)
        self.assertIn('-I', tr.cmd)
        c.close()
        self.assertFalse(os.path.exists(pyc))

    def test_service_exits_when_its_parent_dies(self):
        """Review NIT e: a service whose parent (the episode process) dies exits within a few seconds and removes
        its socket directory: while it waits (listening), and when the parent is gone before it starts serving."""
        base = session_base()
        code = ('import os, subprocess, sys, time\n'
                'p = subprocess.Popen([sys.argv[1], "-I", "-B", sys.argv[2], "--sock", sys.argv[3], "--built", "",'
                ' "--accept-timeout", "60", "--parent", str(os.getpid())], start_new_session=True,'
                ' stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n'
                'sock = sys.argv[3] + "/measure.sock"\n'
                'end = time.time() + (30 if sys.argv[4] == "1" else 0)\n'
                'while not os.path.exists(sock) and time.time() < end:\n'
                '    time.sleep(0.05)\n'
                'print(p.pid, int(os.path.exists(sock)), flush=True)\n')
        for wait in ('1', '0'):
            sock = tempfile.mkdtemp(prefix='cgm-sock-', dir=base)
            out = subprocess.run([sys.executable, '-I', '-B', '-c', code, C.TOOLS_PY, STUB, sock, wait],
                                 capture_output=True, text=True, timeout=60)
            pid, listened = (int(x) for x in out.stdout.split()[:2])
            if wait == '1':
                self.assertEqual(listened, 1)                       # it was serving when the parent died
            t_end = time.monotonic() + 20
            gone = False
            while time.monotonic() < t_end:
                try:
                    with open(f'/proc/{pid}/status') as f:
                        state = [x for x in f.read().splitlines() if x.startswith('State:')][0]
                    cmd = open(f'/proc/{pid}/cmdline', 'rb').read()
                    if b'm2_service_stub.py' not in cmd or ' Z ' in state + ' ':
                        gone = True
                        break
                except (OSError, IndexError):
                    gone = True
                    break
                time.sleep(0.2)
            self.assertTrue(gone, f'the orphaned service is still running (wait {wait})')
            t_end = time.monotonic() + 5
            while os.path.exists(sock) and time.monotonic() < t_end:
                time.sleep(0.1)
            self.assertFalse(os.path.exists(sock), wait)

    def test_timeout_takes_the_service_down(self):
        c, faults = self.client(extra=['--sleep', 'measure.light:30'], timeout=2.0)
        self.assertEqual(c.measure('measure.camera_pose', {'image': 'r1'}, self.server)['kind'], 'pose')
        tr = c.transport
        t0 = time.monotonic()
        t = self.refused(c, 'measure.light', {'image': 'r1'})
        self.assertLess(time.monotonic() - t0, 20.0)
        self.assertIn('(the service timed out; ref', t)
        self.assertEqual(len(faults), 1)
        self.assertIsNotNone(tr.proc.poll())                               # its process group was stopped
        self.assertFalse(os.path.exists(tr.sock_dir))


if __name__ == '__main__':
    unittest.main()
