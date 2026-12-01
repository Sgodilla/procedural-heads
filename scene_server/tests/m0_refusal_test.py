"""REVIEW1 must-fix 3 and M0 exit 9: a cell never commits a call the worker refuses later.

Three mechanisms, each tested on the authority with a fake worker (plain Python):
  1. M0 builds the face only: a primitive of any other part is refused AT CALL TIME ("not built yet"), so the worker
     never receives a spec it cannot build. expr.* and render(expression != "neutral") are refused with api.json
     v3.3's text, exactly (exit 9), and the call rolls back.
  2. Mirrors of the worker's own checks run at call time when their part is built (M1): mh_env check_light_args for
     env.add_light, the iris pattern file for eyes.set_iris_pattern; a refused call changes nothing.
  3. Checks that need Blender (mh_env's light check) run at COMMIT: Episode.end materializes the namespaces in
     backend.commit_checks first, and a worker refusal turns the commit into end(False).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import shutil  # noqa: E402
import tempfile  # noqa: E402
import unittest  # noqa: E402

from m0_common import B, S, SD, Driver, FakeWorker, data_ok, face_authority, new_server, snapshot, \
    valid_kwargs  # noqa: E402

NOT_BUILT = 'expr.* is not built yet: tier-1 tasks are neutral-only until M6 (SPEC v3.3 scope note)'


# what data_ok() checks (m0_common): the MetaHuman library and the face-control data
DATA_WHY = (f'needs the MetaHuman library and the face-control data: {B.MH_LIB}/face_model_presets.npz or '
            f'{B.E2_OUT}/controls_anchored.npz is missing (set $CHARGEN_MH_LIB and $CHARGEN_E2_OUT to the folders)')


@unittest.skipUnless(data_ok(), DATA_WHY)
class CallTimeRefusals(unittest.TestCase):
    def test_unbuilt_parts_are_refused_at_call_time(self):
        s, b = new_server(worker=FakeWorker())
        d = Driver(s)
        d.cell([('face.start_from', {})])
        names = [n for n in SD.LANG.prims if n.split('.', 1)[0] not in ('face', 'expr', 'camera')   # P4: camera
                 and n not in SD.LANG.gen_only]                    # is built on every template (B.ALWAYS_BUILT)
        self.assertGreater(len(names), 90)
        other = {}
        for n in names:
            s.begin('cell', client=d.tok)
            before = snapshot(s)
            r = s.handle(n, valid_kwargs(n, s), client=d.tok)
            self.assertIn('error', r, n)
            self.assertEqual(snapshot(s), before, n)
            if 'not built yet' not in r['error']:
                other[n] = r['error']
            s.end(True)
        # the only other refusals are the server's own checks that run before the backend (a light to remove)
        self.assertEqual(sorted(other), ['env.remove_light'], other)
        self.assertEqual(b.worker.calls, [])                      # nothing reached the worker

    def test_expr_and_non_neutral_renders_are_refused_with_the_api_text(self):
        """M0 exit 9: the api.json v3.3 words, exactly; the call rolls back; nothing is charged."""
        self.assertEqual(B.not_built_text(), NOT_BUILT)
        s, b = new_server(worker=FakeWorker())
        d = Driver(s)
        d.cell([('face.start_from', {})])
        exprs = [n for n in SD.LANG.prims if n.startswith('expr.')]
        self.assertEqual(len(exprs), 7)
        s.begin('cell', client=d.tok)
        before = snapshot(s)
        for n in exprs:
            self.assertEqual(s.handle(n, valid_kwargs(n, s), client=d.tok).get('error'), NOT_BUILT, n)
        r = s.handle('render', {'views': ['front'], 'tier': 'P1', 'expression': 'smile_mild'}, client=d.tok)
        self.assertEqual(r.get('error'), NOT_BUILT)
        self.assertEqual(snapshot(s), before)
        e = s.end(True)
        self.assertEqual(s._used_q, 0)
        self.assertNotIn('expr', ' '.join(e.get('changed', []) if isinstance(e.get('changed'), list) else []))
        self.assertEqual(b.worker.calls, [])

    def test_unbuilt_views_are_refused(self):
        s, b = new_server(worker=FakeWorker())
        d = Driver(s)
        d.cell([('face.start_from', {})])
        s.begin('cell', client=d.tok)
        before = snapshot(s)
        r = s.handle('render', {'views': ['close:nose'], 'tier': 'P1'}, client=d.tok)
        self.assertIn('not built yet', r.get('error', ''))
        self.assertEqual(snapshot(s), before)                     # nothing charged
        s.end(True)

    def test_unanchored_face_controls_and_stand_in_presets_are_refused(self):
        fa = face_authority()
        s, b = new_server()
        d = Driver(s)
        d.cell([('face.start_from', {})])
        unanchored = [n for n in SD.FACE_ADJUST if n[len('face.adjust_'):] not in fa.controls()]
        self.assertEqual(len(SD.FACE_ADJUST) - len(unanchored), 23)
        for n in unanchored:
            r = d.one(n, delta_mm=1.0)
            self.assertIn('not built yet', r.get('error', ''), n)
        r = d.one('face.mix_region', region='nose', preset='pr0001', share=0.3)     # a stand-in id: replace rule
        self.assertIn('not in the catalogue', r.get('error', ''))
        r = d.one('face.mix_region', region='nose', preset=fa.presets()[0], share=0.3)
        self.assertIn('ok', r, r)

    def test_preset_catalogue_is_the_backend_s_and_the_self_test_is_clean(self):
        s, b = new_server()
        self.assertEqual(sorted(s.catalogue['preset']), sorted(b.face.presets()))
        # the shared test authority serves the v1 machinery's mixes (unplaced_mix, P1): its one problem, and no other
        self.assertEqual(b.self_test(), [B.UNPLACED_MIX_SELF_TEST])


@unittest.skipUnless(data_ok(), DATA_WHY)
class Mirrors(unittest.TestCase):
    def test_check_light_args_is_mirrored(self):
        b = B.BlenderBackend(worker=None, face=face_authority())
        B.mirror_add_light({'kind': 'window', 'power_w': 80.0}, b)        # omitted arguments take the api defaults
        good = {'kind': 'window', 'azimuth_deg': 10.0, 'elevation_deg': 5.0, 'distance_m': 1.5, 'size_m': 0.5,
                'power_w': 80.0}
        B.mirror_add_light(good, b)
        for bad, why in (({'power_w': 0.0}, 'power_w'), ({'distance_m': -1.0}, 'distance_m'),
                         ({'gel_rgb': [1.0, -0.1, 1.0]}, 'rgb'), ({'kind': 'torch'}, 'torch'),
                         ({'azimuth_deg': float('nan')}, 'azimuth_deg'), ({'size_m': 0.0}, 'size_m'),
                         ({'gel_rgb': [1.0, 1.0]}, 'rgb'), ({'colour_from': 'sky'}, 'colour_from')):
            with self.assertRaises(S.Refused) as cm:
                B.mirror_add_light(dict(good, **bad), b)
            self.assertIn(why, str(cm.exception))

    def test_light_mirror_refuses_at_call_time_through_the_server(self):
        s, b = new_server(worker=FakeWorker(), built=('face', 'env'))
        d = Driver(s)
        d.cell([('face.start_from', {})])
        real = B.MIRRORS['env.add_light']

        def refuse(kw, be):
            raise S.Refused('env.add_light: test check')
        try:                      # the DSL clamps every out-of-range number first, so plant a refusing check
            B.MIRRORS['env.add_light'] = refuse
            s.begin('cell', client=d.tok)
            before = snapshot(s)
            r = s.handle('env.add_light', {'kind': 'window', 'power_w': 50.0}, client=d.tok)
            self.assertEqual(r.get('error'), 'env.add_light: test check')
            self.assertEqual(snapshot(s), before)
            s.end(True)
        finally:
            B.MIRRORS['env.add_light'] = real
        r = d.one('env.add_light', kind='window', power_w=50.0)
        self.assertIn('ok', r, r)
        self.assertEqual(b.worker.calls, [])                      # lazy: nothing materialized at call time

    def test_missing_iris_file_is_refused_at_call_time(self):
        # Fixture amended by ruling P5 Q11 (the assertions below are unchanged): the server checks iris
        # patterns against the pinned eyes_index.json (P5), so the fixture is a temp folder on D: holding links to
        # the real pinned index and the real Iris001 map, and nothing else. Missing pinned data fails, never skips.
        real = os.path.join(B.MH_LIB, 'eyes', 'patterns')
        for f in ('eyes_index.json', os.path.join('Iris001', 'Eyes_Color.png')):
            self.assertTrue(os.path.isfile(os.path.join(real, f)), f'the pinned iris data is missing: {f}')
        base = os.path.realpath(os.environ.get('CHARGEN_TEST_TMP') or '/data/chargen_data/agent_tmp/wp1/test_tmp')
        self.assertTrue(base.startswith('/data/'), f'CHARGEN_TEST_TMP must be a folder on D:, not {base}')
        os.makedirs(base, mode=0o700, exist_ok=True)
        pat = tempfile.mkdtemp(prefix='m0pat-', dir=base)
        self.addCleanup(shutil.rmtree, pat, True)
        os.symlink(os.path.join(real, 'eyes_index.json'), os.path.join(pat, 'eyes_index.json'))
        os.makedirs(os.path.join(pat, 'Iris001'))
        os.symlink(os.path.join(real, 'Iris001', 'Eyes_Color.png'), os.path.join(pat, 'Iris001', 'Eyes_Color.png'))
        s, b = new_server(worker=FakeWorker(), built=('face', 'eyes'), patterns_dir=pat)
        d = Driver(s)
        d.cell([('face.start_from', {})])
        names = SD.LANG.prims['eyes.set_iris_pattern']['pattern']['range']
        other = next(n for n in names if n not in ('own', 'Iris001'))
        self.assertIn('ok', d.one('eyes.set_iris_pattern', pattern='Iris001'))
        s.begin('cell', client=d.tok)
        before = snapshot(s)
        r = s.handle('eyes.set_iris_pattern', {'pattern': other}, client=d.tok)
        self.assertIn('no iris pattern', r.get('error', ''))
        self.assertEqual(snapshot(s), before)
        s.end(True)
        self.assertIn('ok', d.one('eyes.set_iris_pattern', pattern='own'))


@unittest.skipUnless(data_ok(), DATA_WHY)
class CommitTimeChecks(unittest.TestCase):
    def episode(self, refuse):
        import episode as EP
        ep = EP.Episode.__new__(EP.Episode)          # Episode's commit wrapper around a server with a fake worker
        s, b = new_server(worker=FakeWorker(refuse=refuse), built=('face', 'env'))
        b.commit_checks = frozenset({'env'})
        ep.server, ep.backend, ep.worker, ep.closed = s, b, b.worker, False
        ep._end = s.end
        s.end = ep.end
        ep.tok = s.attach('control')
        return ep, s, b

    def test_light_check_refusal_at_commit_undoes_the_cell(self):
        ep, s, b = self.episode(refuse=())
        ep.begin('setup')
        self.assertIn('ok', ep.call('face.start_from'))
        self.assertIn('ok', ep.call('env.set_grey_world'))    # P3: with env built the document needs a world (§7.3)
        self.assertTrue(ep.end(True)['ok'])
        b.worker.refuse = {'env'}                             # the fake light check refuses from the next cell on
        key, used = s.doc.key(), s._used_q
        ep.begin('lights')
        r = ep.call('env.add_light', kind='window', power_w=50.0)
        self.assertIn('ok', r, r)                    # accepted at call time (the check needs Blender) ...
        e = ep.end(True)
        self.assertFalse(e['ok'])                    # ... refused at commit: the cell changed nothing
        self.assertTrue(any('undone at commit' in n for n in e['notes']), e['notes'])
        self.assertEqual(s.doc.key(), key)
        self.assertEqual(s._used_q, used)

    def test_commit_passes_when_the_worker_accepts(self):
        ep, s, b = self.episode(refuse=())
        ep.begin('lights')
        ep.call('face.start_from')
        ep.call('env.set_grey_world')                         # P3: with env built the document needs a world (§7.3)
        ep.call('env.add_light', kind='window', power_w=50.0)
        e = ep.end(True)
        self.assertTrue(e['ok'], e)
        self.assertTrue(any(c[0] == 'materialize' for c in b.worker.calls))

    def test_face_only_cells_need_no_commit_materialize(self):
        ep, s, b = self.episode(refuse=('env',))
        ep.begin('face')
        ep.call('face.start_from')
        e = ep.end(True)
        self.assertTrue(e['ok'])
        self.assertFalse(any(c[0] == 'materialize' for c in b.worker.calls))

    def test_m0_backend_has_no_commit_checks(self):
        self.assertEqual(B.BlenderBackend(worker=None, face=face_authority()).commit_checks, frozenset())


class AuthorityPins(unittest.TestCase):
    """S55/S67: the episode process refuses to start in an interpreter that is not the pinned numpy + OpenBLAS (the
    build basis_xkernel_test passed in), before it starts a worker."""

    def test_this_interpreter_is_the_pinned_build(self):
        import episode as EP
        self.assertEqual(EP.pin_problems(), [])

    def test_an_unpinned_build_is_refused_before_any_worker(self):
        import episode as EP
        old = dict(EP.AUTHORITY_PIN)
        started = []
        real = B.WorkerClient.start
        B.WorkerClient.start = classmethod(lambda cls, *a, **k: started.append(1))
        try:
            EP.AUTHORITY_PIN['numpy'] = '0.0.0'
            self.assertEqual(len(EP.pin_problems()), 1)
            with self.assertRaises(RuntimeError) as cm:
                EP.Episode('topo:L2_1048')
            self.assertIn('not the pinned build', str(cm.exception))
            self.assertEqual(started, [])
        finally:
            EP.AUTHORITY_PIN.clear()
            EP.AUTHORITY_PIN.update(old)
            B.WorkerClient.start = real

    def test_another_python_minor_is_refused(self):
        """CPython 3.12 is pinned: the pinned numpy is a cp312 build. (W no longer depends on builtins.sum since the
        sum-fix landing: identity_spec adds with anchors_spec.lr_sum. The sum() probe below only records which sum this
        interpreter has, as PREREG_m1_entry 4.5 does.)"""
        self.assertEqual(tuple(B.AUTHORITY_PIN['python']), (3, 12))
        self.assertEqual(sum([0.1] * 10), 1.0)                       # this interpreter's sum() is the compensated one
        old = dict(B.AUTHORITY_PIN)
        try:
            B.AUTHORITY_PIN['python'] = (3, 11)
            p = B.pin_problems()
            self.assertEqual(len(p), 1, p)
            self.assertIn('the authority pins CPython 3.11', p[0])
            with self.assertRaises(RuntimeError) as cm:
                B.FaceAuthority()
            self.assertIn('not the pinned build', str(cm.exception))
        finally:
            B.AUTHORITY_PIN.clear()
            B.AUTHORITY_PIN.update(old)

    def test_the_loaded_openblas_runs_one_thread(self):
        """The LIVE thread count (read from the loaded library), not the environment variable."""
        rt = B.blas_runtime()
        self.assertEqual(rt['threads'], 1, rt)
        self.assertTrue(rt['core'], rt)

    def _child(self, code):
        """A fresh interpreter (this one) whose caller asks for 4 BLAS threads; returns its JSON line."""
        import json
        import subprocess
        env = dict(os.environ, OPENBLAS_NUM_THREADS='4', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
        pre = f'import sys, json; sys.dont_write_bytecode = True; sys.path.insert(0, {B.HERE!r})\n'
        r = subprocess.run([sys.executable, '-I', '-c', pre + code], env=env, capture_output=True, text=True,
                           timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        return json.loads(r.stdout.strip().splitlines()[-1])

    def test_a_callers_threads_do_not_win_in_the_episode_process(self):
        """M0 review MUST-FIX: episode.py sets the BLAS variables unconditionally before numpy loads, so a caller's
        OPENBLAS_NUM_THREADS=4 ends as one live thread and a clean pin check."""
        out = self._child('import episode as EP\nprint(json.dumps({"rt": EP.B.blas_runtime(), "pins": EP.pin_problems()}))')
        self.assertEqual(out['rt']['threads'], 1, out)
        self.assertEqual(out['pins'], [], out)

    def test_numpy_loaded_first_with_four_threads_is_refused(self):
        """When numpy loaded before the entry point could set the variables, the live check sees the 4 threads: the
        pin check reports it, FaceAuthority and Episode refuse (no W is computed in that interpreter)."""
        out = self._child('import numpy\nimport backend as B\nerr = None\ntry:\n    B.FaceAuthority()\n'
                          'except RuntimeError as e:\n    err = str(e)\n'
                          'print(json.dumps({"rt": B.blas_runtime(), "pins": B.pin_problems(), "err": err}))')
        self.assertEqual(out['rt']['threads'], 4, out)
        self.assertEqual(len(out['pins']), 1, out)
        self.assertIn('runs 4 threads', out['pins'][0])
        self.assertIn('not the pinned build', out['err'] or '')

    def test_variables_say_one_but_the_loaded_library_runs_four(self):
        """M0 fix-round review: the check reads the LOADED library, not the variables. numpy loads with 4 threads and
        the variables are reset to 1 afterwards: pin_problems still sees 4 and FaceAuthority refuses. After the
        library's own openblas_set_num_threads(1) the check is clean and FaceAuthority starts."""
        import textwrap
        out = self._child(textwrap.dedent('''
            import os, ctypes
            import numpy
            for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
                os.environ[k] = '1'
            import backend as B
            def refused():
                try:
                    B.FaceAuthority()
                except RuntimeError as e:
                    return str(e)
                return None
            def state():
                return {'env': [os.environ[k] for k in B.BLAS_ENV], 'rt': B.blas_runtime(), 'pins': B.pin_problems(),
                        'err': refused()}
            before = state()
            name = before['rt']['lib']
            path = next(ln.split(None, 5)[5].strip() for ln in open('/proc/self/maps')
                        if len(ln.split(None, 5)) == 6 and os.path.basename(ln.split(None, 5)[5].strip()) == name)
            lib = ctypes.CDLL(path)
            setter = next(f for f in (getattr(lib, n, None) for n in ('scipy_openblas_set_num_threads64_',
                          'openblas_set_num_threads64_', 'openblas_set_num_threads')) if f is not None)
            setter(1)
            print(json.dumps({'before': before, 'after': state()}))
            '''))
        b, a = out['before'], out['after']
        self.assertEqual(b['env'], ['1', '1', '1'], out)
        self.assertEqual(b['rt']['threads'], 4, out)
        self.assertEqual(len(b['pins']), 1, out)
        self.assertIn('runs 4 threads', b['pins'][0])
        self.assertIn('not the pinned build', b['err'] or '')
        self.assertEqual(a['rt']['threads'], 1, out)
        self.assertEqual(a['pins'], [], out)
        self.assertIsNone(a['err'], out)

    def test_face_authority_refuses_an_unpinned_build(self):
        """The guard sits in FaceAuthority too (Blender's Python ran it on the box): refused unless allowed, and an
        allowed one records why it is unpinned."""
        old = dict(B.AUTHORITY_PIN)
        try:
            B.AUTHORITY_PIN['openblas'] = '0.0.0'
            with self.assertRaises(RuntimeError) as cm:
                B.FaceAuthority()
            self.assertIn('not the pinned build', str(cm.exception))
            fa = B.FaceAuthority(allow_unpinned=True)
            self.assertEqual(len(fa.unpinned), 1)
            self.assertIn('OpenBLAS', fa.unpinned[0])
        finally:
            B.AUTHORITY_PIN.clear()
            B.AUTHORITY_PIN.update(old)


if __name__ == '__main__':
    unittest.main()
