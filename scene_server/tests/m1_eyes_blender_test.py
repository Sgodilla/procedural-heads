"""P5 Blender and parity tests of the eyes part (prim/eyes_build.py through worker.Worker.dispatch, in process), P5
PREREG draft 2 §8.2-§8.3 (B-1 .. B-15, and P-4's server side). chargen scene_server, 15 Nov 2026.

    M0_BLENDER=1 nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_eyes_blender_test.py

The plain-Python side makes the inputs (the template rest and RI-E3's 12 face rests from the FaceAuthority, into the
D: test folder: MetaHuman-derived, never on ext4 or in git) and runs THREE laptop Blender processes, one at a time
(-t 2, nice 19, MemAvailable >= 6 GB, no other laptop Blender), each with this file as its script and a job file:
  live   one worker, the server's own path, every build in one session: B-14, B-12, then the test-only eye fixture
         (Q3 of 20:50: DiffuseUV from topology_lod0.npz's corner UVs and mh_parts.eye_material on the topo head's
         eyeballs, a hidden material on the shell, scene.mfst['maps']), B-1, B-3, B-5, B-7..B-10, B-13, B-15, B-11,
         the server side of P-1, P-2 and P-4, B-4's 30-step sequence, and B-6 last (it turns the cornea on);
  fresh1 a fresh worker builds B-4's final state once;
  fresh2 a fresh worker builds face r00 with the default eyes once (B-3's state A; B-2).
The parity runs against the older character generator (P-1 .. P-4's generator side) are not here: that generator is not
in this repository.
Every result is a digest, a sha256, a boolean or a time; results go to the D: test folder. No render.
Inputs (draft 2 §7.3, §8.7): the eye map eye_0_default/Eyes_Color.png, Eyes_Normal.png and the 9 patterns, read in
place from D:; RI-E3 cells random.Random(20261501); B-4 random.Random(20261503); B-11 random.Random(20261504); P-2
cids "p5_ri_e2_kk" (salt iris_v1).
"""
import hashlib
import json
import os
import sys
import time

TESTS = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(TESTS)
ROOT = os.path.dirname(SS)
MH_LIB = os.environ.get('CHARGEN_MH_LIB') or '/data/chargen_data/metahuman/lib_2026-11-10/mh_lib'
EYE_MAP = os.path.join(MH_LIB, 'eyes', 'eye_0_default', 'Eyes_Color.png')
EYE_NORMAL = os.path.join(MH_LIB, 'skins2k', 'constants', 'Eyes_Normal.png')
PATTERNS_DIR = os.path.join(MH_LIB, 'eyes', 'patterns')
TEST_TMP_DEFAULT = '/data/chargen_data/agent_tmp/p5_eyes/test_tmp'
EYES3 = ('eyeLeft_lod0_mesh', 'eyeRight_lod0_mesh', 'eyeshell_lod0_mesh')
OCC_SETTINGS = ({'top_strength': 0.8, 'bottom_strength': 0.25}, {'top_strength': 0.0, 'bottom_strength': 0.0},
                {'top_strength': 1.0, 'bottom_strength': 1.0}, {'top_strength': 0.5, 'bottom_strength': 0.0})

try:
    import bpy  # noqa: F401
    INSIDE = True
except ImportError:
    INSIDE = False


def _sha(b):
    return hashlib.sha256(b).hexdigest()


# ===================================================================================================== inside Blender
if INSIDE:
    import numpy as np

    sys.path.insert(0, SS)
    sys.path.append(os.path.join(ROOT, 'design', 'primitives', 'serverlib'))   # P4: wb_rule (the camera spec)
    import cache as C  # noqa: E402
    import digest as DG  # noqa: E402
    import worker as WK  # noqa: E402
    from prim import camera as PC  # noqa: E402
    from prim import eyes as E  # noqa: E402
    from prim import eyes_build as EB  # noqa: E402

    _UV = {}

    def install_fixture(head):
        """TEST-ONLY (Q3 of 20:50): DiffuseUV on the eyeballs and the shell from topology_lod0.npz's corner UVs,
        mh_parts.eye_material on both eyeballs, a hidden material on the shell. Returns the maps dict."""
        import mh_parts
        if not _UV:
            z = np.load(os.path.join(MH_LIB, 'identities', 'topology_lod0.npz'), allow_pickle=False)
            _UV.update({n: np.asarray(z[f'm{WK.MESH_NAMES.index(n)}_corner_uv'], np.float32) for n in EYES3})
        for name in EYES3:
            me = head.meshes[name].data
            cu = _UV[name]
            assert len(me.loops) == len(cu), (name, len(me.loops), len(cu))
            uv = me.uv_layers.new(name='DiffuseUV')
            uv.data.foreach_set('uv', np.ascontiguousarray(cu).ravel())
        P = dict(mh_parts.PART_DEFAULTS)
        maps = {'eyes_color': {'path': EYE_MAP}, 'eyes_normal': {'path': EYE_NORMAL}}
        mat = mh_parts.eye_material(maps, P, {'fallbacks': []}, name='MH_eye_p5fixture')
        for name in EYES3[:2]:
            me = head.meshes[name].data
            me.materials.clear()
            me.materials.append(mat)
        hid = mh_parts.hidden_material('MH_hidden_p5fixture')
        sh = head.meshes['eyeshell_lod0_mesh'].data
        sh.materials.clear()
        sh.materials.append(hid)
        bpy.context.view_layer.update()
        return maps

    def head_record(head, scene_like):
        """The compared state of one head: the eye material, the shell material, the shell's evaluated local
        positions, every mesh's, eyes_state, the shell's neutral_co."""
        loc, _ = WK.eval_local(head.meshes, armature=True)
        mats = {n: [DG.material_digest(WK.describe_material(s.material)) for s in head.meshes[n].material_slots]
                for n in WK.MESH_NAMES}
        st, facts = EB.eyes_state(scene_like)
        nc = head.neutral_co.get('eyeshell_lod0_mesh') if getattr(head, 'neutral_co', None) else None
        return {'eye_mat': mats['eyeLeft_lod0_mesh'][0], 'eye_mat_r': mats['eyeRight_lod0_mesh'][0],
                'shell_mat': mats['eyeshell_lod0_mesh'][0], 'shell_eval': DG.mesh_digest({'s': loc['eyeshell_lod0_mesh']}),
                'per_mesh': {n: DG.mesh_digest({n: v}) for n, v in loc.items()},
                'mats_other': {n: v for n, v in mats.items() if n not in EYES3},
                'eyes_state': st, 'attrs': facts['shell']['attributes'] if facts['shell'] else None,
                'neutral_shell': _sha(np.ascontiguousarray(nc, '<f8').tobytes()) if nc is not None else None}

    class Live:
        """One worker, the server's own path (Worker.dispatch in process)."""

        def __init__(self, job):
            self.job = job
            self.rests = dict(np.load(job['rests'], allow_pickle=False))
            raw = os.path.join(job['work'], 'raw')
            os.makedirs(raw, mode=0o700, exist_ok=True)
            self.w = WK.Worker({'device': 'CPU', 'lib': MH_LIB, 'out': job['work'], 'raw': raw,
                                'patterns': PATTERNS_DIR})
            self.w.dispatch({'op': 'begin', 'episode': 'p5_' + job['mode']}, [])
            self.w.dispatch({'op': 'load_template', 'kind': 'topo', 'lib': MH_LIB, 'blob': 0},
                            [self.rests['tpl'].astype('<f4').tobytes()])
            self.sc = self.w.scene
            self.table = E.load_table(PATTERNS_DIR)
            self.n_built = 0

        def spec(self, iris, occ):
            slots = {}
            for row, pairs in E.ROWS.items():
                slots[(row, ())] = {a: iris[k] for a, k in pairs}
            gen = {E.GEN_KEY: E.occlusion_set(None, dict(occ))}
            return E.eyes_spec(slots, gen, self.table)

        def materialize(self, rest_id, iris, occ, eyes=True):
            if rest_id == 'tpl':
                face, blobs, bo = {'template': 'topo:L2_1048', 'rest_sha256': None, 'source': None}, [], {}
            else:
                b = self.rests[rest_id].astype('<f4').tobytes()
                face, blobs, bo = {'template': 'topo:L2_1048', 'rest_sha256': _sha(b), 'source': None}, [b], {'face': 0}
            sp = {'face': face, 'env': {'rig': 'studio', 'az_offset_deg': 20.0}, 'camera': PC.default_spec()}
            if eyes:
                sp['eyes'] = self.spec(iris, occ)
            order = C.with_keys(sp)
            out, _ = self.w.dispatch({'op': 'materialize', 'specs': [s for _, s in order], 'blob_of': bo}, blobs)
            self.n_built += 1
            return out

        def record(self):
            return head_record(self.sc.head, self.sc)

    def defaults_iris():
        return E.resolve({})

    # ------------------------------------------------------------------------------------------------- live job
    def run_live(job, res):
        res.update({'checks': {}, 'cases': {}, 'timing': {}})
        ck = res['checks']
        L = Live(job)
        sc, head, w = L.sc, L.sc.head, L.w
        dflt, occ0 = defaults_iris(), dict(E.OCC_DEFAULT)
        # B-14 (Q3 must, runtime half): the topo head has no UV map and no eye material, and no mfst
        ck['B14_topo_no_uv'] = all(len(head.meshes[n].data.uv_layers) == 0 for n in EYES3)
        ck['B14_topo_grey'] = all(head.meshes[n].data.materials[0].as_pointer() == sc.grey().as_pointer()
                                  for n in EYES3)
        ck['B14_topo_no_mfst'] = sc.mfst is None
        # B-12: eyes on the bare topo template are refused with the fixed text; 'eyes' stays UNKNOWN
        try:
            L.materialize('tpl', dflt, occ0)
            ck['B12_refused'] = False
        except WK.Refusal as e:
            ck['B12_refused'] = 'no eye map or eye material' in str(e)
        ck['B12_unknown'] = w.cache.status('eyes') == C.UNKNOWN and w.cache.status('face') == C.OK
        ck['B12_memo_cleared'] = sc.eyes_memo.get('iris') is None
        maps = install_fixture(head)
        sc.mfst = {'maps': maps}
        # the defaults on the template face
        L.materialize('tpl', dflt, occ0)
        base = L.record()
        res['cases']['P1_defaults'] = base
        ck['B6_after_build'] = all(EB.cornea_facts(sc).values())
        f = EB.eyes_state(sc)[1]['shell']
        ck['B8_shell_state'] = (f['hide_render'] is False and f['visible_shadow'] is False and
                                [m['type'] for m in f['modifiers']] == ['DISPLACE'] and
                                all(f['attributes'][a] is not None for a in EB.OCC_ATTRS))
        import mh_head                                     # head.frame's eyes are world means of the eyeballs
        ec = [np.asarray(x, np.float64) for x in head.frame[2]]
        mean = [mh_head.eval_world_verts(head.meshes[n]).astype(np.float64).mean(0) for n in EYES3[:2]]
        dev = min(max(float(np.abs(ec[0] - mean[0]).max()), float(np.abs(ec[1] - mean[1]).max())),
                  max(float(np.abs(ec[0] - mean[1]).max()), float(np.abs(ec[1] - mean[0]).max())))
        ck['B8_eye_centres'] = dev < 1e-6
        res['timing']['B8_eye_centre_dev_m'] = dev
        sh = head.meshes['eyeshell_lod0_mesh'].data
        att = {a: np.empty(len(sh.attributes[a].data), np.float32) for a in EB.OCC_ATTRS}
        for a in EB.OCC_ATTRS:
            sh.attributes[a].data.foreach_get('value', att[a])
        ck['B8_attrs_finite'] = all(bool(np.isfinite(v).all()) for v in att.values())
        res['timing']['B8_d_median_mm'] = {a: float(np.median(v[v < 90])) for a, v in att.items()}
        # B-1 / P-1: each single-argument case on the template face; then the same cases again in reverse
        p1 = job['p1']
        for c in p1:
            L.materialize('tpl', c['iris'], c['occ'])
            res['cases'][c['id']] = L.record()
        rev = {}
        for c in reversed(p1):
            L.materialize('tpl', c['iris'], c['occ'])
            rev[c['id']] = L.record()['eye_mat']
        ck['B1_repeat_equal'] = all(rev[c['id']] == res['cases'][c['id']]['eye_mat'] for c in p1)
        one = [c for c in p1 if c.get('single')]
        ck['B1_eye_changes'] = all(res['cases'][c['id']]['eye_mat'] != base['eye_mat'] for c in one)
        ck['B1_shell_unchanged'] = all(res['cases'][c['id']]['shell_mat'] == base['shell_mat'] and
                                       res['cases'][c['id']]['shell_eval'] == base['shell_eval'] for c in one)
        ck['B1_one_material_both_eyes'] = all(r['eye_mat'] == r['eye_mat_r'] for r in res['cases'].values())
        ck['B7_iris_leaves_meshes'] = all(res['cases'][c['id']]['per_mesh'] == base['per_mesh'] for c in one)
        ck['B7_iris_leaves_other_materials'] = all(res['cases'][c['id']]['mats_other'] == base['mats_other']
                                                   for c in one)
        # B-10: pattern switches leave no 0-user pattern image
        root = os.path.realpath(PATTERNS_DIR) + os.sep

        def pattern_images():
            return [(im.users, im.name) for im in bpy.data.images if im.source == 'FILE' and
                    os.path.realpath(bpy.path.abspath(im.filepath)).startswith(root)]
        b10 = []
        for p in ('Iris001', 'Iris002', 'own'):
            L.materialize('tpl', dict(dflt, pattern=p), occ0)
            pi = pattern_images()
            b10.append(all(u > 0 for u, _ in pi) and len(pi) == (0 if p == 'own' else 1))
        ck['B10_no_orphans'] = all(b10)
        # B-9: the occlusion values reach the shell material; each setting differs
        occ_d = []
        for o in OCC_SETTINGS:
            L.materialize('tpl', dflt, o)
            occ_d.append(L.record()['shell_mat'])
        ck['B9_occ_distinct'] = len(set(occ_d)) == len(OCC_SETTINGS) and occ_d[0] == base['shell_mat']
        # B-3 / B-5 / B-7: face A, B, A with the default eyes; the iris is skipped on a face edit
        n0 = sc.eyes_memo.get('n_iris', 0)
        L.materialize('r00', dflt, occ0)
        rec_a1 = L.record()
        n1 = sc.eyes_memo.get('n_iris', 0)
        L.materialize('r01', dflt, occ0)
        rec_b = L.record()
        n2 = sc.eyes_memo.get('n_iris', 0)
        L.materialize('r00', dflt, occ0)
        rec_a2 = L.record()
        res['cases']['B3_A'] = rec_a2
        ck['B5_skip_on_face_edit'] = (n1 - n0, n2 - n1, sc.eyes_memo.get('n_iris', 0) - n2) == (0, 0, 0)
        ck['B3_A_B_A_equal'] = rec_a1 == rec_a2
        ck['B7_face_leaves_eye_material'] = rec_a1['eye_mat'] == rec_b['eye_mat'] == base['eye_mat']
        ck['B3_B_differs'] = rec_b['shell_eval'] != rec_a1['shell_eval']
        L.materialize('r00', dict(dflt, melanin=3.0), occ0)
        ck['B5_iris_edit_builds'] = sc.eyes_memo.get('n_iris', 0) == n2 + 1
        # B-13: one field changed by hand changes eyes_state; restored, it is equal again
        s0 = EB.eyes_state(sc)[0]
        o = head.meshes['eyeshell_lod0_mesh']
        b13 = []
        o.hide_render = True
        b13.append(EB.eyes_state(sc)[0] != s0)
        o.hide_render = False
        b13.append(EB.eyes_state(sc)[0] == s0)
        md = o.modifiers['mh_occ_offset']
        st0 = md.strength
        md.strength = st0 * 2
        b13.append(EB.eyes_state(sc)[0] != s0)
        md.strength = st0
        at = o.data.attributes['mh_occ_top']
        v0 = at.data[0].value
        at.data[0].value = v0 + 1.0
        b13.append(EB.eyes_state(sc)[0] != s0)
        at.data[0].value = v0
        b13.append(EB.eyes_state(sc)[0] == s0)
        ck['B13_state_sees_fields'] = all(b13)
        # B-15: an iris step that fails half-way (after it removed its nodes) is never skipped afterwards
        import mh_eyes
        X = dict(dflt, pattern='Iris004', melanin=1.2)
        L.materialize('tpl', X, occ0)
        x_rec = L.record()['eye_mat']
        real = mh_eyes.analyse_map
        calls = {'n': 0}

        def failing(px):
            calls['n'] += 1
            raise RuntimeError('p5 B-15 injected failure')
        mh_eyes.analyse_map = failing
        try:
            L.materialize('tpl', dict(X, pattern='Iris006'), occ0)
            ck['B15_failed'] = False
        except Exception as e:                              # noqa: BLE001 - the injected failure
            ck['B15_failed'] = 'injected failure' in str(e) and w.cache.status('eyes') == C.UNKNOWN
        finally:
            mh_eyes.analyse_map = real
        ck['B15_memo_cleared'] = sc.eyes_memo.get('iris') is None and calls['n'] == 1
        L.materialize('tpl', X, occ0)
        ck['B15_rebuilt_equal'] = L.record()['eye_mat'] == x_rec
        # B-5b: a pattern file whose bytes are not the table's is refused
        tab = dict(sc.eyes_memo['table'])
        sc.eyes_memo['table'] = dict(tab, Iris007='0' * 64)
        try:
            spec = L.spec(dict(dflt, pattern='Iris007'), occ0)
            spec['pattern_sha256'] = '0' * 64
            order = C.with_keys({'face': {'template': 'topo:L2_1048', 'rest_sha256': None, 'source': None},
                                 'eyes': spec, 'env': {'rig': 'studio', 'az_offset_deg': 20.0},
                                 'camera': PC.default_spec()})
            w.dispatch({'op': 'materialize', 'specs': [s for _, s in order], 'blob_of': {}}, [])
            ck['B5b_bytes_refused'] = False
        except WK.Refusal as e:
            ck['B5b_bytes_refused'] = 'not the pinned one' in str(e)
        finally:
            sc.eyes_memo['table'] = tab
        # P-2: 40 draws x the occlusion settings, template face
        for c in job['p2']:
            L.materialize('tpl', c['iris'], c['occ'])
            res['cases'][c['id']] = L.record()
        # P-4: the 12 face rests at draw 0
        for c in job['p4']:
            L.materialize(c['rest'], c['iris'], c['occ'])
            res['cases'][c['id']] = L.record()
        # B-11: timing of the eyes build after a face edit (report only)
        real_build = sc.build_eyes
        times = []

        def timed(spec):
            t = time.perf_counter()
            r = real_build(spec)
            times.append((time.perf_counter() - t, r['iris']))
            return r
        sc.build_eyes = timed
        try:
            for rid in job['b11']:
                L.materialize(rid, job['p4'][0]['iris'], occ0)
        finally:
            sc.build_eyes = real_build
        ts = sorted(t for t, kind in times if kind == 'skipped')
        res['timing']['B11_eyes_after_face_edit_s'] = {'n': len(ts), 'p50': ts[len(ts) // 2] if ts else None,
                                                       'p95': ts[min(len(ts) - 1, int(0.95 * len(ts)))] if ts else None}
        ti = []
        for k in range(6):
            t = time.perf_counter()
            L.materialize('tpl', dict(dflt, melanin=0.5 + 0.3 * k), occ0)
            ti.append(time.perf_counter() - t)
        res['timing']['B11_iris_edit_materialize_s'] = sorted(ti)
        # B-4: the 30-step mixed sequence; the final state goes to fresh1
        cur = {'rest': 'tpl', 'iris': dict(dflt), 'occ': dict(occ0)}
        for st in job['b4']:
            if st['kind'] == 'face':
                cur['rest'] = st['rest']
            elif st['kind'] == 'iris':
                cur['iris'][st['key']] = st['value']
            else:
                cur['occ'] = dict(st['occ'])
            L.materialize(cur['rest'], cur['iris'], cur['occ'])
        res['b4_final'] = cur
        res['cases']['B4_final'] = L.record()
        # B-6 last: the positive control turns the cornea on; the check and the next build refuse
        try:
            mh_eyes.apply_cornea(head, maps, scene=sc.stage.env)
        except Exception as e:                              # noqa: BLE001 - recorded: the check below then fails
            ck['B6_apply_cornea_raised'] = f'{type(e).__name__}: {str(e)[:300]}'
        try:
            EB.assert_cornea_off(sc)
            ck['B6_positive_control'] = False
        except E.EyesRefused as e:
            ck['B6_positive_control'] = 'the cornea is on' in str(e)
        f = EB.cornea_facts(sc)
        ck['B6_facts_off'] = sorted(k for k, v in f.items() if not v)
        try:
            L.materialize('tpl', dict(dflt, melanin=2.2), occ0)
            ck['B6_build_refused'] = False
        except WK.Refusal as e:
            ck['B6_build_refused'] = 'the cornea is on' in str(e)
        res['n_materialize'] = L.n_built
        return res

    def run_fresh(job, res):
        L = Live(job)
        maps = install_fixture(L.sc.head)
        L.sc.mfst = {'maps': maps}
        st = job['state']
        L.materialize(st['rest'], st['iris'], st['occ'])
        res['record'] = L.record()
        if job.get('defaults_call_again'):                 # B-2: the defaults-only spec again builds nothing
            out = L.materialize(st['rest'], st['iris'], st['occ'])
            res['rebuilt'] = out['built']
        return res

    def run_quick(job, res):
        """The mutant harness's short job (m1_eyes_mutants.py): the B-3 sequence A, B, A (compared with a fresh
        worker's A by the plain side), B-10's pattern switch, a T3 ok-False injection and B-15's half-done iris."""
        import mh_eyes
        ck = res['checks'] = {}
        L = Live(job)
        sc = L.sc
        sc.mfst = {'maps': install_fixture(sc.head)}
        dflt, occ0 = defaults_iris(), dict(E.OCC_DEFAULT)
        try:
            L.materialize('r00', dflt, occ0)
        except Exception as e:                              # noqa: BLE001 - recorded for the harness (M-8)
            res['first_error'] = f'{type(e).__name__}: {str(e)[:400]}'
            return res
        L.materialize('r01', dflt, occ0)
        L.materialize('r00', dflt, occ0)
        res['record_A'] = L.record()
        root = os.path.realpath(PATTERNS_DIR) + os.sep
        for p in ('Iris001', 'Iris002', 'own'):
            L.materialize('r00', dict(dflt, pattern=p), occ0)
        ck['orphans'] = sum(1 for im in bpy.data.images if im.source == 'FILE' and im.users == 0 and
                            os.path.realpath(bpy.path.abspath(im.filepath)).startswith(root))
        real_apply = mh_eyes.apply_iris
        mh_eyes.apply_iris = lambda *a, **k: {'ok': False, 'why': 'p5 quick: injected ok False'}
        try:
            L.materialize('r00', dict(dflt, melanin=2.5), occ0)
            ck['T3_refused'] = False
        except Exception as e:                              # noqa: BLE001
            ck['T3_refused'] = 'the iris step failed' in str(e)
        finally:
            mh_eyes.apply_iris = real_apply
        X = dict(dflt, pattern='Iris004', melanin=1.2)
        L.materialize('r00', X, occ0)
        x_rec = L.record()['eye_mat']
        real = mh_eyes.analyse_map

        def failing(px):
            raise RuntimeError('p5 quick: injected failure')
        mh_eyes.analyse_map = failing
        try:
            L.materialize('r00', dict(X, pattern='Iris006'), occ0)
        except Exception:                                   # noqa: BLE001 - the injected failure
            pass
        finally:
            mh_eyes.analyse_map = real
        L.materialize('r00', X, occ0)
        ck['B15_equal'] = L.record()['eye_mat'] == x_rec
        return res

    def main_inside():
        argv = sys.argv[sys.argv.index('--') + 1:]
        with open(argv[0]) as f:
            job = json.load(f)
        WK.module_paths()
        t = time.time()
        fn = {'live': run_live, 'fresh': run_fresh, 'quick': run_quick}[job['mode']]
        res = {}
        try:
            fn(job, res)
        except BaseException:
            import traceback
            res['error'] = traceback.format_exc()[-4000:]
        res['seconds'] = round(time.time() - t, 1)
        with open(job['out'], 'w') as f:
            json.dump(res, f)
        print('@@P5_EYES@@', job['mode'], res['seconds'], 'error' if 'error' in res else 'ok', flush=True)
        if 'error' in res:
            raise SystemExit(1)

    main_inside()


# ===================================================================================================== plain Python
else:
    import random
    import shutil
    import subprocess
    import tempfile
    import unittest

    sys.path.insert(0, TESTS)
    from m0_common import B, BLENDER_OK, Driver, data_ok, face_authority, new_server  # noqa: E402
    from m0_worker_test import mem_available_gb, slot_free  # noqa: E402
    import numpy as np  # noqa: E402
    sys.path.insert(0, os.path.join(ROOT, 'mh_look'))
    import mh_eyes as ME  # noqa: E402
    from prim import eyes as E  # noqa: E402

    def test_dir():
        base = os.path.realpath(os.environ.get('CHARGEN_TEST_TMP') or TEST_TMP_DEFAULT)
        if not base.startswith('/data/'):
            if data_ok():                    # review NIT 6, Q11's rule: with the library, fail
                raise AssertionError(f'the test folder must be on D: (CHARGEN_TEST_TMP), not {base}: the rests '
                                     'are MetaHuman-derived')
            raise unittest.SkipTest(f'needs a test folder under /data/ for the MetaHuman-derived rests: '
                                    f'$CHARGEN_TEST_TMP (default {TEST_TMP_DEFAULT}) is {base}')
        os.makedirs(base, exist_ok=True)
        return tempfile.mkdtemp(prefix='p5b-', dir=base)

    def iris_of(p):
        """The 13 server values of a sample_iris parameter dict (coverage_check's mapping)."""
        return {k: (p['pattern_map'] or E.OWN) if k == 'pattern' else float(p[k]) for k in E.KEYS}

    def shell_movers(fa, sh):
        """RI-E3's fault check: the single calls of random_cells' vocabulary (every face.adjust_* control at +3 mm,
        face.mix_region on every region at share 0.5 with preset 3) that move the eyeshell rows of the start face."""
        import m0_face_test as MF
        feats = [n for n in MF.SD.FACE_ADJUST if n[len('face.adjust_'):] in fa.controls()]

        def shell(calls):
            s, b = new_server()
            d = Driver(s)
            d.cell([('face.start_from', {})])
            if calls:
                d.cell(calls)
            b.update_face()
            return None if b.live is None else np.asarray(b.live.rest, np.float32)[sh].tobytes()
        base = shell([])
        mv = {f for f in feats if shell([(f, {'delta_mm': 3.0})]) not in (base, None)}
        pr = fa.presets()[3]
        mv |= {'face.mix_region:' + r for r in MF.SD.FACE_REGIONS
               if shell([('face.mix_region', {'region': r, 'preset': pr, 'share': 0.5})]) not in (base, None)}
        return mv

    def make_rests(path, n=12):
        """RI-E3 (draft 2, sec. 7.3; the 08:3x ruling): random_cells(rng, fa, n_cells=3) sequences from
        random.Random(20261501), kept only when the face evaluates and the eyeshell rows differ from the template's and
        from every kept rest. Returns (ids, stats): draws, kept, rejects by reason, and fault candidates: a committed
        cell holding a shell-moving call (shell_movers), with no doc.undo or reset_region in it, that leaves the
        eyeshell rows unchanged."""
        fa = face_authority()
        lf = fa.load('identity_v1', 'L2_1048')
        tpl = fa.evaluate({'load': dict(lf.ref), 'start': None, 'fit': None, 'mix': {}, 'sum': {}}).rest
        from m0_face_test import random_cells
        import worker as WK
        i = WK.MESH_NAMES.index('eyeshell_lod0_mesh')
        sh = slice(WK.OFFS[i], WK.OFFS[i + 1])     # the eyeshell's rows of a rest (write_rest's order)
        movers = shell_movers(fa, sh)

        def key(name, kw):
            return f'{name}:{kw.get("region")}' if name == 'face.mix_region' else name
        rng = random.Random(20261501)
        out = {'tpl': np.asarray(tpl, np.float32)}
        tpl_shell = out['tpl'][sh].tobytes()
        seen = {tpl_shell}                        # every kept rest moves the eyeshell: distinct shell rows (B-3, P-4)
        st = {'draws': 0, 'kept': 0, 'rejected_not_evaluated': 0, 'rejected_shell_of_template': 0,
              'rejected_shell_of_a_kept_rest': 0, 'movers': sorted(movers), 'fault_candidates': [],
              'kept_draws': []}
        while st['kept'] < n:
            st['draws'] += 1
            if st['draws'] > 40 * n:
                raise RuntimeError(f'RI-E3: {st["kept"]} of {n} rests move the eyeshell after {st["draws"] - 1} draws')
            s, b = new_server()
            d = Driver(s)
            prev = None
            for j, c in enumerate(random_cells(rng, fa, n_cells=3)):
                res, end = d.cell(c)
                b.update_face()
                cur = None if b.live is None else np.asarray(b.live.rest, np.float32)[sh].tobytes()
                if j and prev is not None and cur is not None and not end.get('refused'):
                    ok = [(nm, kw) for (nm, kw), o in zip(c, res) if not (isinstance(o, dict) and o.get('error'))]
                    mv = [key(nm, kw) for nm, kw in ok if key(nm, kw) in movers and kw.get('delta_mm', 1) != 0]
                    if mv and not any(nm in ('doc.undo', 'face.reset_region') for nm, _ in c) and cur == prev:
                        st['fault_candidates'].append({'draw': st['draws'], 'cell': j, 'calls': mv})
                prev = cur
            if b.live is None:
                st['rejected_not_evaluated'] += 1
                continue
            r = np.asarray(b.live.rest, np.float32)
            if r[sh].tobytes() in seen:
                st['rejected_shell_of_template' if r[sh].tobytes() == tpl_shell else 'rejected_shell_of_a_kept_rest'] += 1
                continue
            seen.add(r[sh].tobytes())
            out[f'r{st["kept"]:02d}'] = r
            st['kept_draws'].append(st['draws'])
            st['kept'] += 1
        np.savez(path, **out)
        print('RI-E3 rests:', json.dumps(st, sort_keys=True), flush=True)
        return sorted(out), st

    def cases():
        dflt = E.resolve({})
        occ0 = dict(E.OCC_DEFAULT)
        p1 = [{'id': 'P1_defaults_again', 'iris': dict(dflt), 'occ': occ0}]
        for k in E.KEYS:
            if k == 'pattern':
                for p in E.PATTERNS:
                    p1.append({'id': f'P1_pattern_{p}', 'iris': dict(dflt, pattern=p), 'occ': occ0, 'single': True})
                continue
            lo, hi = E.RANGES[k]
            for tag, v in (('lo', lo), ('hi', hi)):
                if v != dflt[k]:
                    p1.append({'id': f'P1_{k}_{tag}', 'iris': dict(dflt, **{k: float(v)}), 'occ': occ0,
                               'single': True})
        p1.append({'id': 'P1_own_rot120', 'iris': dict(dflt, pattern_rotation_deg=120.0), 'occ': occ0})
        p1.append({'id': 'P1_Iris005_rot120', 'iris': dict(dflt, pattern='Iris005', pattern_rotation_deg=120.0),
                   'occ': occ0})
        p2 = []
        draws = []
        for k in range(40):
            cat, p = ME.sample_iris(f'p5_ri_e2_{k:02d}', E.IRIS_TONES[k % 4], patterns=list(E.PATTERNS))
            draws.append((cat, p))
            p2.append({'id': f'P2_{k:02d}', 'iris': iris_of(p), 'occ': dict(OCC_SETTINGS[k % 4]), 'gen_params': p,
                       'category': cat})
        p4 = [{'id': f'P4_r{k:02d}', 'rest': f'r{k:02d}', 'iris': iris_of(draws[0][1]), 'occ': occ0,
               'gen_params': draws[0][1], 'category': draws[0][0]} for k in range(12)]
        base = dict(ME.IRIS_PRESETS['brown'])
        p3 = [{'id': f'P3_{c}', 'rest': 'tpl', 'category': c, 'occ': occ0,
               'gen_params': dict(ME.IRIS_DEFAULTS, **base, category=c)} for c in ME.CATEGORIES]
        rng = random.Random(20261503)
        b4 = []
        for _ in range(30):
            u = rng.random()
            if u < 0.35:
                b4.append({'kind': 'face', 'rest': rng.choice(['tpl'] + [f'r{k:02d}' for k in range(12)])})
            elif u < 0.85:
                key = rng.choice(E.KEYS)
                if key == 'pattern':
                    v = rng.choice((E.OWN,) + E.PATTERNS)
                else:
                    lo, hi = E.RANGES[key]
                    v = round(rng.uniform(lo, hi), 4)
                b4.append({'kind': 'iris', 'key': key, 'value': v})
            else:
                b4.append({'kind': 'occ', 'occ': {'top_strength': round(rng.uniform(0, 1), 3),
                                                  'bottom_strength': round(rng.uniform(0, 1), 3)}})
        rng = random.Random(20261504)
        b11 = [rng.choice([f'r{k:02d}' for k in range(12)]) for _ in range(20)]
        for i in range(1, len(b11)):                         # every step is a face edit
            if b11[i] == b11[i - 1]:
                b11[i] = f'r{(int(b11[i][1:]) + 1) % 12:02d}'
        return {'p1': p1, 'p2': p2, 'p3': p3, 'p4': p4, 'b4': b4, 'b11': b11}

    def run_blender(job, timeout=1500):
        if os.environ.get('P5_UNDER_LOCK') == '1':      # inside a heavy-lock hold: the lock is the arbiter; memory
            if mem_available_gb() < 6.0:                # is still checked (our Blenders run one at a time)
                raise unittest.SkipTest(f'MemAvailable {mem_available_gb():.1f} GB < 6 GB')
        else:
            ok, why = slot_free()
            if not ok:
                raise unittest.SkipTest(f'laptop Blender slot busy ({why})')
        jp = os.path.join(job['work'], f'job_{job["mode"]}_{job.get("tag", "")}.json')
        with open(jp, 'w') as f:
            json.dump(job, f)
        cmd = ['nice', '-n', '19', B.BLENDER, '-b', '--factory-startup', '--offline-mode', '-t', '2',
               '--python-exit-code', '1', '-P', os.path.abspath(__file__), '--', jp]
        t = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           env=B.worker_environment(os.environ))
        out = r.stdout + r.stderr
        with open(os.path.join(job['work'], f'log_{job["mode"]}_{job.get("tag", "")}.txt'), 'w') as f:
            f.write(out)
        res = {}
        if os.path.isfile(job['out']):
            with open(job['out']) as f:
                res = json.load(f)
        if r.returncode != 0 or '@@P5_EYES@@' not in out or 'error' in res:
            raise AssertionError(f'{job["mode"]} Blender failed (rc {r.returncode}): {res.get("error", "")}\n' +
                                 '\n'.join(ln for ln in out.splitlines()[-30:]))
        print(f'  {job["mode"]}{job.get("tag", "")}: {time.time() - t:.0f} s wall', flush=True)
        return res

    @unittest.skipUnless(BLENDER_OK, 'needs Blender 5.2.3: set M0_BLENDER=1 and $CHARGEN_BLENDER (one Blender at a '
                                     'time, -t 2, nice 19)')
    @unittest.skipUnless(data_ok() and os.path.isfile(EYE_MAP) and os.path.isfile(EYE_NORMAL),
                         f'needs the MetaHuman library, its eye textures and the face-control data: {EYE_MAP}, '
                         f'{EYE_NORMAL}, {B.MH_LIB}/face_model_presets.npz or {B.E2_OUT}/controls_anchored.npz is '
                         'missing (set $CHARGEN_MH_LIB and $CHARGEN_E2_OUT to the folders)')
    class EyesInBlender(unittest.TestCase):
        @classmethod
        def setUpClass(cls):
            cls.work = test_dir()
            rests = os.path.join(cls.work, 'rests.npz')
            cls.rest_ids, cls.rest_stats = make_rests(rests)
            cls.cases = cases()
            base = {'rests': rests, 'work': cls.work}
            cls.errors = {}

            def run(name, job):
                try:
                    return run_blender(job)
                except unittest.SkipTest:
                    raise
                except Exception as e:                    # noqa: BLE001 - kept, so the other runs still happen
                    cls.errors[name] = str(e)[-3000:]
                    print(f'  {name} FAILED: {str(e)[-1500:]}', flush=True)
                    return None
            cls.live = run('live', dict(base, mode='live', out=os.path.join(cls.work, 'live.json'), **cls.cases))
            cls.fresh1 = None
            if cls.live is not None:
                cls.fresh1 = run('fresh1', dict(base, mode='fresh', tag='1', out=os.path.join(cls.work, 'fresh1.json'),
                                                state=cls.live['b4_final']))
            cls.fresh2 = run('fresh2', dict(base, mode='fresh', tag='2', out=os.path.join(cls.work, 'fresh2.json'),
                                            state={'rest': 'r00', 'iris': E.resolve({}), 'occ': dict(E.OCC_DEFAULT)},
                                            defaults_call_again=True))
            if os.environ.get('P5_KEEP_TEST_TMP') != '1':
                os.unlink(rests)                         # the MetaHuman-derived rests do not outlive the run

        def setUp(self):
            for name, have in (('live', self.live), ('fresh1', self.fresh1), ('fresh2', self.fresh2)):
                if have is None and name in self.needs():
                    self.fail(f'the {name} Blender run failed: {self.errors.get(name, "not run")[-800:]}')

        def needs(self):
            doc = getattr(self, self._testMethodName).__name__
            if doc in ('test_b03_idempotent_and_fresh', 'test_b02_defaults_only_builds_nothing'):
                return ('live', 'fresh2')
            if doc == 'test_b04_live_equals_fresh':
                return ('live', 'fresh1')
            return ('live',)

        def check(self, name):
            v = self.live['checks'][name]
            self.assertIs(v, True, f'{name}: {v}')

        def test_b14_topo_has_no_fixture(self):
            """B-14 (Q3 must): a topo head has no UV map on the eye meshes, the clay material, and no maps."""
            for n in ('B14_topo_no_uv', 'B14_topo_grey', 'B14_topo_no_mfst'):
                self.check(n)

        def test_b12_topo_refused(self):
            for n in ('B12_refused', 'B12_unknown', 'B12_memo_cleared'):
                self.check(n)

        def test_b01_rows(self):
            for n in ('B1_repeat_equal', 'B1_eye_changes', 'B1_shell_unchanged', 'B1_one_material_both_eyes'):
                self.check(n)

        def test_b02_defaults_only_builds_nothing(self):
            self.assertEqual(self.fresh2['rebuilt'], [])

        def test_b03_idempotent_and_fresh(self):
            """B-3: A, B, A equals A; the live A equals a fresh worker's A in every compared field (T1, T2)."""
            self.check('B3_A_B_A_equal')
            self.check('B3_B_differs')
            self.assertEqual(self.live['cases']['B3_A'], self.fresh2['record'])

        def test_b04_live_equals_fresh(self):
            """B-4: after 30 mixed steps the live worker equals a fresh one (digests, eyes_state, neutral_co)."""
            self.assertEqual(self.live['cases']['B4_final'], self.fresh1['record'])
            kinds = {s['kind'] for s in self.cases['b4']}
            self.assertEqual(kinds, {'face', 'iris', 'occ'})

        def test_b05_iris_skip(self):
            for n in ('B5_skip_on_face_edit', 'B5_iris_edit_builds', 'B5b_bytes_refused'):
                self.check(n)

        def test_b06_cornea(self):
            for n in ('B6_after_build', 'B6_positive_control', 'B6_build_refused'):
                self.check(n)
            self.assertGreaterEqual(len(self.live['checks']['B6_facts_off']), 3)

        def test_b07_disjoint(self):
            for n in ('B7_iris_leaves_meshes', 'B7_iris_leaves_other_materials', 'B7_face_leaves_eye_material'):
                self.check(n)

        def test_b08_occlusion_inputs(self):
            for n in ('B8_shell_state', 'B8_eye_centres', 'B8_attrs_finite'):
                self.check(n)

        def test_b09_occlusion_values(self):
            self.check('B9_occ_distinct')

        def test_b10_no_orphans(self):
            self.check('B10_no_orphans')

        def test_b13_state_digest(self):
            self.check('B13_state_sees_fields')

        def test_b15_failed_iris_never_skipped(self):
            for n in ('B15_failed', 'B15_memo_cleared', 'B15_rebuilt_equal'):
                self.check(n)

        def test_p4_face_rests_move_the_shell(self):
            """P-4's server side: the 12 face rests at draw 0 give 12 different evaluated shells."""
            self.assertEqual(len({self.live['cases'][c['id']]['shell_eval'] for c in self.cases['p4']}), 12)

        def test_report(self):
            """Report only: B-8's distance medians and B-11's timings (no pass rule)."""
            print('\n  B-11 eyes build after a face edit:', json.dumps(self.live['timing']['B11_eyes_after_face_edit_s']),
                  '| iris-edit materialize (s):', [round(x, 3) for x in self.live['timing']['B11_iris_edit_materialize_s']],
                  '| live builds', self.live['n_materialize'], '| RI-E3:', json.dumps(self.rest_stats, sort_keys=True), flush=True)

    def quick_main(out_path):
        """m1_eyes_mutants.py's Blender job (run from a mutant copy of the tree): the rests r00 and r01, the quick
        live job, a fresh worker's A when the live job got that far; one JSON summary (digest names, no values)."""
        work = test_dir()
        rests = os.path.join(work, 'rests.npz')
        make_rests(rests, n=2)
        base = {'rests': rests, 'work': work}
        summary = {'work': work}
        try:
            q = run_blender(dict(base, mode='quick', out=os.path.join(work, 'quick.json')))
            summary.update(first_error=q.get('first_error'), checks=q.get('checks'))
            if 'record_A' in q:
                f = run_blender(dict(base, mode='fresh', tag='q', out=os.path.join(work, 'fresh_q.json'),
                                     state={'rest': 'r00', 'iris': E.resolve({}), 'occ': dict(E.OCC_DEFAULT)}))
                summary['diff_fields'] = sorted(k for k in q['record_A'] if q['record_A'][k] != f['record'].get(k))
        except unittest.SkipTest as e:
            summary['skipped'] = str(e)
        except AssertionError as e:
            summary['blender_failed'] = str(e)[-1500:]
        finally:
            if os.path.exists(rests) and os.environ.get('P5_KEEP_TEST_TMP') != '1':
                os.unlink(rests)
        with open(out_path, 'w') as fh:
            json.dump(summary, fh, indent=1)
        print('@@P5_QUICK@@', json.dumps({k: summary.get(k) for k in ('first_error', 'checks', 'diff_fields',
                                                                      'skipped')}), flush=True)
        return 0

    if __name__ == '__main__':
        if len(sys.argv) == 3 and sys.argv[1] == '--quick':
            sys.exit(quick_main(sys.argv[2]))
        unittest.main()
