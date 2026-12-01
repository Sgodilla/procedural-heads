"""R1-LF: the placed-edit guard reads no preset labels (rule R-1: the R3a run uses no preset labels).
Plain Python on the laptop with the real libraries (D:).

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_label_free_guard_test.py

  Audit     a fresh process with an audit hook on open, os.listdir, os.scandir and glob.glob: a server self-test, the
            guard's check_pins, then one face.adjust (through the server) on a placed identity_v21 face whose state has
            no 'age' key, as R3a's faces. No path naming presets_meta, identities/PR or u9_labels is
            opened or listed. The start table's pin check (start_table_v21.json and its code sidecar) is reported as a
            count only: the coordinator's ruling of 16 Nov (nothing in R3a reads its pools; start_from is refused).
  Golden    labelled faces' guard records (the state's edit_guard: rule, base, numbers, unplaced; or the refusal's
            type and text) equal the old guard's (main 9dfcdaf: Sampler2 with presets_meta, MeshGuard from the PR
            states) byte for byte. GOLDEN on D: (MetaHuman-derived numbers stay off git), its sha256 pinned here; it was
            written by this file's --write-golden on the unchanged main tree.
  Units     the v1 check on the presets themselves (near_preset), a broken layout and a NaN; Sampler2's two table
            checks; a caller's presets other than the pinned file are refused; a changed preset-geometry pin refuses
            the open; the self test names a changed preset_coeffs.json pin.
Equivalence on 80 faces against the old guard in-process: scene_server/tests/r1lf_equivalence.py (its log on D:).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from m0_common import B, Driver, data_ok  # noqa: E402  (BLAS env first)
import collections  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import unittest  # noqa: E402
from unittest import mock  # noqa: E402

import numpy as np  # noqa: E402

import server as S  # noqa: E402

FL = B.FL
GOLDEN_DEFAULT = '/data/chargen_data/agent_tmp/r1lf/golden/r1lf_golden_9dfcdaf.json'
GOLDEN_SHA256 = '829d0056a617733682046c118fa6d81dc300e2f50fd7ea2cfaa7cd017814f0bd'   # written on main 9dfcdaf
GOLDEN_FACES = ('L0_0001', 'L1_0016', 'L2_0078', 'L2_0475', 'L3_0128')
GOLDEN_SUMS = ({'face.adjust_eye_height': 1.0},
               {'face.adjust_nose_width': -5.0, 'face.adjust_jaw_width': 5.0},
               {'face.adjust_eye_spacing': -15.0, 'face.adjust_eye_width': 15.0})
# the label files: presets_meta.json, the v1 library's PR preset folder and states (absolute or relative), u9_labels
FORBIDDEN = (('presets_meta', re.compile(r'presets_meta')),
             ('identities/PR', re.compile(r'(^|[\\/])identities[\\/]PR([\\/]|$)')),
             ('u9_labels', re.compile(r'u9_labels')))
REPORTED = ('start_table_v21',)
AUDIT_EVENTS = ('open', 'os.listdir', 'os.scandir', 'glob.glob', 'glob.glob/2', 'subprocess.Popen', 'os.system',
                'os.posix_spawn', 'os.exec', 'os.spawn', 'os.chdir')
MARK = '@@R1LF_AUDIT '
LABEL_FREE = ('identity_v21', 'L2_0078')


PRESET_GEOMETRY_SHA256 = '019fa4dbdaac39b167d376ad73e4968aef09c0782b96b87dea0d5722ff12b996'   # the verified build


GEOMETRY_ARRAYS = ('T', 'E', 'eye_e', 'Lmin', 'Lmax', 'Amin', 'Nm', 'Eb')


def geometry_sha256(G):
    """sha256 of every array of a MeshGuard that its numbers read (T, E, eye_e, the preset geometry Lmin, Lmax, Amin,
    Nm, the eval rigs' Eb and the 10 dE), each with its dtype and shape."""
    h = hashlib.sha256()
    for k, a in [(k, getattr(G, k)) for k in GEOMETRY_ARRAYS] + [(f'dE{i}', d) for i, d in enumerate(G.dE)]:
        a = np.ascontiguousarray(a)
        h.update(f'{k} {a.dtype.str} {a.shape}\n'.encode())
        h.update(a.tobytes())
    return h.hexdigest()


def golden_path():
    return os.environ.get('CHARGEN_R1LF_GOLDEN') or GOLDEN_DEFAULT


def server(fa, mode='agent'):
    b = B.BlenderBackend(worker=None, face=fa, mode=mode, template={'kind': 'topo', 'face': 'L2_1048',
                                                                      'id': 'topo:L2_1048'})
    s = S.Server(b, budget=24)
    b.bind(s)
    return s, b


def golden_cases(fa, fa_mix):
    """(authority, name, canonical face state) of the golden set: five labelled identity_v21 loads, each with three
    summed deltas (small, middle, large); one v2.1 start with a delta (its base counts are absolute); and the R1-5
    mixes of m1_placed_mix_test (preset 11 at share 1 on 13 regions: served, its unplaced numbers recorded; on 14:
    refused by v1's near_preset on the unplaced state), which exercise unplaced_guard's _S2 and nearest_preset."""
    out = []
    for fid in GOLDEN_FACES:
        ref = fa.load('identity_v21', fid).ref
        for i, sums in enumerate(GOLDEN_SUMS):
            out.append((fa, f'{fid}/sum{i}', {'load': dict(ref), 'start': None, 'fit': None, 'mix': {},
                                              'sum': dict(sums)}))
    st = dict({}, **fa.start_ref())
    out.append((fa, 'start_F_old/sum0', {'load': None, 'start': st, 'fit': None, 'mix': {},
                                         'sum': dict(GOLDEN_SUMS[0])}))
    P = fa_mix.presets()[11]
    regions = [rg for rg in B.REGION_PATCHES if rg != 'neck']
    stm = dict({}, **fa_mix.start_ref())
    for name, rgs in (('mix13', regions[:-1]), ('mix14', regions)):
        out.append((fa_mix, name, {'load': None, 'start': dict(stm), 'fit': None,
                                   'mix': {rg: {'preset': P, 'share': 1.0} for rg in rgs}, 'sum': {}}))
    return out


def golden_records(fa=None, fa_mix=None):
    """Each case's guard record: {'case', 'served': True, 'edit_guard'} or {'case', 'served': False, 'error': [type,
    text]}. Numbers only: the labels of the labelled faces are never in a record."""
    fa = fa or B.FaceAuthority()
    fa_mix = fa_mix or B.FaceAuthority(placed_mix=True)
    recs = []
    for a, name, fs in golden_cases(fa, fa_mix):
        try:
            ev = a.evaluate(fs)
            recs.append({'case': name, 'served': True, 'edit_guard': ev.state.get('edit_guard')})
        except (FL.FaceLibraryError, B.PlacedFaceRefusal, B.FaceGeometryError) as e:
            recs.append({'case': name, 'served': False, 'error': [type(e).__name__, str(e)]})
    return recs


def canonical(recs):
    return (json.dumps(recs, sort_keys=True, indent=1) + '\n').encode()


def tallies(recs):
    t = collections.Counter()
    for r in recs:
        if r['served']:
            t['served'] += 1
        else:
            why = r['error'][1]
            t['refused: ' + ('v1 guard' if 'v1 guard' in why else 'G1' if 'G1 ' in why else 'G2' if 'G2 ' in why
                             else 'G3' if 'G3 ' in why else 'other')] += 1
    return dict(sorted(t.items()))


# ------------------------------------------------------------------------------------------------- the audit run
def _audit_main():
    """Runs in its own process (an audit hook cannot be removed): prints one MARK line of JSON."""
    phase = ['import']
    hits, seen = [], collections.Counter()

    def strings(args):
        """Every path or argv string in an audit event's arguments (str, bytes, PathLike; lists and tuples of them)."""
        for a in args:
            for x in (a if isinstance(a, (list, tuple)) else (a,)):
                if isinstance(x, os.PathLike):
                    x = os.fspath(x)
                if isinstance(x, bytes):
                    x = x.decode(errors='replace')
                if isinstance(x, str):
                    yield x

    def hook(ev, args):
        if ev not in AUDIT_EVENTS:
            return
        for p in strings(args):
            for name, rx in FORBIDDEN:
                if rx.search(p):
                    hits.append([phase[0], name, ev])
            for pat in REPORTED:
                if pat in p:
                    seen[f'{phase[0]} {pat} {ev}'] += 1

    sys.addaudithook(hook)
    import placed_guard as PG
    rep = {}
    phase[0] = 'self_test'
    fa = B.FaceAuthority()
    s, b = server(fa)
    rep['self_test'] = [p[:120] for p in b.self_test()]
    phase[0] = 'check_pins'
    PG.check_pins(fa.libs.root('identity_v1'))
    phase[0] = 'adjust_label_free'
    lf = fa.load(*LABEL_FREE)
    lf.state = {k: v for k, v in lf.state.items() if k != 'age'}     # as R3a's faces: no label keys
    s2, b2 = server(fa, mode='generator')
    b2.load_face(LABEL_FREE[1], LABEL_FREE[0])
    out, _ = Driver(s2).cell([('face.adjust_eye_height', {'delta_mm': 1.0})])
    rep['adjust_error'] = str(out[0].get('error', ''))[:200] if isinstance(out[0], dict) else None
    fs = {'load': dict(lf.ref), 'start': None, 'fit': None, 'mix': {}, 'sum': {'face.adjust_eye_height': 1.0}}
    ev = fa.evaluate(fs)
    rep['served'] = 'edit_guard' in ev.state
    rep['state_has_no_label_key'] = 'age' not in ev.state                     # a boolean only: no label value printed
    phase[0] = 'done'
    rep['forbidden'] = hits
    rep['reported'] = dict(sorted(seen.items()))
    print(MARK + json.dumps(rep, default=str), flush=True)


# what data_ok() checks (m0_common): the MetaHuman library and the face-control data
DATA_WHY = (f'needs the MetaHuman library and the face-control data: {B.MH_LIB}/face_model_presets.npz or '
            f'{B.E2_OUT}/controls_anchored.npz is missing (set $CHARGEN_MH_LIB and $CHARGEN_E2_OUT to the folders)')


@unittest.skipUnless(data_ok(), DATA_WHY)
class Audit(unittest.TestCase):
    def test_no_label_file_is_opened(self):
        p = subprocess.run([sys.executable, '-I', '-B', os.path.abspath(__file__), '--audit'], capture_output=True,
                           text=True, timeout=900, stdin=subprocess.DEVNULL)
        lines = [x for x in p.stdout.splitlines() if x.startswith(MARK)]
        self.assertEqual(len(lines), 1, f'the audit run printed no report (rc {p.returncode}): {p.stderr[-1500:]}')
        rep = json.loads(lines[0][len(MARK):])
        self.assertEqual(rep['forbidden'], [], 'label files touched: ' + json.dumps(sorted(set(map(tuple,
                                                                                               rep['forbidden'])))))
        self.assertEqual(rep['self_test'], [], 'self-test problems')
        self.assertEqual(rep['adjust_error'], '', 'the face.adjust call was refused')
        self.assertTrue(rep['served'], 'the evaluated face has no edit_guard: the guard did not run')
        self.assertTrue(rep['state_has_no_label_key'], 'the evaluated state carries a label key (R-1: absent)')
        print('\nR1-LF audit: start-table opens (reported, allowed):', rep['reported'])


@unittest.skipUnless(data_ok(), DATA_WHY)
class Golden(unittest.TestCase):
    def test_labelled_faces_records_are_the_old_guards(self):
        self.assertTrue(os.path.isfile(golden_path()), f'GOLDEN is missing: {golden_path()}')
        with open(golden_path(), 'rb') as f:
            raw = f.read()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), GOLDEN_SHA256, 'GOLDEN is not the pinned file')
        want = json.loads(raw)
        got = golden_records()
        diff = [w['case'] for w, g in zip(want, got) if canonical([w]) != canonical([g])]
        self.assertEqual(diff, [], 'cases whose record differs from the old guard\'s')
        self.assertEqual(canonical(got), raw, 'the records differ from the old guard\'s')


def _units_guard():
    fa = B.FaceAuthority()
    presets, table, _ = fa.libs.library('identity_v21').verifier()
    return fa, presets, table


@unittest.skipUnless(data_ok(), DATA_WHY)
class Units(unittest.TestCase):
    def test_the_v1_check_on_presets_layouts_and_nans(self):
        import placed_guard as PG
        fa, presets, table = _units_guard()
        g = PG.label_free_guard(fa.libs.root('identity_v1'), presets, table)
        g._open()
        with g._V2.v1_arithmetic():
            got = {g._S2.check([float(x) for x in presets[k]]) for k in sorted(presets)}
            v = [float(x) for x in presets[sorted(presets)[0]]]
            nan = list(v)
            nan[5] = float('nan')
            self.assertEqual(got, {'near_preset'}, 'the v1 check on the presets themselves')
            self.assertEqual(g._S2.check(v[:-1]), 'layout')
            self.assertEqual(g._S2.check(nan), 'not_finite')
        self.assertGreater(g._S2.scale, 0.0)

    def test_sampler2s_table_checks(self):
        import placed_guard as PG
        fa, presets, table = _units_guard()
        g = PG.label_free_guard(fa.libs.root('identity_v1'), presets, table)
        g._open()
        bad = dict(table, n_patches=int(table['n_patches']) + 1)
        with self.assertRaises(RuntimeError, msg='the patch-count check') as cm:
            PG.V1Check(presets, bad, g._IS, g._V2)
        self.assertIn('placement table has', str(cm.exception))
        z = dict(table['z'])
        z.pop(sorted(z)[0])
        with self.assertRaises(RuntimeError, msg='the missing-preset check') as cm:
            PG.V1Check(presets, dict(table, z=z), g._IS, g._V2)
        self.assertIn('presets missing from the placement table', str(cm.exception))

    def test_other_presets_are_refused(self):
        import placed_guard as PG
        fa, presets, table = _units_guard()
        other = {k: list(v) for k, v in presets.items()}
        k0 = sorted(other)[0]
        other[k0][3] = float(other[k0][3]) + 1e-3
        with mock.patch.dict(PG._OPENED, clear=True):
            g = PG.label_free_guard(fa.libs.root('identity_v1'), other, table)
            for _ in range(2):                                 # refused before anything is built or cached
                with self.assertRaises(FL.FaceLibraryError, msg='other presets were accepted') as cm:
                    g._open()
                self.assertIn('not the pinned preset_coeffs.json', str(cm.exception))
            self.assertEqual((PG._OPENED, g._G, g._S2), ({}, None, None))

    def test_unplaced_is_the_servers_unplaced_guard(self):
        """label_free_guard().unplaced (for P26a) equals backend.unplaced_guard: on loads' stored coefficients, on a
        preset itself (near_preset) and on the R1-5 mix's unplaced state (near_preset, under 0.25)."""
        import placed_guard as PG
        fa, presets, table = _units_guard()
        g = PG.label_free_guard(fa.libs.root('identity_v1'), presets, table)
        cs = [fa.load('identity_v21', fid).state['coeffs'] for fid in GOLDEN_FACES]
        cs.append(presets[sorted(presets)[0]])
        fm = B.FaceAuthority(placed_mix=True)
        regions = [rg for rg in B.REGION_PATCHES if rg != 'neck']
        fs = {'load': None, 'start': dict({}, **fm.start_ref()), 'fit': None, 'sum': {},
              'mix': {rg: {'preset': fm.presets()[11], 'share': 1.0} for rg in regions}}
        with mock.patch.object(B.FaceAuthority, 'unplaced_guard',
                               lambda self_, c: {'v1_guards': 'pass', 'near_preset_distance': 1.0}):
            ev = fm.evaluate(fs)
        fm._cache.clear()
        st, _ = fm.model.face_dict(ev.W, 'x', extra={})
        cs.append(st['coeffs'])
        got = [g.unplaced(c) for c in cs]
        self.assertEqual(got, [fa.unplaced_guard(c) for c in cs], 'unplaced() is not the server\'s unplaced_guard')
        self.assertEqual([r['v1_guards'] for r in got[-2:]], ['near_preset', 'near_preset'])

    def test_the_presets_pin_is_facelibs(self):
        import placed_guard as PG
        self.assertEqual(PG.PRESETS, FL._PRESETS_V1[1:])
        self.assertEqual(FL._PRESETS_V1[0], 'identity_v1')

    def test_pinned_presets_checks_the_bytes_it_parses(self):
        """pinned_presets hashes the bytes it parses and refuses them unless they are the pinned file (here: the pin
        changed), independently of check_pins (which _open runs first)."""
        import placed_guard as PG
        fa, presets, table = _units_guard()
        v1root = fa.libs.root('identity_v1')
        self.assertEqual(PG.pinned_presets(v1root), presets)
        with mock.patch.object(PG, 'PRESETS', (PG.PRESETS[0], '0' * 64)):
            with self.assertRaises(FL.FaceLibraryError, msg='pinned_presets parsed unchecked bytes') as cm:
                PG.pinned_presets(v1root)
        self.assertIn('preset_coeffs.json is not the pinned', str(cm.exception))

    def test_the_geometry_needs_all_29_presets(self):
        import placed_guard as PG
        fa, presets, table = _units_guard()
        g = PG.label_free_guard(fa.libs.root('identity_v1'), presets, table)
        g._open()
        import mesh_guard_v21 as MG
        less = {k: presets[k] for k in sorted(presets)[1:]}
        with self.assertRaises(RuntimeError, msg='28 presets accepted') as cm:
            PG.preset_mesh_guard(MG, fa.libs.root('identity_v1'), PG.check_pins(fa.libs.root('identity_v1')), less)
        self.assertIn('28 presets, not 29', str(cm.exception))

    def test_the_geometry_is_the_verified_one_from_preset_coeffs(self):
        """The guard's MeshGuard arrays (geometry_sha256: T, E, eye_e, Lmin, Lmax, Amin, Nm, Eb, dE) hash as the
        build that r1lf_equivalence.py found equal, array for array, to the old guard's MeshGuard from the PR states
        (its log on D:). A test pin, not a runtime one: derived floats can differ in the last bit on another CPU's
        kernels."""
        import placed_guard as PG
        fa, presets, table = _units_guard()
        G = PG.label_free_guard(fa.libs.root('identity_v1'), presets, table)._open()
        self.assertEqual(geometry_sha256(G), PRESET_GEOMETRY_SHA256, 'the guard geometry is not the verified build')
        self.assertEqual((G.preset_keys, tuple(G.pr_files)), (sorted(presets), ()))
        self.assertTrue(np.all(G.Lmin <= G.Lmax))

    def test_the_self_test_names_a_changed_preset_coeffs_pin(self):
        import placed_guard as PG
        with mock.patch.object(PG, 'PRESETS', (PG.PRESETS[0], '0' * 64)):
            s, b = server(B.FaceAuthority())
            self.assertTrue([p for p in b.self_test() if 'preset_coeffs.json is not the pinned' in p],
                            'the self test did not name the preset_coeffs.json pin')
            fa, presets, table = _units_guard()
            with mock.patch.dict(PG._OPENED, clear=True):
                with self.assertRaises(FL.FaceLibraryError) as cm:
                    PG.label_free_guard(fa.libs.root('identity_v1'), presets, table)._open()
            self.assertIn('preset_coeffs.json is not the pinned', str(cm.exception))


if __name__ == '__main__':
    if sys.argv[1:2] == ['--audit']:
        _audit_main()
    elif sys.argv[1:2] == ['--write-golden']:
        out = sys.argv[2]
        if os.path.exists(out):
            raise SystemExit(f'{out} exists: a golden file is never overwritten')
        recs = golden_records()
        raw = canonical(recs)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out + '.part', 'wb') as f:
            f.write(raw)
        os.replace(out + '.part', out)
        print(json.dumps({'golden': out, 'sha256': hashlib.sha256(raw).hexdigest(), 'cases': len(recs),
                          'tallies': tallies(recs)}, indent=1))
    else:
        unittest.main()
