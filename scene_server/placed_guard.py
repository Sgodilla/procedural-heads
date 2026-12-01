"""Call-time guards of an EDITED placed face (the placed-edits design). chargen
scene_server, WP1. numpy; WP4's mesh_guard_v21 (the reviewed file, its sha256 pinned) and identity_spec_v2's Sampler2
are used read-only.

Every edited face of a placed base (a v2 / v2.1 load, a v2.1 start; edits: fit, mixes, summed deltas) must pass:
  v1 guards   Sampler2.check on its coefficients under v1_arithmetic (layout, finite, nearest preset >= 0.25)
  G1          no head edge under 0.25 x the presets' minimum (absolute: 0)
  G2          predicted blink edge ratio (the 10 WP4 eval rigs' blink motions) <= 14.85
  G3          eye-region edges under 0.5 x AND flipped triangles each no more than the UNEDITED base's counts
              (a v2.1 start's base counts are 0: absolute). Never MeshGuard.verdict(num, num), which
              compares a face with itself. The base counts and the face's numbers go into the top-level
              state['edit_guard'] {rule, base, numbers}, so a reader sees why a face whose base has G3 > 0 was
              served. Not the placement block (ruling Q4's words, amended by WP1_RULINGS_2026-11-13_note2): an edited
              load has none, and one would look like a sampler-v2 block.
  T19         the anchor patch 19 never moves (ruling Q2: a neck mix keeps T).
A failure raises PlacedGuardRefusal, whose text names the guard and its numbers (computed from the face alone: safe
for the agent). Inputs, each pinned (a changed or missing one is a self-test problem): mesh_guard_v21.py, the 10 eval
rigs, the v1 library's preset_coeffs.json and topology_lod0.npz.

Label-free (rule R-1: the R3a run uses no preset labels). One implementation for every face, a library
face or R3a's: nothing here opens, parses or hashes presets_meta.json or the v1 library's PR preset states (which
carry the presets' labels). The v1 check is V1Check (Sampler2's check without its pool); MeshGuard's 29 preset
geometries come from preset_coeffs.json, each preset alone (preset_mesh_guard). The numbers, verdicts and records are
the old guard's (main 9dfcdaf: Sampler2 with presets_meta, MeshGuard from the PR states), byte for byte:
scene_server/tests/r1lf_equivalence.py (the old guard in-process) and m1_label_free_guard_test.py (golden, audit).
label_free_guard() is the guard for P26a's sampler.
"""
import hashlib
import json
import os
import sys

import numpy as np

import facelib as FL

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCALE = os.path.join(ROOT, 'mh_trial', 'scale')
MESH_GUARD_SHA256 = 'e31502e36235c70af529bd15888800b05c105f03b85e3e9ab33bfd489f9fa5e2'   # mesh_guard_v21.py, f61e145
# the v1 library's preset coefficients (facelib's _PRESETS_V1 file and pin): the v1 check's presets and the 29 preset
# geometries (each preset alone) of the G1-G3 baselines
PRESETS = (os.path.join('presets', 'preset_coeffs.json'),
           'c3abc3bf5509d929d742b32e7a27c73e47ee74325cbd699f32785ce7c80b6461')
EVAL_ENV = 'CHARGEN_WP4_EVAL'
EVAL_DIR = '/data/chargen_data/agent_tmp/wp4/box/fetched/eval'
EVAL_PINS = {
    'L1_0016.npz': 'e7b4f96d98f73d150810672f935f2f97399a1e67e5f2c36d1440efea876942e9',
    'L1_0064.npz': '011147e032f231c2078b801cfe7d6812811c37a2a4b45900f1beaf5b7eb6e30a',
    'L1_0198.npz': 'e11182286b983ba3772c635e4ac9b80e1d0d401a320959e185006af9c03c4ebc',
    'L2_0475.npz': '15d095bf67b9e34d5925f09c6e1a5012399a59636a668694e9378d8542e50f05',
    'L2_0542.npz': '540d24b73df61972713a0dd19038601b6232ea199fbeeb21e3adab27aded27c6',
    'L2_0752.npz': '87c5137a33904590d207f6a2a8267d3d0c7df585e102e8bad4c9d735ca637942',
    'L2_1018.npz': '6349adde28fc15f34387bde8f5f7c4f854f71385d8fc4c5c9903cbbf976c4a07',
    'L3_0128.npz': '9c20fea10cbd6b6997447f778f0eddd0bbc2f694029786fd4a7c32b42eeae262',
    'L3_0146.npz': '08ab628d5ed5b2229dfc9ea438a9336c3f8070a8aa9c36d585824cd03907ec92',
    'L3_0163.npz': 'e0a70dc1791625500fadba640663d05306c731d9033ac30742e65715c0d6a11f'}
TOPOLOGY = ('identities/topology_lod0.npz', 'cb73c21bc0973b1c7915fa6d9e02c22a3563e9f5ff25c7c9c4eaaa1536117a25')
NEAR_MIN = 0.25
G2_MAX = 14.85
RULE = 'placed_edit_guard_v1'
ANCHOR_PATCH = 19


class PlacedGuardRefusal(ValueError):
    """An edited placed face the guards refuse; the text names the guard and the face's numbers only."""


def failures(num, base):
    """The failing guards of an edited face's numbers against its unedited base's G3 counts ('' = passes)."""
    bad = []
    if num['v1_guards'] != 'pass':
        bad.append(f'v1 guard {num["v1_guards"]}')
    if num['G1_edges_under_0.25x'] != 0:
        bad.append(f'G1 {num["G1_edges_under_0.25x"]} edges under 0.25x the presets\' minimum')
    if not num['G2_blink_pred'] <= G2_MAX:
        bad.append(f'G2 predicted blink {num["G2_blink_pred"]:.4g} > {G2_MAX}')
    if num['G3_eye_edges_under_0.5x'] > base['G3_eye_edges_under_0.5x']:
        bad.append(f'G3 {num["G3_eye_edges_under_0.5x"]} eye-region edges under 0.5x (its base has '
                   f'{base["G3_eye_edges_under_0.5x"]})')
    if num['G3_tris_flipped'] > base['G3_tris_flipped']:
        bad.append(f'G3 {num["G3_tris_flipped"]} flipped triangles (its base has {base["G3_tris_flipped"]})')
    return '; '.join(bad)


_OPENED = {}       # (v1 root, eval dir) -> MeshGuard: built once per process, after its inputs' pins passed


def check_pins(v1root):
    """The guard's eval-rig folder, after every pinned input checked (FaceLibraryError naming the first changed or
    missing one): mesh_guard_v21.py, the 10 eval rigs, the v1 library's preset_coeffs.json and topology_lod0.npz.
    Needs no placed library (the self test calls it). Opens no label file."""
    mg = os.path.join(SCALE, 'mesh_guard_v21.py')
    if FL.file_sha256(mg) != MESH_GUARD_SHA256:
        raise FL.FaceLibraryError(f'mesh_guard_v21.py is not the reviewed {MESH_GUARD_SHA256[:16]}')
    ed = os.environ.get(EVAL_ENV) or EVAL_DIR
    have = sorted(f for f in os.listdir(ed) if f.endswith('.npz')) if os.path.isdir(ed) else []
    if have != sorted(EVAL_PINS):
        raise FL.FaceLibraryError(f'the guard\'s eval rigs: {len(have)} files, not the 10 pinned ones')
    for f, pin in EVAL_PINS.items():
        if FL.file_sha256(os.path.join(ed, f)) != pin:
            raise FL.FaceLibraryError(f'the guard\'s eval rig {f} is not the pinned {pin[:16]}')
    pp = os.path.join(v1root, PRESETS[0])
    if not os.path.isfile(pp) or FL.file_sha256(pp) != PRESETS[1]:
        raise FL.FaceLibraryError(f'the guard\'s preset_coeffs.json is not the pinned {PRESETS[1][:16]}')
    tp = os.path.join(v1root, TOPOLOGY[0])
    if not os.path.isfile(tp) or FL.file_sha256(tp) != TOPOLOGY[1]:
        raise FL.FaceLibraryError('the guard\'s topology_lod0.npz is not the pinned one')
    return ed


def pinned_presets(v1root):
    """{full preset name: coefficients} of the v1 library's preset_coeffs.json, parsed from the bytes whose sha256 was
    checked (FaceLibraryError if they are not the pinned file)."""
    with open(os.path.join(v1root, PRESETS[0]), 'rb') as f:
        raw = f.read()
    if hashlib.sha256(raw).hexdigest() != PRESETS[1]:
        raise FL.FaceLibraryError(f'the guard\'s preset_coeffs.json is not the pinned {PRESETS[1][:16]}')
    return json.loads(raw)


class V1Check:
    """identity_spec_v2.Sampler2's v1 check (identity_spec.Sampler.check: layout, finite, nearest preset >= 0.25 x
    the presets' mean distance) WITHOUT its pool: what Sampler2.__init__ computes for the check, under
    v1_arithmetic as there (the presets' names and blocks, preset_scale), and its two placement-table checks. check()
    is identity_spec.Sampler.check itself; call it inside v1_arithmetic, as Sampler2's. No presets_meta."""

    def __init__(self, presets, table, IS, V2):
        with V2.v1_arithmetic():
            self.presets = presets
            self.names, self.blocks = IS.AS.check_presets(presets)
            self.scale = IS.preset_scale(presets)
        self.table = table
        if int(table['n_patches']) != len(self.blocks):
            raise RuntimeError(f"placement table has {table['n_patches']} patches, the presets {len(self.blocks)}")
        miss = sorted({V2.short(p) for p in presets} - set(table['z']))
        if miss:
            raise RuntimeError(f'presets missing from the placement table: {miss}')
        self._check = IS.Sampler.check

    def check(self, v):
        return self._check(self, v)


def preset_mesh_guard(MG, v1lib, eval_dir, presets):
    """mesh_guard_v21.MeshGuard with its 29 preset geometries made from preset_coeffs.json, each preset alone on every
    patch with its own coefficients (MeshGuard's preset branch: n_patches 22, every GROUP_KEYS group the preset at
    weight 1), in sorted full-name order, instead of from the PR states. Nm's mean follows that order; for the v1
    library it is the order of MeshGuard's sorted PR glob (r1lf_equivalence.py: every array equal byte for byte). Everything else is MeshGuard.__init__'s code, unchanged; its methods (geo, score, blink,
    measure) are MeshGuard's. Opens face_model_presets.npz, topology_lod0.npz and the eval rigs; no label file."""
    FM, np_, NH = MG.FM, np, MG.NH
    G_ = MG.MeshGuard.__new__(MG.MeshGuard)
    G_.M = FM.load_model(os.path.join(v1lib, 'face_model_presets.npz'))
    tz = np_.load(os.path.join(v1lib, 'identities', 'topology_lod0.npz'))
    fs, fv = tz['m0_face_sizes'], tz['m0_face_verts']
    T, o = [], 0
    for n in fs:
        p = fv[o:o + n]
        for k in range(1, n - 1):
            T.append((p[0], p[k], p[k + 1]))
        o += n
    G_.T = np_.array(T, np_.int64)
    T = G_.T
    G_.E = np_.unique(np_.sort(np_.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1), axis=0)
    Dtr = np_.asarray(G_.M['Dtr'])[:NH]
    dom = np_.argmax(np_.where(np_.arange(Dtr.shape[1])[None, :] == 19, -np_.inf, Dtr), axis=1)
    eye_v = np_.isin(dom, [7, 8])
    G_.eye_e = eye_v[G_.E[:, 0]] & eye_v[G_.E[:, 1]]
    G = []
    G_.pr_files = ()                                     # none read: the presets come from preset_coeffs.json
    G_.preset_keys = sorted(presets)
    for nm in G_.preset_keys:
        face = {'coeffs': presets[nm], 'n_patches': 22, 'patch_weights': {g: {nm: 1.0} for g in MG.GROUP_KEYS}}
        V = FM.rest_from_presets(face, G_.M, check_mix=False).astype(np_.float64)[:NH]
        G.append(G_.geo(V))
    if len(G) != 29:
        raise RuntimeError(f'{len(G)} presets, not 29')
    G_.Lmin = np_.min([g[0] for g in G], 0)
    G_.Lmax = np_.max([g[0] for g in G], 0)
    G_.Amin = np_.min([g[1] for g in G], 0)
    Nm = np_.mean([g[2] for g in G], 0)
    G_.Nm = Nm / np_.maximum(np_.linalg.norm(Nm, axis=1), 1e-30)[:, None]
    G_.eval_files = sorted(f for f in os.listdir(eval_dir) if f.endswith('.npz'))
    if len(G_.eval_files) != 10:
        raise RuntimeError(f'{len(G_.eval_files)} eval files in {eval_dir}, not the 10 WP4 rigs')
    Ds, Tb = [], None
    for f in G_.eval_files:
        z = np_.load(os.path.join(eval_dir, f))
        names = [str(x) for x in z['names']]
        H = z['head'].astype(np_.float64)
        Ds.append(H[names.index('blink')] - H[0])
        Tb = z['tri_head'].astype(np_.int64)
    G_.Eb = np_.unique(np_.sort(np_.concatenate([Tb[:, [0, 1]], Tb[:, [1, 2]], Tb[:, [2, 0]]]), axis=1), axis=0)
    G_.dE = [D[G_.Eb[:, 0]] - D[G_.Eb[:, 1]] for D in Ds]
    G_.v2lib = None
    G_._v2 = {}
    G_.last_meshes = None
    return G_


class PlacedGuard:
    """Opened on first use (check_pins first). The MeshGuard (29 preset rests, 10 eval rigs: seconds to build) is
    shared per process by its input folders; every PlacedGuard checks the pins before it uses it. The caller's presets
    must be the pinned preset_coeffs.json (the v1 check and the geometries use the same presets). Label-free."""

    def __init__(self, v1root, presets, table):
        self.v1root, self.presets, self.table = v1root, presets, table
        self._G = self._S2 = None

    def check_pins(self):
        return check_pins(self.v1root)

    def _open(self):
        if self._G is None:
            ed = self.check_pins()
            if SCALE not in sys.path:
                sys.path.insert(0, SCALE)
            import identity_spec as IS
            import mesh_guard_v21 as MG
            V2 = FL._v2()
            pinned = pinned_presets(self.v1root)
            if self.presets != pinned:
                raise FL.FaceLibraryError('the guard\'s presets are not the pinned preset_coeffs.json '
                                          f'({PRESETS[1][:16]})')
            self.presets = pinned                        # the parsed pinned file: a caller's later change can't drift
            self._IS, self._V2 = IS, V2
            self._S2 = V1Check(self.presets, self.table, IS, V2)
            k = (os.path.realpath(self.v1root), os.path.realpath(ed))
            if k not in _OPENED:
                _OPENED[k] = preset_mesh_guard(MG, self.v1root, ed, pinned)
            self._G = _OPENED[k]
        return self._G

    def numbers(self, rest32, coeffs):
        G = self._open()
        num = G.measure(np.asarray(rest32, np.float32))
        with self._V2.v1_arithmetic():
            why = self._S2.check([float(x) for x in coeffs])
            near = self._IS.nearest_preset([float(x) for x in coeffs], self.presets, self._S2.scale)
        return {'v1_guards': why or ('near_preset' if float(near[0]) < NEAR_MIN else 'pass'),
                'near_preset_distance': float(near[0]),
                'G1_edges_under_0.25x': int(num['edges_under_0.25x_preset_min']),
                'G2_blink_pred': float(num['blink_pred']),
                'G3_eye_edges_under_0.5x': int(num['eye_edges_under_0.5x']),
                'G3_tris_flipped': int(num['tris_flipped_vs_presets'])}

    def check(self, rest32, coeffs, base):
        """The edited face's numbers, or PlacedGuardRefusal."""
        num = self.numbers(rest32, coeffs)
        bad = failures(num, base)
        if bad:
            raise PlacedGuardRefusal(f'the edited face fails its guards ({bad})')
        return num

    def unplaced(self, coeffs):
        """v1's guards on a face's UNPLACED coefficients: backend.FaceAuthority.unplaced_guard's body, for a
        caller outside the server. {'v1_guards': 'pass' or the failing guard, 'near_preset_distance'}."""
        self._open()
        v = [float(x) for x in coeffs]
        with self._V2.v1_arithmetic():
            why = self._S2.check(v)
            near = self._IS.nearest_preset(v, self.presets, self._S2.scale)
        return {'v1_guards': why or ('near_preset' if float(near[0]) < NEAR_MIN else 'pass'),
                'near_preset_distance': float(near[0])}


def label_free_guard(v1root, presets, table):
    """The placed-edit guard for a caller outside the server (P26a's sampler): a PlacedGuard (check_pins, numbers,
    check, unplaced), opened on first use. presets: the pinned preset_coeffs.json ({full name: coefficients}); table:
    the placement table (facelib's library('identity_v21').verifier()). Reads no label.
    The server's whole rule for an edited placed face (backend.FaceAuthority.evaluate), in its order:
      0. backend.head_geometry(rest)['problems'] is empty (FaceGeometryError otherwise; every face, edited or not);
      1. T_place[ANCHOR_PATCH] == 0 (the anchor patch 19 never moves);
      2. base = the unedited base's G3 counts: a v2.1 start's are 0 and 0; a load's are numbers() of its stored
         state's rest (face_model.rest_from_presets(state, check_mix=False)) and coefficients (guard_base);
      3. unplaced(the face's unplaced coefficients)['v1_guards'] == 'pass' (refused first);
      4. check(rest32, placed coefficients, base) (v1 guards on the placed state, G1, G2, G3 against base).
    check() alone is step 4 only."""
    return PlacedGuard(v1root, presets, table)
