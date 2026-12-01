"""E2 face primitives: shared code. chargen design/primitives, 2026-11-11. numpy only (no Unreal, no GPU).

The face of an identity_spec face (L0-L3) is fully given by its per-group preset weights: 15 groups (7 mirrored
pairs, 7 central patches, the anchor patch 19) x 29 presets, each group's weights summing to 1. Bo (in no pool,
missed by the presets model) is held at 0, so a group has 28 free weights and 27 free directions.

  rest(Wg)            [15, 29] group weights -> rest mesh [33,845, 3] cm (the presets model, face_model.py Part A)
  rest_sub(Wg, vidx)  the same for a few vertices (features)
  features(V)         the 24 named features in mm (FEATURES below)
  Read-only use of the library on D:. Nothing here writes outside the caller's folders.
"""
import json
import os
import sys

import numpy as np

# The library and E2 folders: the laptop's D: paths unless the caller names others (a box: CHARGEN_MH_LIB and
# CHARGEN_E2_OUT, the variables scene_server/backend.py reads). REPO is the chargen checkout holding this file.
LIB = os.environ.get('CHARGEN_MH_LIB') or '/data/chargen_data/metahuman/lib_2026-11-10/mh_lib'
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SCALE = os.path.join(REPO, 'mh_trial', 'scale')
for _p in (SCALE, os.path.join(REPO, 'mh_trial', 'blender'), os.path.join(REPO, 'mh_hair'), os.path.join(REPO, 'mh_makeup')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import face_model as FM  # noqa: E402

OUT = os.environ.get('CHARGEN_E2_OUT') or '/data/chargen_data/primitives_2026-11-11/e2_face'
GROUPS = [(0,), (1, 2), (3,), (4,), (5, 6), (7, 8), (9, 10), (11, 12), (13,), (14, 15), (16,), (17,), (18,), (20, 21), (19,)]
GKEYS = ['+'.join(str(p) for p in g) for g in GROUPS]
NG, NP = len(GROUPS), 22
BO = 'Bo'
MESH_NAMES = ['head_lod0_mesh', 'teeth_lod0_mesh', 'saliva_lod0_mesh', 'eyeLeft_lod0_mesh', 'eyeRight_lod0_mesh',
              'eyeshell_lod0_mesh', 'eyelashes_lod0_mesh', 'eyeEdge_lod0_mesh', 'cartilage_lod0_mesh']
MESH_COUNTS = [24049, 4246, 660, 770, 770, 552, 2144, 268, 386]
OFFS = np.concatenate([[0], np.cumsum(MESH_COUNTS)]).astype(int)
NHEAD = MESH_COUNTS[0]


def jdump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + '.tmp', 'w') as fh:
        json.dump(obj, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    os.replace(path + '.tmp', path)


# ------------------------------------------------------------------------------------------------- the model
class Model:
    """The presets model (face_model_presets.npz) evaluated straight from group weights."""

    def __init__(self, path=os.path.join(LIB, 'face_model_presets.npz')):
        M = FM.load_model(path)
        self.M = M
        self.names = [FM.short_name(n) for n in M['preset_names']]
        self.J = len(self.names)
        self.bo = self.names.index(BO)
        self.free = np.array([j for j in range(self.J) if j != self.bo])
        self.blocks = M['blocks']
        PC = M['preset_coeffs']
        self.PC = PC
        # per patch: preset quaternions (raw, [J, 4] as x, y, z, w) and translations [J, 3]
        self.Q = np.stack([PC[:, s0 + FM.QUAT_AT:s0 + FM.QUAT_AT + 4] for s0, s1 in self.blocks], 0)     # [P, J, 4]
        self.T = np.stack([PC[:, s0 + FM.TRANS_AT:s0 + FM.TRANS_AT + 3] for s0, s1 in self.blocks], 0)   # [P, J, 3]
        self.S = np.stack([PC[:, s0 + FM.SCALE_AT] for s0, s1 in self.blocks], 0)                         # [P, J]
        self.c = M['c']
        self.Dtr = M['Dtr']
        self.pidx = [M[f'pidx{p}'].astype(np.int64) for p in range(NP)]
        self.Z = [M[f'Z{p}'].astype(np.float64).reshape(self.J, -1) for p in range(NP)]          # [J, n_p * 3]
        self.group_of_patch = np.zeros(NP, int)
        for g, ps in enumerate(GROUPS):
            for p in ps:
                self.group_of_patch[p] = g
        self._sub = {}

    # weights
    def patch_weights(self, Wg):
        """[15, J] group weights -> [22, J] per-patch weights."""
        return np.asarray(Wg, np.float64)[self.group_of_patch]

    def rigid(self, m):
        """Per patch: Epic's matrix of the raw mixed quaternion [P, 3, 3], translation [P, 3]."""
        q = np.einsum('pj,pjc->pc', m, self.Q)           # x, y, z, w
        t = np.einsum('pj,pjc->pc', m, self.T)
        x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        R = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                      np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                      np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)
        return R, t

    def rest(self, Wg):
        """Rest mesh [33,845, 3] cm (float64) of the group weights Wg [15, J]. Scale entry stays 1 (all presets agree)."""
        m = self.patch_weights(Wg)
        R, t = self.rigid(m)
        v = self.c + self.Dtr @ t
        for p in range(NP):
            idx = self.pidx[p]
            if len(idx):
                loc = (m[p] @ self.Z[p]).reshape(-1, 3)
                v[idx] += loc @ R[p].T
        return v

    def _subset(self, vidx):
        key = tuple(int(i) for i in vidx)
        if key not in self._sub:
            vidx = np.asarray(key, np.int64)
            parts = []
            for p in range(NP):
                pos = {int(v): k for k, v in enumerate(self.pidx[p])}
                rows = [(r, pos[int(v)]) for r, v in enumerate(vidx) if int(v) in pos]
                if rows:
                    r_, k_ = np.array(rows).T
                    cols = (k_[:, None] * 3 + np.arange(3)[None]).ravel()
                    parts.append((p, r_, self.Z[p][:, cols]))
            self._sub[key] = (vidx, self.c[vidx], self.Dtr[vidx], parts)
        return self._sub[key]

    def rest_sub(self, Wg, vidx):
        vidx, c, Dtr, parts = self._subset(vidx)
        m = self.patch_weights(Wg)
        R, t = self.rigid(m)
        v = c + Dtr @ t
        for p, r_, Zs in parts:
            loc = (m[p] @ Zs).reshape(-1, 3)
            v[r_] += loc @ R[p].T
        return v

    # states for files
    def state_of(self, Wg):
        """The 1,397-number state of the group weights (FM.mix_state; entries all presets agree on are copied)."""
        m = self.patch_weights(Wg)
        v = FM.mix_state(m, self.PC, self.blocks)
        same = np.all(self.PC == self.PC[0:1], axis=0)
        v[same] = self.PC[0, same]
        return v

    def face_dict(self, Wg, fid, extra=None):
        """A state.json dict in identity_spec's form (patch_weights per group key, preset short names, exact sums)."""
        sys.path.insert(0, SCALE)
        import identity_spec as IS
        pw = {}
        for g, key in enumerate(GKEYS):
            names = [self.names[j] for j in self.free if Wg[g, j] != 0.0]
            vals = IS.exactify([float(Wg[g, self.names.index(n)]) for n in names])
            pw[key] = {n: x for n, x in sorted(zip(names, vals))}
        Wx = np.zeros_like(np.asarray(Wg, np.float64))
        for g, key in enumerate(GKEYS):
            for n, x in pw[key].items():
                Wx[g, self.names.index(n)] = x
        st = self.state_of(Wx)
        d = {'id': fid, 'version': 'e2_face_edit_v1', 'level': 'E2', 'n_patches': NP, 'n_entries': int(len(st)),
             'patch_weights': pw, 'coeffs': [float(x) for x in st]}
        if extra:
            d.update(extra)
        return d, Wx


# ------------------------------------------------------------------------------------------------- state versions
# Model.rest(W) is a face's whole rest only when its state is weights only. identity_v2 / identity_v21 states keep
# v1's patch_weights and add a per-group placement T_place (WP1's M1 work list): rest = Model.rest(W) + Dtr @ T_place,
# T_place[p] = placement.delta_cm[group of p] (+ offset.offset_cm[group of p] for identity_v21; patch 19 never moves).
# So W alone silently gives v1's placement: the loaders below refuse such states (and any unknown version: fail
# closed), unless the caller adds T_place itself and says so (allow_placed=True, load_face_weights only).
WEIGHTS_ONLY_VERSIONS = ('identity_v1', 'e2_face_edit_v1')
PLACED_VERSIONS = ('identity_v2', 'identity_v21')
PLACEMENT_KEYS = ('placement', 'offset', 'edit_guard', 'mix_placement')   # the scene server's edited placed faces
POOL_CACHE_V1_SHA256 = '4a2a1929d44ea16ae1e475ddfc9183612cb9c76705a3695ba76be5cf24db6421'   # e2_represent.py, 1,200 v1 L2 faces


class PlacedStateError(ValueError):
    """A face state (or a pool cache) whose rest is not Model.rest of its weights alone: refused."""


def check_weights_only(face, what='e2lib'):
    """Return if the face state is weights only (identity_v1 / e2_face_edit_v1, no placement fields); else raise
    PlacedStateError with what to do instead."""
    v = face.get('version')
    keys = [k for k in PLACEMENT_KEYS if k in face]
    if v in WEIGHTS_ONLY_VERSIONS and not keys:
        return
    fid = face.get('id')
    if v in PLACED_VERSIONS or keys:
        raise PlacedStateError(
            f"{what}: face {fid!r} (version {v!r}) carries a per-group placement ({', '.join(keys) or 'none stored'}): its rest is "
            f"Model.rest(W) + Dtr @ T_place, and its weights alone give v1's placement. Load it with a placement-aware loader "
            f"(T_place from placement.delta_cm, plus offset.offset_cm for identity_v21; patch 19 never moves; a mixed placed "
            f"face (mix_placement) uses T': its base's T_place (digest mix_placement.base_t_place_sha256) plus "
            f"mix_placement.delta_cm on each mixed group's patches, digest t_place_sha256) that passes allow_placed=True to "
            f"load_face_weights.")
    raise PlacedStateError(f"{what}: face {fid!r} has version {v!r}: only {' / '.join(WEIGHTS_ONLY_VERSIONS)} states rebuild "
                           f"from their weights alone ({' / '.join(PLACED_VERSIONS)} also need T_place); refused.")


def load_face_weights(model, face, allow_placed=False):
    """[15, J] group weights of an identity_spec face dict. A placed (identity_v2 / identity_v21) or unknown state is
    refused (PlacedStateError) unless allow_placed=True: a caller that passes it has dispatched on the version itself and
    adds T_place to every rest it builds from these weights (rest = Model.rest(W) + Dtr @ T_place). Model.face_dict
    writes weights-only states: never give it the weights of a placed face."""
    if not allow_placed:
        check_weights_only(face, 'e2lib.load_face_weights')
    W = np.zeros((NG, model.J))
    for g, key in enumerate(GKEYS):
        for n, x in face['patch_weights'][key].items():
            W[g, model.names.index(FM.short_name(n))] = float(x)
    return W


def load_level(model, level='L2', lib=LIB):
    """(ids, [N, 15, J] weights, labels) of one library level. Weights only: a placed or unknown state is refused
    (PlacedStateError), with no opt-in (a placed library needs a loader that also returns each face's T_place)."""
    d = os.path.join(lib, 'identities', level)
    ids, Ws, meta = [], [], []
    for i in sorted(os.listdir(d)):
        f = os.path.join(d, i, 'state.json')
        if not os.path.isfile(f):
            continue
        face = json.load(open(f))
        check_weights_only(face, f'e2lib.load_level({level!r}, {lib!r})')
        ids.append(i)
        Ws.append(load_face_weights(model, face))
        meta.append({'k': face.get('k'), 'version': face.get('version')})
    return ids, np.array(Ws), meta


def load_pool_cache(path=None):
    """E2's pool cache (ids, W, F, Wmean; written by e2_represent.py) after checking that its faces are weights
    only. A cache that records its states' versions (state_versions: 1-D, one per id, same shape as ids) must hold only
    weights-only versions; one that does not (the cache of 11 Nov) must be the v1 cache itself (POOL_CACHE_V1_SHA256).
    Else PlacedStateError: W alone would rebuild its faces with v1's placement. Returns the open NpzFile (np.load, no
    pickles), as the readers used before."""
    import hashlib
    path = path or os.path.join(OUT, 'pool_cache.npz')
    z = np.load(path, allow_pickle=False)
    if 'state_versions' in z.files:
        sv = z['state_versions']
        ids_shape = z['ids'].shape if 'ids' in z.files else None
        if sv.ndim != 1 or sv.size == 0 or sv.shape != ids_shape:           # a stamp must vouch for every face (S1)
            z.close()
            raise PlacedStateError(f'e2lib.load_pool_cache: {path}: state_versions must be 1-D, non-empty and one per id '
                                   f'(state_versions {sv.shape}, ids {ids_shape}); refused.')
        bad = sorted({str(v) for v in sv} - set(WEIGHTS_ONLY_VERSIONS))
        if bad:
            z.close()
            raise PlacedStateError(f'e2lib.load_pool_cache: {path} holds {bad} states: their W alone gives v1\'s placement '
                                   f'(a placed pool needs T_place per face, e.g. WP1\'s pools_<library>.npz); refused.')
        return z
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    if h.hexdigest() != POOL_CACHE_V1_SHA256:
        z.close()
        raise PlacedStateError(f'e2lib.load_pool_cache: {path} records no state versions and is not the v1 pool cache '
                               f'(sha256 {h.hexdigest()[:16]}... vs {POOL_CACHE_V1_SHA256[:16]}...); rebuild it with '
                               f'e2_represent.py, which records them. Refused.')
    return z


# ------------------------------------------------------------------------------------------------- topology
def topology(lib=LIB):
    z = np.load(os.path.join(lib, 'identities', 'topology_lod0.npz'))
    F = z['m0_face_verts'].reshape(-1, 4).astype(np.int64)
    UVF = z['m0_corner_uv'].reshape(-1, 4, 2).astype(np.float64)
    out = {'F': F, 'UVF': UVF}
    for k in range(9):
        fs = z[f'm{k}_face_sizes']
        fv = z[f'm{k}_face_verts']
        out[f'faces{k}'] = (fs, fv)
    return out


def triangles(fs, fv):
    """Fan-triangulate polygons (sizes fs, flat vertex list fv) -> [T, 3]."""
    T, o = [], 0
    for n in fs:
        poly = fv[o:o + n]
        for k in range(1, n - 1):
            T.append((poly[0], poly[k], poly[k + 1]))
        o += n
    return np.array(T, np.int64)


def vertex_uv(F, UVF, nv=NHEAD):
    vuv = np.zeros((nv, 2))
    vuv[F.ravel()] = UVF.reshape(-1, 2)
    return vuv


# ------------------------------------------------------------------------------------------------- landmarks
# UV places (Blender 'DiffuseUV'; u > 0.5 = subject's left = +x of the DNA), read at run time from the anchor file
# (mh_topology.anchor_set; built by mh_hair/build_mh_anchors.py from your own MetaHuman export). Each name says which
# set and point it is; no UV number is held here. The right side is the mirror u -> 1 - u.
LMK_MID_FROM = {'trichion': ('LMK_UV', 'trichion'), 'forehead_mid': ('LMK_UV', 'forehead_mid'),
                'nasion': ('MAKEUP_LMK', 'nose_bridge'), 'nose_upper': ('MAKEUP_LMK', 'nose_upper'),
                'nose_tip': ('LMK_UV', 'nose_tip'), 'subnasale': ('LMK_UV', 'subnasale'),
                'pogonion': ('LMK_UV', 'pogonion'), 'menton': ('LMK_UV', 'menton')}
LMK_SIDE_FROM = {'eye_inner': ('MAKEUP_LMK', 'eye_inner'), 'eye_outer': ('MAKEUP_LMK', 'eye_outer'),
                 'brow_mid': ('BROW_ROW2_UV', 2), 'cheekbone': ('MAKEUP_LMK', 'cheekbone_c'),
                 'cheek_apple': ('MAKEUP_LMK', 'cheek_apple'), 'cheek_mid': ('MAKEUP_LMK', 'cheek_outer2'),
                 'jaw_angle': ('MAKEUP_LMK', 'jaw_angle'), 'chin_side': ('MAKEUP_LMK', 'jawline_1'),
                 'ala': ('MAKEUP_LMK', 'ala'), 'temple': ('MAKEUP_LMK', 'temple'), 'pre_ear': ('LMK_UV', 'pre_ear_L')}


def landmark_places():
    """(LMK_MID, LMK_SIDE): {name: (u, v)} from the anchor file."""
    import mh_topology as MT

    def place(where):
        s, k = where
        u, v = MT.anchor_set(s)[k]
        return (float(u), float(v))
    return ({k: place(w) for k, w in LMK_MID_FROM.items()}, {k: place(w) for k, w in LMK_SIDE_FROM.items()})


def resolve_landmarks(V0, topo):
    """{name: vertex index} on the shared topology: UV places -> nearest head vertex; lip and lid points from the
    topology rings of mh_regions (mouth ring 16 = vermilion border, ring 5 = where the closed lips meet, eye ring 0 =
    lid margin) on the mean face V0 (cm, DNA axes). Fixed indices: every face uses the same vertices."""
    import mh_regions as MR
    import mh_topology as MT
    LMK_MID, LMK_SIDE = landmark_places()
    F, UVF = topo['F'], topo['UVF']
    vuv = vertex_uv(F, UVF)
    out = {}

    def near(uv):
        return int(np.argmin(np.linalg.norm(vuv - np.asarray(uv), axis=1)))
    for k, uv in LMK_MID.items():
        out[k] = near(uv)
    for k, (u, v) in LMK_SIDE.items():
        out[k + '_L'] = near((u, v))
        out[k + '_R'] = near((1.0 - u, v))
    T = MT.Topology(F, UVF, n_verts=NHEAD)
    loops = MR.boundary_loops(T)
    rm = MR.vertex_rings(T, loops['mouth'])
    head = np.arange(NHEAD)
    x, y = V0[:NHEAD, 0], V0[:NHEAD, 1]
    mouth_c = V0[loops['mouth']].mean(0)
    for ring, tag in ((16, 'lip_border'), (5, 'lip_contact')):
        r = head[rm == ring]
        mid = r[np.abs(x[r] - mouth_c[0]) < 0.25]
        out[f'{tag}_up'] = int(mid[np.argmax(y[mid])])
        out[f'{tag}_lo'] = int(mid[np.argmin(y[mid])])
    r5 = head[rm == 5]
    out['mouth_corner_L'] = int(r5[np.argmax(x[r5])])
    out['mouth_corner_R'] = int(r5[np.argmin(x[r5])])
    for side, lk in (('L', 'eye_L'), ('R', 'eye_R')):
        lp = loops[lk]
        cx = V0[lp, 0].mean()
        mid = lp[np.abs(V0[lp, 0] - cx) < 0.15]
        out[f'lid_up_{side}'] = int(mid[np.argmax(V0[mid, 1])])
        out[f'lid_lo_{side}'] = int(mid[np.argmin(V0[mid, 1])])
    return out


# features: (name, kind, landmarks, note). Units mm; x = subject's left, y up, z front (DNA axes).
FEATURES = [
    ('face_width_cheekbones', 'xw', ('cheekbone',), 'x distance of the two zygomatic-arch points (bizygomatic width)'),
    ('forehead_width', 'xw', ('temple',), 'x distance of the two temple points'),
    ('midcheek_width', 'xw', ('cheek_mid',), 'x distance of the mid-cheek points (lateral cheek fullness)'),
    ('jaw_width', 'xw', ('jaw_angle',), 'x distance of the jaw angles (bigonial width)'),
    ('chin_width', 'xw', ('chin_side',), 'x distance of the two chin-side points of the jawline'),
    ('face_length', 'dy', ('nasion', 'menton'), 'nasion above menton (morphological face height)'),
    ('forehead_height', 'dy', ('trichion', 'nasion'), 'hairline point above nasion'),
    ('chin_height', 'dy', ('lip_border_lo', 'menton'), 'lower vermilion border above menton'),
    ('philtrum_length', 'dy', ('subnasale', 'lip_border_up'), 'subnasale above the upper vermilion border'),
    ('nose_length', 'dy', ('nasion', 'subnasale'), 'nasion above subnasale'),
    ('nose_width', 'xw', ('ala',), 'x distance of the two alae'),
    ('nose_bridge_height', 'dz_mid_side', ('nose_upper', 'eye_inner'), 'upper dorsum ahead of the inner eye corners'),
    ('nose_tip_projection', 'dz_mid_side', ('nose_tip', 'ala'), 'nose tip ahead of the alae'),
    ('eye_spacing', 'xw', ('eye_inner',), 'x distance of the inner eye corners (intercanthal width)'),
    ('eye_width', 'dist_side', ('eye_inner', 'eye_outer'), 'inner to outer eye corner, 3D, mean of both eyes'),
    ('eye_height', 'dy_side', ('lid_up', 'lid_lo'), 'upper above lower lid margin at mid-eye, mean of both eyes'),
    ('mouth_width', 'xw', ('mouth_corner',), 'x distance of the mouth corners (lip contact line ends)'),
    ('upper_lip_height', 'dy', ('lip_border_up', 'lip_contact_up'), 'upper vermilion border above the lip contact line'),
    ('lower_lip_height', 'dy', ('lip_contact_lo', 'lip_border_lo'), 'lip contact line above the lower vermilion border'),
    ('upper_lip_projection', 'dz', ('lip_border_up', 'subnasale'), 'upper vermilion border ahead of subnasale'),
    ('chin_projection', 'dz', ('pogonion', 'subnasale'), 'pogonion ahead of subnasale (negative = behind)'),
    ('brow_ridge_projection', 'dz_side', ('brow_mid', 'lid_up'), 'mid-brow ahead of the upper lid margin, mean of both sides'),
    ('brow_height', 'dy_side', ('brow_mid', 'lid_up'), 'mid-brow above the upper lid margin, mean of both sides'),
    ('cheek_projection', 'dz_side', ('cheek_apple', 'eye_outer'), 'cheek apple ahead of the outer eye corner, mean of both sides'),
]
FNAMES = [f[0] for f in FEATURES]
NF = len(FEATURES)
# face_length = nose_length + philtrum + upper + lower lip height + chin_height + the closed-lip contact gap (about 0):
# with all six held, moving face_length means opening the lips (first run: 3.0 units of weight per mm, 5 mm off by 4.8 mm).
# So it is not an independent control: it is measured, and offered as a macro (the vertical chain moves, the rest held).
DERIVED = ('face_length',)
CTRL = [k for k, n in enumerate(FNAMES) if n not in DERIVED]


class Features:
    """Feature values (mm) from a mesh (cm) at fixed vertex indices; linear in the vertices except eye_width (a 3D
    length)."""

    def __init__(self, lmk):
        self.lmk = lmk
        names = set()
        for _, kind, ls, _n in FEATURES:
            if kind == 'xw':
                names.update([ls[0] + '_L', ls[0] + '_R'])
            elif kind in ('dy', 'dz'):
                names.update(ls)
            elif kind == 'dz_mid_side':
                names.update([ls[0], ls[1] + '_L', ls[1] + '_R'])
            else:
                names.update([l + s for l in ls for s in ('_L', '_R')])
        missing = sorted(n for n in names if n not in lmk)
        if missing:
            raise KeyError(f'landmarks not resolved: {missing}')
        self.used = sorted(names)
        self.vidx = np.array([lmk[n] for n in self.used], np.int64)
        self.pos = {n: k for k, n in enumerate(self.used)}

    def from_points(self, P):
        """P [len(used), 3] cm (the vertices self.vidx) -> [NF] mm."""
        g = lambda n: P[self.pos[n]] * 10.0                      # noqa: E731
        out = []
        for name, kind, ls, _n in FEATURES:
            if kind == 'xw':
                v = g(ls[0] + '_L')[0] - g(ls[0] + '_R')[0]
            elif kind == 'dy':
                v = g(ls[0])[1] - g(ls[1])[1]
            elif kind == 'dz':
                v = g(ls[0])[2] - g(ls[1])[2]
            elif kind == 'dz_mid_side':
                v = g(ls[0])[2] - 0.5 * (g(ls[1] + '_L')[2] + g(ls[1] + '_R')[2])
            elif kind == 'dist_side':
                v = 0.5 * sum(np.linalg.norm(g(ls[0] + s) - g(ls[1] + s)) for s in ('_L', '_R'))
            elif kind == 'dy_side':
                v = 0.5 * sum(g(ls[0] + s)[1] - g(ls[1] + s)[1] for s in ('_L', '_R'))
            elif kind == 'dz_side':
                v = 0.5 * sum(g(ls[0] + s)[2] - g(ls[1] + s)[2] for s in ('_L', '_R'))
            else:
                raise ValueError(kind)
            out.append(float(v))
        return np.array(out)

    def of_mesh(self, V):
        return self.from_points(np.asarray(V)[self.vidx])

    def of_weights(self, model, Wg):
        return self.from_points(model.rest_sub(Wg, self.vidx))


# ------------------------------------------------------------------------------------------------- regions
def eye_centres(V):
    return np.stack([V[OFFS[3]:OFFS[4]].mean(0), V[OFFS[4]:OFFS[5]].mean(0)])


def head_regions(V0):
    """blend_compare.regions on the head mesh of V0 (cm, DNA axes) -> {region: mask over head vertices}."""
    import blend_compare as BC
    Vb = np.stack([V0[:, 0], -V0[:, 2], V0[:, 1]], 1) / 100.0
    eyes = eye_centres(Vb)
    m, iod = BC.regions(Vb[:NHEAD], eyes)
    m['face'] = np.any([m[r] for r in BC.FACE_REGIONS], axis=0)
    return m, iod * 1000.0


def err_stats(e):
    e = np.asarray(e, np.float64).ravel()
    return {'p50': round(float(np.percentile(e, 50)), 4), 'p95': round(float(np.percentile(e, 95)), 4), 'max': round(float(e.max()), 4)}


# ------------------------------------------------------------------------------------------------- weight space
FROZEN_BASIS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'frozen',
                            'e2_zero_sum_basis_28.npy')
FROZEN_BASIS_SHA256 = '06db618e9b5ef9dfdb80aef795651956b021e21bca8827c79602b90db660e167'   # raw '<f8' C-order bytes


def zero_sum_basis(n):
    """Orthonormal basis [n, n-1] of the zero-sum vectors of length n: the FROZEN basis, loaded and hash-checked.

    SPEC v3 G1 (graphics review 2, edit made at the coordinator's request, 2026-11-11). This used to return
    U[:, :n-1] of the SVD of I - 1/n. Its n-1 singular values are equal, so LAPACK may return any rotation, and it does
    on other OpenBLAS kernels (Haswell = Zen 2/3, Sandybridge). controls.npz J and controls_anchored.npz D are in the
    basis of this laptop's default kernel (SkylakeX), frozen by ../frozen/make_frozen_basis.py. Never recomputed."""
    import hashlib
    if n != 28:
        raise ValueError(f'zero_sum_basis: only n = 28 is frozen (got {n}); freeze another n before using it')
    b = np.load(FROZEN_BASIS, allow_pickle=False)
    h = hashlib.sha256(np.ascontiguousarray(b, dtype='<f8').tobytes()).hexdigest()
    if b.shape != (n, n - 1) or h != FROZEN_BASIS_SHA256:
        raise RuntimeError(f'frozen basis {FROZEN_BASIS}: shape {b.shape} or sha256 {h[:16]} does not match')
    return b


class WeightSpace:
    """Free directions: per group, the zero-sum directions over the 28 non-Bo presets (orthonormal), so a change z of
    the 405 free numbers changes the weights by B z with |B z| = |z|."""

    def __init__(self, model, groups=None):
        self.model = model
        self.groups = list(range(NG)) if groups is None else list(groups)
        nfree = len(model.free)
        b = zero_sum_basis(nfree)
        cols = []
        for g in self.groups:
            for k in range(nfree - 1):
                d = np.zeros((NG, model.J))
                d[g, model.free] = b[:, k]
                cols.append(d.ravel())
        self.B = np.array(cols).T                         # [NG * J, n]
        self.n = self.B.shape[1]
        self.col_group = np.repeat(self.groups, nfree - 1)

    def apply(self, Wg, z):
        return Wg + (self.B @ z).reshape(NG, self.model.J)


def jacobian(fun, Wg, B, h=1e-3):
    """Central differences of fun (weights -> vector) along the columns of B ([NG*J, n]) at Wg."""
    cols = []
    for k in range(B.shape[1]):
        d = B[:, k].reshape(Wg.shape) * h
        cols.append((fun(Wg + d) - fun(Wg - d)) / (2 * h))
    return np.array(cols).T
