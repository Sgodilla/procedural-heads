"""Epic's face model in numpy: face state -> rest mesh, with no Unreal editor. chargen mh_trial, 2026-11-10/11.

  python3 -I face_model.py probe-states --presets <lib>/presets/preset_coeffs.json --out <lib>/face_model_probe
        (pure Python) the states of the coefficient probe: probes.jsonl in reading order + probe_index.json.
        Read them out with ue/mh_rest.py:  lib_rest_loop.sh <N> <out>/probes.jsonl <out>/rest --stop-after-errors 100000

The rest of this file is filled in by the fit (see the functions below); `rest_from_state(state, model)` is the product.
"""
import argparse
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import anchors_spec as AS  # noqa: E402

VERSION = 'face_model_v1'
HEAD = 9                      # entries of a patch before its coefficients: scale 1, quaternion 4 (x, y, z, w), translation 3 (cm), count 1
SCALE_AT, QUAT_AT, TRANS_AT, COUNT_AT = 0, 1, 5, 8
# The layout was checked on the 29 presets (2026-11-11): entries 1-4 of every block are a unit quaternion (x, y, z, w) to
# 1e-7 (w = sqrt(1 - x^2 - y^2 - z^2)), and entry 0 is 1.0 in every preset (read here as the patch scale; mixes and anchors
# keep it at exactly 1.0 because the presets agree on it). Older notes (mh_generate.py, anchors_spec.py, patch_weights.py)
# call entries 0-3 the quaternion and entry 4 the scale. The probe of 2026-11-11 was drawn with that older reading: its
# "rotation" probes renormalised entries 0-3 (scale, x, y, z) and its "scale" probes moved w. fit_model reads every probe
# state as it was sent, so the fit does not depend on that.
STEP = 2.0                    # main coefficient step, in presets' spreads of that entry
ROT_MIN = 0.0175              # smallest rotation step on a quaternion component (about 2 degrees)
SCALE_MIN = 0.02
SEED = 20261111


# ----------------------------------------------------------------------------------------------- probe states
def mean_and_spread(presets):
    """Per-entry mean and standard deviation of the face state over the presets (quaternions renormalised in the mean)."""
    names, blocks = AS.check_presets(presets)
    X = [presets[n] for n in names]
    n, L = len(X), len(X[0])
    mean = [math.fsum(x[i] for x in X) / n for i in range(L)]
    sd = [math.sqrt(math.fsum((x[i] - mean[i]) ** 2 for x in X) / n) for i in range(L)]
    for s0, s1 in blocks:
        q = mean[s0 + QUAT_AT:s0 + QUAT_AT + 4]
        nrm = math.sqrt(math.fsum(c * c for c in q))
        mean[s0 + QUAT_AT:s0 + QUAT_AT + 4] = [c / nrm for c in q]
        mean[s0 + COUNT_AT] = X[0][s0 + COUNT_AT]
    mean[0] = X[0][0]
    return names, blocks, mean, sd


def unit_quat(v, s0):
    q = v[s0 + QUAT_AT:s0 + QUAT_AT + 4]
    nrm = math.sqrt(math.fsum(c * c for c in q))
    v[s0 + QUAT_AT:s0 + QUAT_AT + 4] = [c / nrm for c in q]


def patch_quat(v, s0):
    """The quaternion of the patch block at s0 as [w, x, y, z] (the state stores x, y, z, w)."""
    x, y, z, w = (float(c) for c in v[s0 + QUAT_AT:s0 + QUAT_AT + 4])
    return [w, x, y, z]


def probe_states(presets, seed=SEED):
    """[(id, state, info)] in reading order: the base, the early checks, then the full coefficient sweep."""
    names, blocks, base, sd = mean_and_spread(presets)
    out, seen = [], set()

    def cstep(p, k):                       # the step of coefficient k of patch p: STEP spreads (a patch's median where the presets agree)
        s0, s1 = blocks[p]
        s = sd[s0 + HEAD + k]
        if s <= 1e-9:
            c = sorted(sd[s0 + HEAD:s1])
            s = c[len(c) // 2] or 1.0
        return STEP * s

    def add(cid, v, **info):
        if cid not in seen:
            seen.add(cid)
            out.append((cid, v, info))

    def coef(p, k, f=1.0, tag='c'):
        v = list(base)
        e = blocks[p][0] + HEAD + k
        v[e] += f * cstep(p, k)
        add(f'fm_{tag}{p:02d}_{k:03d}', v, kind='coefficient', patch=p, k=k, entry=e, step=f * cstep(p, k))

    def rot(p, i, v=None, cid=None, **info):
        v = list(base) if v is None else v
        s0 = blocks[p][0]
        d = max(2.0 * sd[s0 + QUAT_AT + i], ROT_MIN)
        v[s0 + QUAT_AT + i] += d
        unit_quat(v, s0)
        add(cid or f'fm_q{p:02d}_{i}', v, **dict(dict(kind='rotation', patch=p, axis=i, step=d, quat=patch_quat(v, s0)), **info))
        return v

    def scale(p, v=None, cid=None, **info):
        v = list(base) if v is None else v
        s0 = blocks[p][0]
        d = max(2.0 * sd[s0 + SCALE_AT], SCALE_MIN)
        v[s0 + SCALE_AT] += d
        add(cid or f'fm_s{p:02d}', v, **dict(dict(kind='scale', patch=p, step=d, scale=v[s0 + SCALE_AT]), **info))
        return v

    add('fm_base', list(base), kind='base')
    rng = random.Random(seed)
    P = len(blocks)
    # ---- early checks 1: 30 coefficients at three steps (+STEP, +STEP/2, -STEP)
    lin = []
    for j in range(30):
        p = (j * 7 + 3) % P
        N = blocks[p][1] - blocks[p][0] - HEAD
        k = min((0, 5, N - 1)[j % 3], N - 1) if j < 22 else rng.randrange(N)
        if (p, k) not in lin:
            lin.append((p, k))
    for p, k in lin:
        coef(p, k)
        coef(p, k, 0.5, 'h')
        coef(p, k, -1.0, 'm')
    # ---- early checks 2: pairs (two coefficients at once; a coefficient with its patch's rotation / scale)
    for j in range(min(12, len(lin))):
        (p, k), (p2, k2) = lin[j], lin[(j * 5 + 7) % len(lin)] if j % 2 else (lin[j][0], (lin[j][1] + 3) % (blocks[lin[j][0]][1] - blocks[lin[j][0]][0] - HEAD))
        v = list(base)
        v[blocks[p][0] + HEAD + k] += cstep(p, k)
        v[blocks[p2][0] + HEAD + k2] += cstep(p2, k2)
        add(f'fm_pair{j:02d}', v, kind='two coefficients', a=[p, k], b=[p2, k2], steps=[cstep(p, k), cstep(p2, k2)])
        if (p2, k2) not in lin:
            coef(p2, k2)
    for j in range(min(6, (len(lin) + 1) // 2)):
        p, k = lin[j * 2]
        v = list(base)
        v[blocks[p][0] + HEAD + k] += cstep(p, k)
        rot(p, j % 3, v, f'fm_cq{j:02d}', kind='coefficient + rotation of its patch', k=k, cstep=cstep(p, k))
        rot(p, j % 3)
        v = list(base)
        v[blocks[p][0] + HEAD + k] += cstep(p, k)
        scale(p, v, f'fm_cs{j:02d}', kind='coefficient + scale of its patch', k=k, cstep=cstep(p, k))
        scale(p)
    # ---- early checks 3: random faces (superposition): 15 with coefficients only, 15 with rotation, scale, translation too
    for j in range(30):
        v = list(base)
        for p, (s0, s1) in enumerate(blocks):
            for e in range(s0 + HEAD, s1):
                v[e] += rng.gauss(0.0, 1.0) * sd[e]
            if j >= 15:
                for e in range(s0, s0 + 8):
                    v[e] += rng.gauss(0.0, 1.0) * sd[e]
                unit_quat(v, s0)
        add(f'fm_r{j:02d}', v, kind='random face', with_rigid=j >= 15)
    # ---- every patch's rotation (3 axes) and scale alone
    for p in range(P):
        for i in range(3):
            rot(p, i)
        scale(p)
    # ---- the sweep: every coefficient of every patch alone
    for p, (s0, s1) in enumerate(blocks):
        for k in range(s1 - s0 - HEAD):
            coef(p, k)
    return names, blocks, base, sd, out


def cmd_probe_states(a):
    presets = json.load(open(a.presets))
    names, blocks, base, sd, probes = probe_states(presets, a.seed)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'probes.jsonl'), 'w') as fh:
        for cid, v, info in probes:
            fh.write(json.dumps({'id': cid, 'coeffs': v}) + '\n')
    kinds = {}
    for cid, v, info in probes:
        kinds[info['kind']] = kinds.get(info['kind'], 0) + 1
    json.dump({'version': VERSION, 'seed': a.seed, 'presets': len(names), 'blocks': blocks, 'base': base, 'spread': sd, 'step_spreads': STEP,
               'order': [c for c, v, i in probes], 'probes': {c: i for c, v, i in probes}, 'kinds': kinds},
              open(os.path.join(a.out, 'probe_index.json'), 'w'))
    print('@@FACE_MODEL_PROBES@@', len(probes), 'states ->', a.out, json.dumps(kinds))
    return 0


# ------------------------------------------------------------------------------------------------- the model
NOISE_CM = 4e-5               # a probe moved a vertex when one coordinate changed by more than this (float32 steps are 1.5e-5 cm at head height)


def rot_matrix(q, np):
    """The matrix Epic makes of the quaternion [w, x, y, z] AS IT STANDS, not normalised:
    [[1 - 2(y^2 + z^2), 2(xy - zw), 2(xz + yw)], [2(xy + zw), 1 - 2(x^2 + z^2), 2(yz - xw)], [2(xz - yw), 2(yz + xw), 1 - 2(x^2 + y^2)]].
    Measured on the probe (2026-11-11): moving w alone by 0.02 (a quaternion of norm 1.02) is predicted to 0.0008 mm by
    this matrix, against 0.036 mm for the normalised rotation and 3 mm for |q|^2 R. Mixes of presets have |q| 0.99-1.01."""
    w, x, y, z = (float(c) for c in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat_matrix(q, np):
    """Rotation matrix of the quaternion [w, x, y, z] (normalised first)."""
    w, x, y, z = np.asarray(q, np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def fit_model(ix, read, trans, mesh_names=(), mesh_counts=(), noise_cm=NOISE_CM, states=None):
    """The model from the probe read-outs. ix = probe_index.json, read(id) -> [V, 3] float (cm) or None when that probe
    has no read-out, trans = [V, P] displacement of each vertex per cm of translation of each patch (patch_weights 'D'),
    states = {id: the state as it was sent} (probes.jsonl; needed for the rotation and scale probes).
    Returns a dict of numpy arrays (see save_model)."""
    import numpy as np
    pr, blocks, base = ix['probes'], [tuple(b) for b in ix['blocks']], np.asarray(ix['base'], np.float64)
    V0 = read('fm_base')
    if V0 is None:
        raise RuntimeError('the base read-out fm_base is missing')
    V0 = np.asarray(V0, np.float64)
    P = len(blocks)
    trans = np.asarray(trans, np.float64)
    M = {'version': VERSION, 'V0': V0.astype(np.float32), 'base': base, 'blocks': np.asarray(blocks, np.int32), 'T': trans.astype(np.float32)}
    missing, n_entries = [], 0
    for p, (s0, s1) in enumerate(blocks):
        N = s1 - s0 - HEAD
        d = [None] * N
        sup = np.abs(trans[:, p]) > 2e-5
        if sup.all():                                    # the anchor patch: every vertex follows its translation; its shape reaches fewer
            sup = np.zeros(len(V0), bool)
        for k in range(N):
            c = f'fm_c{p:02d}_{k:03d}'
            v = read(c) if c in pr else None
            if v is None:
                missing.append(c)
                continue
            d[k] = (np.asarray(v, np.float64) - V0) / float(pr[c]['step'])
            sup |= np.abs(d[k]).max(axis=1) * abs(float(pr[c]['step'])) > noise_cm
        # the lever arm of every vertex about the patch's own origin, times the vertex's weight, by least squares from the
        # patch's rotation and scale probes: a probe with scale ratio f and rotation Q = M(q) M(q0)^-1 moves it by (f Q - I) D
        A, Y = [], []
        R0i, sc0 = np.linalg.inv(rot_matrix(patch_quat(base, s0), np)), float(base[s0 + SCALE_AT])
        for c in [f'fm_q{p:02d}_{i}' for i in range(3)] + [f'fm_s{p:02d}']:
            v = read(c) if c in pr else None
            if v is None or states is None or c not in states:
                missing.append(c)
                continue
            st = states[c]
            A.append(float(st[s0 + SCALE_AT]) / sc0 * (rot_matrix(patch_quat(st, s0), np) @ R0i) - np.eye(3))
            Y.append(np.asarray(v, np.float64) - V0)
        for y in Y:
            sup |= np.abs(y).max(axis=1) > noise_cm
        idx = np.where(sup)[0].astype(np.int32)
        G = np.zeros((N, len(idx), 3), np.float32)
        for k in range(N):
            if d[k] is not None:
                G[k] = d[k][idx]
        D = np.zeros((len(idx), 3))
        if A:
            A = np.concatenate(A, axis=0)                                     # [3 n, 3]
            Yc = np.concatenate([y[idx] for y in Y], axis=1)                 # [verts, 3 n]
            D = Yc @ np.linalg.pinv(A).T                                      # least squares: A D = y
        M[f'idx{p}'], M[f'G{p}'], M[f'D{p}'] = idx, G, D.astype(np.float32)
        n_entries += N * len(idx)
    M['meta'] = json.dumps({'version': VERSION, 'units': 'cm, the axes of the head DNA (x, y up, z front)', 'patches': P, 'vertices': int(len(V0)),
                            'mesh_names': [str(x) for x in mesh_names], 'mesh_counts': [int(x) for x in mesh_counts],
                            'missing_probes': missing, 'noise_cm': noise_cm, 'coefficient_fields_vertex_entries': n_entries,
                            'form': 'v = V0 + sum_p [ (s_p / s0_p) Q_p (D_p + sum_k (c_pk - c0_pk) G_pk) - D_p + T_p (t_p - t0_p) ],  Q_p = M(q_p) M(q0_p)^-1, '
                                    'M = rot_matrix of the raw quaternion (entries 1-4 of the block: x, y, z, w; not normalised); s = entry 0'})
    return M


def save_model(path, M):
    import numpy as np
    np.savez(path if path.endswith('.npz') else path + '.npz', **M)


def load_model(path):
    """The model as a dict. Coefficient model, per patch p: idx (vertices the patch reaches), G [N_p, n_p, 3] (cm per
    unit of each coefficient at the base rotation and scale), D [n_p, 3] (weighted lever arms), T [V, P] (cm per cm of
    translation). Presets model ('kind' == 'presets'): see fit_presets."""
    import numpy as np
    z = np.load(path, allow_pickle=False)
    M = {k: z[k] for k in z.files}
    M['meta'] = json.loads(str(M['meta']))
    M['blocks'] = [tuple(int(x) for x in b) for b in M['blocks']]
    if str(M.get('kind', '')) == 'presets':
        M['kind'] = 'presets'
        M['preset_names'] = [str(x) for x in M['preset_names']]
        M['c'] = M['c'].astype(np.float64)
        M['Dtr'] = M['Dtr'].astype(np.float64)
        M['preset_coeffs'] = M['preset_coeffs'].astype(np.float64)
        return M
    M['patches'] = [(M[f'idx{p}'], M[f'G{p}'].astype(np.float64), M[f'D{p}'].astype(np.float64)) for p in range(len(M['blocks']))]
    M['V0'] = M['V0'].astype(np.float64)
    M['T'] = M['T'].astype(np.float64)
    return M


def rest_from_state(state, model, transposed=False, rotate_translation=False, check_mix=True):
    """Face state -> rest mesh, float32 [33,845, 3], cm, the head DNA's axes and vertex order (the nine LOD0 meshes one
    after the other). Pure numpy; `model` from load_model().
      presets model (face_model_presets.npz): `state` is a preset-mix face as identity_spec writes it (a dict with
          'coeffs', 'n_patches' and 'patch_weights', or a preset with 'preset'); its coefficients must be the mix of
          its weights (checked unless check_mix=False).
      coefficient model (face_model.npz): `state` is the 1,397 numbers of Epic's layout (or a dict with 'coeffs')."""
    if model.get('kind') == 'presets':
        if not isinstance(state, dict):
            raise ValueError('the presets model needs the face as a dict with its patch weights (identity_spec state.json)')
        return rest_from_presets(state, model, check_mix)
    if isinstance(state, dict):
        state = state['coeffs']
    return rest_from_coefficients(state, model, transposed, rotate_translation)


def rest_from_coefficients(state, model, transposed=False, rotate_translation=False):
    """The coefficient model (Part B, from the probe read-outs); see rest_from_state."""
    import numpy as np
    st, base = np.asarray(state, np.float64), model['base']
    if len(st) != len(base) or AS.patch_blocks(list(st)) != model['blocks']:
        raise ValueError('the state does not have the layout of the model')
    v = model['V0'].copy()
    for p, (s0, s1) in enumerate(model['blocks']):
        idx, G, D = model['patches'][p]
        Q = rot_matrix(patch_quat(st, s0), np) @ np.linalg.inv(rot_matrix(patch_quat(base, s0), np))
        if transposed:
            Q = Q.T
        f = st[s0 + SCALE_AT] / base[s0 + SCALE_AT]
        dc = st[s0 + HEAD:s1] - base[s0 + HEAD:s1]
        if len(idx):
            X = D + np.tensordot(dc, G, axes=1) if np.any(dc != 0.0) else D
            v[idx] += f * (X @ Q.T) - D
        dt = st[s0 + 5:s0 + 8] - base[s0 + 5:s0 + 8]
        if np.any(dt != 0.0):
            v += model['T'][:, p:p + 1] * ((Q @ dt) if rotate_translation else dt)
    return v.astype(np.float32)


# ------------------------------------------------------------------- Part A: the presets model (preset-mix faces)
PRESET_THR = 1e-4             # patch p shapes vertex v when its weight W[v, p] (patch_weights.npz) is above this
PRESETS_FORM = ('v = c + sum_p Dtr[:, p] t_p + sum_{p: W[v,p] > thr} M(q_p) (sum_j m_pj Z_pj[v] + (s_p - 1) K_p[v]); '
                'M = rot_matrix of the raw quaternion (entries 1-4 of the block: x, y, z, w; not normalised, not transposed), m = the drawing weights of '
                'the patch, Dtr = patch_weights D (cm of mesh per cm of state translation), c, Z, K by least squares')


def short_name(n):
    return str(n).split('/')[-1]


def mix_weights(face, preset_names):
    """[P, J] preset weights of every patch of a preset-mix face: a ladder face (L0-L3: 'patch_weights', one entry per
    group '0', '1+2', ...) or a preset itself ('preset')."""
    import numpy as np
    jidx = {short_name(n): j for j, n in enumerate(preset_names)}
    m = np.zeros((int(face['n_patches']) if 'n_patches' in face else 22, len(preset_names)))
    if 'patch_weights' in face:
        for g, wd in face['patch_weights'].items():
            for p in str(g).split('+'):
                for n, w in wd.items():
                    m[int(p), jidx[short_name(n)]] = float(w)
    elif 'preset' in face:
        m[:, jidx[short_name(face['preset'])]] = 1.0
    else:
        raise ValueError(f"{face.get('id')}: not a preset-mix face (no 'patch_weights' and no 'preset')")
    return m


def mix_state(m, preset_coeffs, blocks):
    """The state of the per-patch weights m [P, J] (identity_spec.rebuild up to float rounding)."""
    v = preset_coeffs[0].copy()
    for p, (s0, s1) in enumerate(blocks):
        v[s0:s1] = m[p] @ preset_coeffs[:, s0:s1]
    return v


def rigid_parts(st, blocks):
    """Per patch: Epic's matrix of the raw quaternion [P, 3, 3] (rot_matrix), scale [P], translation [P, 3]."""
    import numpy as np
    st = np.asarray(st, np.float64)
    R = np.array([rot_matrix(patch_quat(st, s0), np) for s0, s1 in blocks])
    return R, np.array([st[s0 + SCALE_AT] for s0, s1 in blocks]), np.array([st[s0 + TRANS_AT:s0 + TRANS_AT + 3] for s0, s1 in blocks])


def fit_presets(m, R, s, t, V, train, W, Dtr, thr=PRESET_THR, scale_field=True):
    """Least squares on the training faces, one solve per set of vertices with the same active patches (W > thr):
         V[f, v] = c[v] + sum_p Dtr[v, p] t[f, p] + sum_{p active at v} R[f, p] (sum_j m[f, p, j] Z[p, j, v] + (s[f, p] - 1) K[p, v])
    m [F, P, J] drawing weights, R [F, P, 3, 3], s [F, P], t [F, P, 3], V [F, NV, 3] cm, train [F] bool.
    Returns c [NV, 3], pidx [P] (vertex lists), Z [P] ([J, n_p, 3]), K [P] ([n_p, 3])."""
    import numpy as np
    F, P, J = m.shape
    NV = V.shape[1]
    act = W > thr
    u, inv = np.unique(np.packbits(act, axis=1), axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    pidx = [np.where(act[:, p])[0].astype(np.int32) for p in range(P)]
    pos = []
    for p in range(P):
        a = np.full(NV, -1, np.int64)
        a[pidx[p]] = np.arange(len(pidx[p]))
        pos.append(a)
    Z = [np.zeros((J, len(pidx[p]), 3)) for p in range(P)]
    K = [np.zeros((len(pidx[p]), 3)) for p in range(P)]
    c = np.zeros((NV, 3))
    tr3 = np.repeat(np.asarray(train, bool), 3)
    for si in range(len(u)):
        idx = np.where(inv == si)[0]
        ps = np.where(act[idx[0]])[0]
        cols = [np.einsum('fpj,fpab->fapjb', m[:, ps, :], R[:, ps]).reshape(F * 3, len(ps) * J * 3)]
        if scale_field:
            cols.append(np.einsum('fp,fpab->fapb', s[:, ps] - 1.0, R[:, ps]).reshape(F * 3, len(ps) * 3))
        cols.append(np.tile(np.eye(3), (F, 1)))
        A = np.concatenate(cols, axis=1)
        Y = (V[:, idx, :] - np.einsum('vp,fpc->fvc', Dtr[idx], t)).transpose(0, 2, 1).reshape(F * 3, len(idx))
        X = np.linalg.lstsq(A[tr3], Y[tr3], rcond=1e-10)[0]
        for q, p in enumerate(ps):
            Z[p][:, pos[p][idx], :] = X[q * J * 3:(q + 1) * J * 3].reshape(J, 3, len(idx)).transpose(0, 2, 1)
        o = len(ps) * J * 3
        if scale_field:
            for q, p in enumerate(ps):
                K[p][pos[p][idx], :] = X[o + q * 3:o + (q + 1) * 3].T
            o += len(ps) * 3
        c[idx] = X[o:o + 3].T
    return c, pidx, Z, K


def presets_model(c, pidx, Z, K, Dtr, preset_names, preset_coeffs, blocks, meta):
    """The npz content of the presets model (Z and K stored as float32: they are local shapes of a few cm)."""
    import numpy as np
    M = {'kind': np.array('presets'), 'c': c, 'Dtr': np.asarray(Dtr, np.float64), 'preset_names': np.array([str(n) for n in preset_names]),
         'preset_coeffs': np.asarray(preset_coeffs, np.float64), 'blocks': np.asarray(blocks, np.int32), 'meta': json.dumps(meta)}
    for p in range(len(pidx)):
        M[f'pidx{p}'], M[f'Z{p}'], M[f'K{p}'] = pidx[p].astype(np.int32), Z[p].astype(np.float32), K[p].astype(np.float32)
    return M


def rest_from_presets(face, model, check_mix=True):
    """The presets model (Part A); see rest_from_state."""
    import numpy as np
    blocks = model['blocks']
    m = mix_weights(face, model['preset_names'])
    st = np.asarray(face['coeffs'], np.float64)
    if len(st) != model['preset_coeffs'].shape[1] or AS.patch_blocks(list(st)) != blocks or m.shape[0] != len(blocks):
        raise ValueError('the state does not have the layout of the model')
    if check_mix:
        dev = float(np.abs(st - mix_state(m, model['preset_coeffs'], blocks)).max())
        if dev > 1e-7 * max(1.0, float(np.abs(st).max())):
            raise ValueError(f"{face.get('id')}: the coefficients are not the mix of the face's patch weights (largest difference {dev:.3g}); "
                             'the presets model covers preset-mix faces only')
    R, s, t = rigid_parts(st, blocks)
    v = model['c'] + model['Dtr'] @ t
    for p in range(len(blocks)):
        idx = model[f'pidx{p}']
        if len(idx):
            loc = np.tensordot(m[p], model[f'Z{p}'], axes=1) + (s[p] - 1.0) * model[f'K{p}']
            v[idx] += loc @ R[p].T
    return v.astype(np.float32)


# ------------------------------------------------------------------------------------------------ fit, check
def reader(folder):
    import numpy as np

    def read(cid):
        f = os.path.join(folder, cid + '.f32')
        return np.fromfile(f, '<f4').reshape(-1, 3) if os.path.exists(f) and os.path.getsize(f) % 12 == 0 and os.path.getsize(f) else None
    return read


def error_stats(E, mesh_names, mesh_counts):
    """E [faces, vertices] in mm -> per mesh and overall: p50, p95, max."""
    import numpy as np
    offs = np.concatenate([[0], np.cumsum(mesh_counts)]).astype(int)
    out = {}
    for k, n in enumerate(mesh_names):
        e = E[:, offs[k]:offs[k + 1]]
        out[n] = {'p50': round(float(np.percentile(e, 50)), 6), 'p95': round(float(np.percentile(e, 95)), 6), 'max': round(float(e.max()), 6)}
    out['all'] = {'p50': round(float(np.percentile(E, 50)), 6), 'p95': round(float(np.percentile(E, 95)), 6), 'max': round(float(E.max()), 6),
                  'median_of_face_max': round(float(np.median(E.max(axis=1))), 6), 'faces': int(E.shape[0])}
    return out


def load_rest(path):
    import numpy as np
    if path.endswith('.npz'):
        return np.asarray(np.load(path)['V'], np.float64).reshape(-1, 3)
    return np.fromfile(path, '<f4').reshape(-1, 3).astype(np.float64)


def cmd_fit(a):
    import numpy as np
    ix = json.load(open(os.path.join(a.probes, 'probe_index.json')))
    z = np.load(a.weights, allow_pickle=True)
    states = {}
    for x in open(os.path.join(a.probes, 'probes.jsonl')):
        d = json.loads(x)
        states[d['id']] = d['coeffs']
    M = fit_model(ix, reader(os.path.join(a.probes, 'rest')), z['D'], [str(x) for x in z['mesh_names']], [int(x) for x in z['mesh_counts']], states=states)
    save_model(a.out, M)
    meta = json.loads(M['meta'])
    print('@@FACE_MODEL_FIT@@', a.out, f"{os.path.getsize(a.out) / 1e6:.0f} MB;", 'missing probes:', len(meta['missing_probes']), meta['missing_probes'][:6],
          '; vertices reached per patch:', [int(len(M[f'idx{p}'])) for p in range(len(ix['blocks']))])
    return 0


def level_table(E, rows_sel, names, counts):
    """{label: error_stats} for the selections rows_sel = {label: bool mask over faces} (empty selections left out)."""
    return {lab: error_stats(E[sel], names, counts) for lab, sel in rows_sel.items() if sel.any()}


def print_table(title, tab, names):
    print(title, flush=True)
    for lab, s in tab.items():
        h = s[names[0]]
        print(f"  {lab:<24s} {s['all']['faces']:4d} faces: head p50 {h['p50']:.4f} p95 {h['p95']:.4f} max {h['max']:.4f} mm | "
              + ' '.join(f"{n.split('_')[0]} {s[n]['p50']:.4f}/{s[n]['p95']:.4f}/{s[n]['max']:.4f}" for n in names[1:]), flush=True)


def where_worst(E, W, names, counts, thr=PRESET_THR, top=12):
    """Where the error of the faces E [faces, vertices] (mm) sits: by dominant patch (head), by the number of patches at a
    vertex, and the worst vertices with their mesh, local index and active patches."""
    import numpy as np
    offs = np.concatenate([[0], np.cumsum(counts)]).astype(int)
    act = W > thr
    dom, nact = W.argmax(axis=1), act.sum(axis=1)
    head = np.arange(len(W)) < offs[1]
    per_patch = {}
    for p in range(W.shape[1]):
        sel = head & (dom == p)
        if sel.any():
            e = E[:, sel]
            per_patch[int(p)] = {'head_vertices': int(sel.sum()), 'p95': round(float(np.percentile(e, 95)), 5), 'max': round(float(e.max()), 5)}
    by_n = {}
    for n in sorted(set(nact.tolist())):
        e = E[:, nact == n]
        by_n[int(n)] = {'vertices': int((nact == n).sum()), 'p95': round(float(np.percentile(e, 95)), 5), 'max': round(float(e.max()), 5)}
    vmax = E.max(axis=0)
    worst = []
    for v in np.argsort(-vmax)[:top]:
        k = int(np.searchsorted(offs, v, side='right') - 1)
        worst.append({'vertex': int(v), 'mesh': names[k], 'local': int(v - offs[k]), 'max_mm': round(float(vmax[v]), 5),
                      'p95_mm': round(float(np.percentile(E[:, v], 95)), 5), 'patches': [int(p) for p in np.where(act[v])[0]]})
    return {'head_by_dominant_patch': per_patch, 'by_number_of_patches': by_n, 'worst_vertices': worst}


def cmd_fit_presets(a):
    """Part A: fit the presets model on the ladder faces' read-outs, report the held-out faces, save the better variant."""
    import time
    import numpy as np
    t0 = time.time()
    presets = json.load(open(os.path.join(a.lib, 'presets', 'preset_coeffs.json')))
    names, blocks = AS.check_presets(presets)
    PC = np.array([presets[n] for n in names], np.float64)
    z = np.load(a.weights, allow_pickle=True)
    W, Dtr = z['W'].astype(np.float64), z['D'].astype(np.float64)
    mnames, counts = [str(x) for x in z['mesh_names']], [int(x) for x in z['mesh_counts']]
    NV = W.shape[0]
    hold = {lv: int(k) for lv, k in (x.split(':') for x in a.holdout.split(',') if x)}
    ids, levels, ks, faces, V, refused = [], [], [], [], [], []
    for level in a.levels.split(','):
        d = os.path.join(a.lib, 'identities', level)
        for i in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            sf, rf = os.path.join(d, i, 'state.json'), os.path.join(a.lib, 'identities', 'rest', i + '.f32')
            if not (os.path.isfile(sf) and os.path.isfile(rf) and os.path.getsize(rf) == NV * 12):
                continue
            f = json.load(open(sf))
            m = mix_weights(f, names)
            dev = float(np.abs(np.asarray(f['coeffs'], np.float64) - mix_state(m, PC, blocks)).max())
            if dev > 1e-7 * max(1.0, float(np.abs(f['coeffs']).max())):
                refused.append([i, dev])
                continue
            ids.append(i), levels.append(level), ks.append(int(f.get('k', 0))), faces.append(f)
            V.append(np.fromfile(rf, '<f4').reshape(-1, 3))
    V, levels, ks = np.array(V), np.array(levels), np.array(ks)
    F = len(ids)
    test = np.array([lv in hold and k > hold[lv] for lv, k in zip(levels, ks)])
    train = ~test
    m = np.array([mix_weights(f, names) for f in faces])
    rig = [rigid_parts(f['coeffs'], blocks) for f in faces]
    R, s, t = np.array([r[0] for r in rig]), np.array([r[1] for r in rig]), np.array([r[2] for r in rig])
    print(f'faces {F} (train {int(train.sum())}, held out {int(test.sum())}: '
          + ', '.join(f'{lv} {int((test & (levels == lv)).sum())}' for lv in sorted(set(levels))) + f'); not preset mixes: {len(refused)}; {time.time() - t0:.0f} s', flush=True)
    sel = {f'{lv} held out': test & (levels == lv) for lv in ('L2', 'L0', 'L1', 'L3')}
    sel.update({'training faces': train, 'presets (training)': levels == 'PR'})
    out = {'version': VERSION + '_presets', 'lib': a.lib, 'faces': F, 'train': int(train.sum()), 'holdout_rule': hold, 'refused_not_mixes': refused,
           'threshold': a.thr, 'mesh_names': mnames, 'mesh_counts': counts, 'variants': {}}
    best = None
    for sf_on in ([True, False] if a.scale_field == 'both' else [a.scale_field == 'on']):
        c, pidx, Z, K = fit_presets(m, R, s, t, V, train, W, Dtr, a.thr, sf_on)
        tag = 'with scale field K' if sf_on else 'no scale field'
        meta = {'version': VERSION + '_presets', 'form': PRESETS_FORM, 'scale_field': sf_on, 'threshold': a.thr, 'units': 'cm, the axes of the head DNA',
                'mesh_names': mnames, 'mesh_counts': counts, 'vertices': NV, 'patches': len(blocks), 'presets': [short_name(n) for n in names],
                'trained_on': {lv: int((train & (levels == lv)).sum()) for lv in sorted(set(levels))}, 'holdout_rule': hold}
        tmp = a.out + ('.K' if sf_on else '.noK') + '.npz'
        save_model(tmp, presets_model(c, pidx, Z, K, Dtr, names, PC, blocks, meta))
        M = load_model(tmp)
        E = np.zeros((F, NV), np.float32)
        for fi, f in enumerate(faces):
            E[fi] = np.linalg.norm(rest_from_state(f, M).astype(np.float64) - V[fi], axis=1) * 10.0
        tab = level_table(E, sel, mnames, counts)
        print_table(f'presets model, {tag} ({time.time() - t0:.0f} s; p50/p95/max mm per mesh):', tab, mnames)
        out['variants'][tag] = {'table': tab, 'where_worst_held_out': where_worst(E[test], W, mnames, counts, a.thr), 'file': tmp,
                                'MB': round(os.path.getsize(tmp) / 1e6, 1)}
        score = tab['L2 held out']['all']['p95'] if 'L2 held out' in tab else float(np.percentile(E[test], 95))
        if best is None or score < best[0]:
            best = (score, tag, tmp)
    os.replace(best[2], a.out)
    for v in out['variants'].values():
        if os.path.exists(v['file']):
            os.remove(v['file'])
        v['file'] = a.out if v['file'] == best[2] else None
    out['chosen'] = best[1]
    out['seconds'] = round(time.time() - t0, 1)
    table = a.table or (a.out[:-4] if a.out.endswith('.npz') else a.out) + '_table.json'
    json.dump(out, open(table, 'w'), indent=1)
    print('@@FACE_MODEL_PRESETS@@', a.out, f'chosen: {best[1]};', 'table', table, f'{time.time() - t0:.0f} s', flush=True)
    return 0


def cmd_rest(a):
    """Rest meshes without an editor: <out>/<id>.f32 (float32 [33,845, 3], cm, the DNA's axes and vertex order, the same
    file as ue/mh_rest.py writes) for every face of --states (a level folder <id>/state.json, or a text file with lines
    '<id> <state.json>'). Existing files are kept unless --overwrite."""
    import time
    import numpy as np
    t0 = time.time()
    M = load_model(a.model)
    if os.path.isdir(a.states):
        faces = [(i, os.path.join(a.states, i, 'state.json')) for i in sorted(os.listdir(a.states)) if os.path.isfile(os.path.join(a.states, i, 'state.json'))]
    else:
        faces = [tuple(x.split()[:2]) for x in open(a.states) if x.strip() and not x.startswith('#')]
    if a.limit:
        faces = faces[:a.limit]
    os.makedirs(a.out, exist_ok=True)
    made, kept, refused = 0, 0, []
    for cid, sf in faces:
        f = os.path.join(a.out, cid + '.f32')
        if os.path.exists(f) and not a.overwrite:
            kept += 1
            continue
        try:
            V = rest_from_state(json.load(open(sf)), M)
        except ValueError as e:
            refused.append([cid, str(e)[:200]])
            continue
        V.astype('<f4').tofile(f + '.tmp')
        os.replace(f + '.tmp', f)
        made += 1
    dt = time.time() - t0
    print('@@FACE_MODEL_REST@@', json.dumps({'model': a.model, 'faces': len(faces), 'written': made, 'kept': kept, 'refused': len(refused),
                                             'refused_first': refused[:3], 'seconds': round(dt, 1), 's_per_face': round(dt / max(made, 1), 4)}))
    return 1 if refused and not made else 0


def cmd_check(a):
    """Model against read-outs: --faces-file lines '<id> <state.json> <rest .f32 or pack .npz>'."""
    import numpy as np
    M = load_model(a.model)
    names, counts = M['meta']['mesh_names'], M['meta']['mesh_counts']
    faces = [x.split()[:3] for x in open(a.faces_file) if x.strip() and not x.startswith('#')]
    variants = [(t, r) for t in (False, True) for r in (False, True)] if a.variants and M.get('kind') != 'presets' else [(a.transposed, a.rotate_translation)]
    rep = {'model': a.model, 'faces': len(faces), 'results': {}}
    for tr, rt in variants:
        E, bad = [], []
        for cid, sf, rf in faces:
            st = json.load(open(sf))
            V = load_rest(rf)
            E.append(np.linalg.norm(rest_from_state(st, M, tr, rt).astype(np.float64) - V, axis=1) * 10.0)
        E = np.array(E)
        s = error_stats(E, names, counts)
        worst = np.argsort(-E.max(axis=1))[:5]
        s['worst_faces'] = [[faces[i][0], round(float(E[i].max()), 6)] for i in worst]
        vmax = E.max(axis=0)
        s['worst_vertices'] = [[int(v), round(float(vmax[v]), 6)] for v in np.argsort(-vmax)[:8]]
        key = ('transposed ' if tr else '') + ('translation rotated' if rt else 'translation as is')
        rep['results'][key.strip()] = s
        h = s[names[0]]
        print(f"{a.label or os.path.basename(a.faces_file)} [{key.strip()}] {len(faces)} faces: head p50 {h['p50']:.5f} p95 {h['p95']:.5f} max {h['max']:.5f} mm | "
              + ' '.join(f"{n.split('_')[0]} {s[n]['p95']:.5f}/{s[n]['max']:.5f}" for n in names[1:]) + f" | worst faces {s['worst_faces'][:3]}", flush=True)
    if a.out:
        json.dump(rep, open(a.out, 'w'), indent=1)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog='face_model.py')
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('probe-states')
    p.add_argument('--presets', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--seed', type=int, default=SEED)
    p = sub.add_parser('fit')
    p.add_argument('--probes', required=True, help='the probe folder: probe_index.json and rest/<id>.f32')
    p.add_argument('--weights', required=True, help='patch_weights.npz (its D: cm per cm of translation of each patch)')
    p.add_argument('--out', required=True)
    p = sub.add_parser('fit-presets', help='Part A: the presets model of preset-mix faces from the ladder read-outs')
    p.add_argument('--lib', required=True, help='the library: presets/preset_coeffs.json, identities/<level>/<id>/state.json, identities/rest/<id>.f32')
    p.add_argument('--weights', required=True, help='patch_weights.npz (W picks the patches of a vertex, D is the translation field)')
    p.add_argument('--out', required=True, help='<lib>/face_model_presets.npz')
    p.add_argument('--table', default='', help='held-out table JSON (default: next to --out)')
    p.add_argument('--levels', default='L0,L1,L2,L3,PR')
    p.add_argument('--holdout', default='L2:400,L0:180,L1:180,L3:180', help='level:k -> faces of that level with k above it are held out')
    p.add_argument('--thr', type=float, default=PRESET_THR)
    p.add_argument('--scale-field', choices=('on', 'off', 'both'), default='off', help='K: redundant on preset mixes (the mix of the scales)')
    p = sub.add_parser('rest', help='rest meshes of faces without an editor (<out>/<id>.f32)')
    p.add_argument('--model', required=True, help='face_model_presets.npz (preset-mix faces) or face_model.npz')
    p.add_argument('--states', required=True, help='a level folder (<id>/state.json) or a file of lines "<id> <state.json>"')
    p.add_argument('--out', required=True)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--overwrite', action='store_true')
    p = sub.add_parser('check')
    p.add_argument('--model', required=True)
    p.add_argument('--faces-file', required=True)
    p.add_argument('--out', default='')
    p.add_argument('--label', default='')
    p.add_argument('--variants', action='store_true', help='try the four conventions (rotation transposed, translation rotated)')
    p.add_argument('--transposed', action='store_true')
    p.add_argument('--rotate-translation', action='store_true')
    a = ap.parse_args(argv)
    return {'probe-states': cmd_probe_states, 'fit': cmd_fit, 'fit-presets': cmd_fit_presets, 'rest': cmd_rest, 'check': cmd_check}[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
