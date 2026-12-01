"""P16 inputs: faces, rests, topology, styles, trace arguments and the R3 perturbation (PREREG P16 draft 2, section 2.2).
chargen P16; numpy and the standard library only, so the Blender driver and plain Python share it.

MetaHuman arrays are read from D: and stay in memory; nothing here writes. No label value is read.

  python3 -I scene_server/tests/p16_inputs.py        self-check: draws, counts, frames (numbers only)
"""
import json
import os
import re
import zlib

import numpy as np

MESHES = ('head_lod0_mesh', 'teeth_lod0_mesh', 'saliva_lod0_mesh', 'eyeLeft_lod0_mesh', 'eyeRight_lod0_mesh',
          'eyeshell_lod0_mesh', 'eyelashes_lod0_mesh', 'eyeEdge_lod0_mesh', 'cartilage_lod0_mesh')
MESH_COUNTS = (24049, 4246, 660, 770, 770, 552, 2144, 268, 386)          # worker.MESH_COUNTS order (checked below)
HEAD, LASH = MESHES[0], MESHES[6]

D = '/data/chargen_data'
MH01_DUMP = f'{D}/metahuman/work/mh01/head_dump.npz'
STORE = f'{D}/metahuman/hair2_work/store'
GATE = f'{D}/agent_tmp/wp1/box/gate'
V21 = f'{D}/metahuman/lib_2026-11-12_v21/s075'
OUT = f'{D}/agent_tmp/p16_groom'

F5 = {'p001': 'L2_0887', 'p021': 'L2_0528', 'p108': 'L2_0835', 'p112': 'L2_0078', 'p163': 'L2_0306'}
TEMPLATE_ID = 'L2_1048'
HELD = ('L2_0865',)
B10 = ('afro_4b', 'curly_3b_long', 'curly_3c_medium', 'curly_3c_short', 'fade_4c', 'puff_4a', 'short_4a', 'twa_4c',
       'braids', 'twists')
DL2 = ('mid_wavy', 'short_wavy_b')
D6_SEED, DEV_SEED = 16016, 16017
D6_HAIRLINE = {'front_mm': 6.0, 'temple_mm': 4.0}
LASH_LENGTHS = (0.7, 1.0, 1.4)
MASCARA_CASE = {'thickness': 1.2, 'length': 1.4, 'darken': 0.7}      # PREREG P16 section 2.3: F5, mh01, the dev pair
DELTA = 1.0e-6


# ------------------------------------------------------------------------------------------------ faces
def l2_pool():
    """The registered pool: the L2 ids of s075/identities/L2, sorted, minus the held-back face, F5's ids and the M0
    template's id."""
    ids = sorted(d for d in os.listdir(os.path.join(V21, 'identities', 'L2')) if re.fullmatch(r'L2_\d{4}', d))
    drop = set(HELD) | set(F5.values()) | {TEMPLATE_ID}
    return [i for i in ids if i not in drop]


def d6_ids():
    pool = l2_pool()
    return sorted(pool[i] for i in np.random.default_rng(D6_SEED).choice(len(pool), 6, replace=False))


def dev_ids():
    d6 = set(d6_ids())
    pool = [i for i in l2_pool() if i not in d6]
    return sorted(pool[i] for i in np.random.default_rng(DEV_SEED).choice(len(pool), 2, replace=False))


def split_rest(flat):
    """A worker-layout rest (33,845, 3) -> {mesh: (n, 3) float32}, in MESH_COUNTS order."""
    flat = np.asarray(flat, np.float32).reshape(-1, 3)
    if len(flat) != sum_ints(MESH_COUNTS):
        raise ValueError(f'a rest of {len(flat)} vertices is not the 9-mesh layout')
    out, s = {}, 0
    for name, n in zip(MESHES, MESH_COUNTS):
        out[name] = flat[s:s + n]
        s += n
    return out


def sum_ints(xs):
    t = 0
    for x in xs:
        t += int(x)
    return t


def join_rest(meshes):
    return np.concatenate([np.asarray(meshes[n], np.float32).reshape(-1, 3) for n in MESHES])


def rest(face, path='A'):
    """{mesh: float32 (n, 3)} world rest of a face: F5 ('p001', ...) from M0's saved import arrays (path 'A' or 'B'),
    a v2.1 library id ('L2_0228', ...) from s075/identities/rest/<id>.f32, or 'mh01' from the dump."""
    if face in F5:
        with np.load(os.path.join(GATE, face, f'{path}_geom.npz'), allow_pickle=False) as z:
            out = {}
            for n in MESHES:
                a = np.asarray(z[f'import_{n}'], np.float64)
                b = a.astype(np.float32)
                if not np.array_equal(b.astype(np.float64), a):
                    raise ValueError(f'{face} {path} {n}: the saved import array is not float32-exact')
                out[n] = b
        return out
    if face == 'mh01':
        with np.load(MH01_DUMP, allow_pickle=False) as z:
            return {n: np.asarray(z[f'{n}__V'], np.float32) for n in MESHES}
    p = os.path.join(V21, 'identities', 'rest', face + '.f32')
    return split_rest(to_blender(np.fromfile(p, '<f4').reshape(-1, 3)))


def to_blender(V_cm):
    """scene_server/worker.py to_blender, the same float32 arithmetic: DNA axes (x, y up, z front) in cm -> Blender
    (x, -z, y) in metres. The library rest is in DNA cm; the worker writes this into the template's meshes, whose
    matrix_world is the identity (M0 exit 4), so it is the world rest the stable builders read."""
    out = np.empty_like(V_cm, dtype=np.float32)
    out[:, 0], out[:, 1], out[:, 2] = V_cm[:, 0] * 0.01, -V_cm[:, 2] * 0.01, V_cm[:, 1] * 0.01
    return out


def topology():
    """{mesh: {'vi', 'ls', 'lt', 'uv' (loops, 2) or None}} from the mh01 dump (the same for every MetaHuman)."""
    out = {}
    with np.load(MH01_DUMP, allow_pickle=False) as z:
        for n in MESHES:
            uvk = [k for k in z.files if k.startswith(n + '__uv_')]
            out[n] = {'vi': np.asarray(z[f'{n}__vi'], np.int32), 'ls': np.asarray(z[f'{n}__ls'], np.int32),
                      'lt': np.asarray(z[f'{n}__lt'], np.int32),
                      'uv': {k.split('__uv_', 1)[1]: np.asarray(z[k], np.float32).reshape(-1, 2) for k in sorted(uvk)}}
    return out


def head_faces(topo):
    """(F (nf, 4) int64, UVF (nf, 4, 2) float64) of head_lod0_mesh, as mh_topology.Topology.from_object reads them."""
    t = topo[HEAD]
    if not (t['lt'] == 4).all():
        raise ValueError('head_lod0_mesh has faces that are not quads')
    nf = len(t['lt'])
    return t['vi'].reshape(nf, 4).astype(np.int64), t['uv']['DiffuseUV'].reshape(nf, 4, 2).astype(np.float64)


def ref_head():
    """(V_ref float32 as stored, meta dict) of the store's reference head (mh01)."""
    with np.load(os.path.join(STORE, 'ref_head.npz'), allow_pickle=False) as z:
        return z['V'], json.loads(str(z['meta']))


# ------------------------------------------------------------------------------------------------ cases
def trace_calls(face):
    """{tool: args} of the groom calls in F5's A trace (M0's A.json): hair.place, lashes.apply, the mascara block of
    makeup.apply (None when absent)."""
    with open(os.path.join(GATE, face, 'A.json')) as f:
        rec = json.load(f)
    out = {'hair.place': None, 'lashes.apply': None, 'mascara': None}
    for c in rec['calls']:
        if c['tool'] in ('hair.place', 'lashes.apply'):
            out[c['tool']] = json.loads(json.dumps(c['args']))
        elif c['tool'] == 'makeup.apply':
            out['mascara'] = json.loads(json.dumps((c['args'].get('products') or {}).get('mascara')))
    return out


def venue():
    """A1.1's venue part, from P16_VENUE: None when unset (every case: dev runs and tests), 'box' (every case but the
    DiffLocks ones: the rented box) or 'dl' (the DiffLocks cases only: the laptop part). Anything else is refused."""
    v = os.environ.get('P16_VENUE') or None
    if v not in (None, 'box', 'dl'):
        raise ValueError(f'P16_VENUE={v!r}: box, dl or unset')
    return v


def in_venue(case_id, v='env'):
    """True when the case belongs to venue part v ('env': P16_VENUE; None: every case)."""
    v = venue() if v == 'env' else v
    return v is None or is_difflocks_case(case_id) == (v == 'dl')


def hair_cases(face, v='env'):
    """hair_cases_all(face) in venue part v (A1.1)."""
    return [c for c in hair_cases_all(face) if in_venue(c[0], v)]


def hair_cases_all(face):
    """The R1 / R3 hair cases of one face: [(case id, hair.place args)]. F5: B10 with the trace arguments and the style
    swapped, then the trace itself when its style is DL2. v2.1 faces: B10 at the style defaults, hairline front_mm 6.0
    and temple_mm 4.0, seed 0."""
    out = []
    if face in F5:
        tr = trace_calls(face)['hair.place']
        for s in B10:
            out.append((f'{face}/{s}', dict(tr, style=s)))
        if tr['style'] in DL2:
            out.append((f'{face}/trace_{tr["style"]}', dict(tr)))
    else:
        for s in B10:
            out.append((f'{face}/{s}', {'style': s, 'hairline': dict(D6_HAIRLINE), 'seed': 0}))
    return out


def lash_cases(face, v='env'):
    """lash_cases_all(face) in venue part v (A1.1): every lash case is on the box."""
    return [c for c in lash_cases_all(face) if in_venue(c[0], v)]


def lash_cases_all(face):
    """[(case id, length L, mascara params or None)]: L in LASH_LENGTHS through lashes.apply; F5's trace lengths
    (lashes.apply's length, and mascara's with the trace's mascara block); and on F5, mh01 and the dev pair one mascara
    case, MASCARA_CASE (PREREG P16 section 2.3)."""
    out = [(f'{face}/L{L:g}', float(L), None) for L in LASH_LENGTHS]
    if face in F5:
        tr = trace_calls(face)
        L1 = float(((tr['lashes.apply'] or {}).get('params') or {}).get('length', 1.0))
        if abs(L1 - 1.0) > 1e-6:
            out.append((f'{face}/trace_lashes_{L1:g}', L1, None))
        m = tr['mascara']
        if m and abs(float(m.get('length', 1.0)) - 1.0) > 1e-6:
            out.append((f'{face}/trace_mascara_{float(m["length"]):g}', float(m['length']), dict(m)))
    if face in F5 or face == 'mh01' or face in dev_ids():
        out.append((f'{face}/mascara_{MASCARA_CASE["length"]:g}', float(MASCARA_CASE['length']), dict(MASCARA_CASE)))
    return out


def r3_lash_cases(face, v='env'):
    """R3's and R5's lash cases (PREREG 3e1 section 2.3: 38 base on F5 and D6, L in LASH_LENGTHS plus F5's trace
    lengths, p021's through mascara): lash_cases without the golden's extra MASCARA_CASE on F5. mh01 and the dev pair
    keep it (the rehearsal's one mascara case at 1.4, section 2.5)."""
    out = lash_cases(face, v)
    if face in F5:
        out = [c for c in out if not c[0].split('/')[-1].startswith('mascara_')]
    return out


def r4_cases(face, v='env'):
    """R4 on an F5 face (PREREG 3e1 section 2.3: the traces, hair and lashes, 10 builds on F5): the hair case equal to
    the trace's own hair.place arguments (DL2 in memory, or p163's B10 style) and the trace's lash case. Checked on
    every case, then returned in venue part v (A1.1)."""
    tr = trace_calls(face)['hair.place']
    hair = [c for c in hair_cases_all(face) if c[1] == dict(tr)]
    lash = [c for c in lash_cases_all(face) if c[0].split('/')[-1].startswith(('trace_lashes_', 'trace_mascara_'))]
    if len(hair) != 1 or len(lash) != 1:
        raise RuntimeError(f'R4 needs one hair trace and one lash trace on {face}: {[c[0] for c in hair + lash]}')
    return [c for c in hair if in_venue(c[0], v)], [c for c in lash if in_venue(c[0], v)]


def mascara_call(masc):
    """makeup.apply's arguments for a mascara case (PREREG P16 section 2.3): p021's trace look and mask_res, with the
    mascara product only (the trace's other products write skin-material layers the test heads cannot take, and never
    touch the lash mesh)."""
    tr = trace_makeup('p021')
    return {'look': tr['look'], 'products': {'mascara': dict(masc)}, 'mask_res': tr.get('mask_res', 2048)}


def trace_makeup(face):
    """The makeup.apply arguments of an F5 trace (M0's A.json), or None."""
    with open(os.path.join(GATE, face, 'A.json')) as f:
        rec = json.load(f)
    for c in rec['calls']:
        if c['tool'] == 'makeup.apply':
            return json.loads(json.dumps(c['args']))
    return None


def dl16_styles():
    """DL16 (ruled 21:4x): styles2.json's DiffLocks styles other than DL2, sorted (16). Report only, mh01 alone."""
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'mh_hair2',
                           'styles2.json')) as f:
        st = json.load(f)['styles']
    return sorted(k for k, v in st.items() if ((v.get('params') or {}).get('source') or {}).get('kind') == 'difflocks'
                  and k not in DL2)


def dl16_cases(face, v='env'):
    """DL16's cases on mh01: each style at D6's arguments (style defaults, hairline front_mm 6.0, temple_mm 4.0), seed 0."""
    if face != 'mh01':
        raise ValueError('DL16 runs on mh01 alone (PREREG P16 section 2.3)')
    return [c for c in ((f'{face}/dl16_{s}', {'style': s, 'hairline': dict(D6_HAIRLINE), 'seed': 0}) for s in dl16_styles())
            if in_venue(c[0], v)]


def is_difflocks_case(case_id):
    last = case_id.split('/')[-1]
    return last.startswith('dl16_') or any(s in last for s in DL2)


# ------------------------------------------------------------------------------------------------ perturbation
def vertex_normals(V, faces_vi, ls, lt):
    """Area-weighted vertex normals of a polygon mesh (fan triangles from each face's first loop), float64."""
    V = np.asarray(V, np.float64)
    N = np.zeros_like(V)
    vi = np.asarray(faces_vi, np.int64)
    for k in range(1, int(np.max(lt)) - 1):
        m = lt > k + 1
        a, b, c = vi[ls[m]], vi[ls[m] + k], vi[ls[m] + k + 1]
        fn = np.cross(V[b] - V[a], V[c] - V[a])
        for idx in (a, b, c):
            np.add.at(N, idx, fn)
    L = np.linalg.norm(N, axis=1, keepdims=True)
    return np.divide(N, L, out=np.zeros_like(N), where=L > 0)


def perturb(meshes, k, topo, delta=DELTA):
    """R3's perturbation k of every mesh (PREREG 2.3): float64 on the float32 rest, then one cast to float32.
    k = 0: delta along the area-weighted vertex normal; k = 1-3: delta along u/|u|, u =
    default_rng([16016, k, m]).standard_normal((n, 3)), m = the mesh's index in MESH_COUNTS order."""
    out = {}
    for m, name in enumerate(MESHES):
        V = np.asarray(meshes[name], np.float32).astype(np.float64)
        if k == 0:
            t = topo[name]
            d = vertex_normals(V, t['vi'], t['ls'].astype(np.int64), t['lt'].astype(np.int64))
        else:
            u = np.random.default_rng([16016, int(k), m]).standard_normal((len(V), 3))
            d = u / np.linalg.norm(u, axis=1, keepdims=True)
        out[name] = (V + delta * d).astype(np.float32)
    return out


def digest(a):
    """sha256-free short content id for logs (crc32 of dtype, shape and bytes); results use digest.array_digest."""
    a = np.ascontiguousarray(a)
    return f'{zlib.crc32(f"{a.dtype.str}|{a.shape}|".encode() + a.tobytes()) & 0xFFFFFFFF:08x}'


if __name__ == '__main__':
    import sys
    rep = {'d6': d6_ids(), 'dev': dev_ids(), 'pool': len(l2_pool())}
    topo = topology()
    rep['topology_counts'] = {n: int(topo[n]['vi'].max()) + 1 for n in MESHES}
    ok = all(rep['topology_counts'][n] == c for n, c in zip(MESHES, MESH_COUNTS))
    for face in ['mh01', 'p001', 'p163'] + rep['dev']:
        r = rest(face)
        ok &= all(len(r[n]) == c for n, c in zip(MESHES, MESH_COUNTS))
        h = r[HEAD].astype(np.float64)
        rep[face] = {'head_z_mm': [round(1e3 * float(h[:, 2].min()), 1), round(1e3 * float(h[:, 2].max()), 1)],
                     'head_y_mm': [round(1e3 * float(h[:, 1].min()), 1), round(1e3 * float(h[:, 1].max()), 1)]}
    V_ref, meta = ref_head()
    d = rest('mh01')[HEAD].astype(np.float64) - np.asarray(V_ref, np.float64)
    rep['ref_head'] = {'shape': list(V_ref.shape), 'dtype': str(V_ref.dtype), 'max_abs_diff_vs_mh01_dump_m': float(np.abs(d).max()),
                       'meta_keys': sorted(meta)}
    rep['cases'] = {f: [len(hair_cases(f)), len(lash_cases(f))] for f in list(F5) + rep['d6']}
    print(json.dumps(rep, indent=1))
    sys.exit(0 if ok else 2)
