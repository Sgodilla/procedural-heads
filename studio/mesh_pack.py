"""Packs the MetaHuman LOD0 meshes (split at UV seams) and the 51 ARKit blendshapes into binary buffers for the
studio's Three.js viewer.

Parts:
  - head (m0), teeth (m1), eyeL (m3), eyeR (m4), eyeShell (m5: cornea gloss and lid contact shadow),
    eyelashes (m6: each vertex follows its nearest head eyelid vertex, so the lashes move with a blink)
"""
import json
import os
import struct
import numpy as np

MH_LIB = '/data/chargen_data/metahuman/lib_2026-11-10/mh_lib'
TOPO_NPZ = os.path.join(MH_LIB, 'identities', 'topology_lod0.npz')
FACE_MODEL_NPZ = os.path.join(MH_LIB, 'face_model.npz')
STUDIO_DIR = os.path.dirname(os.path.abspath(__file__))
ARKIT_NPZ = os.path.join(os.environ.get('CHARGEN_STUDIO_DEMO', '/data/chargen_data/studio_demo'), 'arkit50_deltas.npz')  # not shipped

MESH_COUNTS = [24049, 4246, 660, 770, 770, 552, 2144, 268, 386]
MESH_OFFS = np.concatenate([[0], np.cumsum(MESH_COUNTS)]).astype(np.int64)
# The 6 MetaHuman sub-meshes the viewer draws
RENDER_PARTS = [('head', 0), ('teeth', 1), ('eyeL', 3), ('eyeR', 4), ('eyeShell', 5), ('eyelashes', 6)]


def build_uv_split_part(fs, fv, cuv, global_offset):
    uv_q = np.round(cuv * 10000.0).astype(np.int64)
    key_to_new = {}
    orig_v = []
    uvs = []
    corner_to_new = np.empty(len(fv), dtype=np.uint32)
    for c in range(len(fv)):
        vi = int(fv[c])
        k = (vi, int(uv_q[c, 0]), int(uv_q[c, 1]))
        ni = key_to_new.get(k)
        if ni is None:
            ni = len(orig_v)
            key_to_new[k] = ni
            orig_v.append(vi)
            uvs.append((float(cuv[c, 0]), float(cuv[c, 1])))
        corner_to_new[c] = ni

    tris = []
    o = 0
    for n in fs:
        n = int(n)
        c0 = int(corner_to_new[o])
        for k in range(1, n - 1):
            tris.append((c0, int(corner_to_new[o + k]), int(corner_to_new[o + k + 1])))
        o += n

    return {
        'orig_local': np.array(orig_v, dtype=np.int32),
        'orig_global': np.array(orig_v, dtype=np.int32) + int(global_offset),
        'uvs': np.array(uvs, dtype=np.float32),
        'tris': np.array(tris, dtype=np.uint32),
    }


def load_or_build_topology(cache_path=None):
    if cache_path is None:
        cache_path = os.path.join(STUDIO_DIR, 'cache', 'topo_uv_split_v2.npz')
    if os.path.isfile(cache_path):
        z = np.load(cache_path, allow_pickle=False)
        return {k: z[k] for k in z.files}
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    z = np.load(TOPO_NPZ, allow_pickle=False)
    fm = np.load(FACE_MODEL_NPZ, allow_pickle=False)
    V0 = fm['V0']
    from scipy.spatial import cKDTree
    head_tree = cKDTree(V0[:24049])

    out = {}
    for name, k in RENDER_PARTS:
        p = build_uv_split_part(z[f'm{k}_face_sizes'], z[f'm{k}_face_verts'], z[f'm{k}_corner_uv'], MESH_OFFS[k])
        for sk, sv in p.items():
            out[f'{name}_{sk}'] = sv
        # Bind eyelashes and eyeShell vertices to the nearest head_lod0 eyelid vertex, so ARKit blink/squint moves them
        if name in ('eyelashes', 'eyeShell'):
            pts_part = V0[p['orig_global']]
            _, nn = head_tree.query(pts_part)
            out[f'{name}_head_nn'] = nn.astype(np.int32)

    # Map original head vertex 0..24048 -> first split head vertex index (binds the eyebrow strands to the skin)
    head_orig_to_split = np.zeros(24049, dtype=np.int32)
    h_ol = out['head_orig_local']
    for si in range(len(h_ol) - 1, -1, -1):
        head_orig_to_split[int(h_ol[si])] = si
    out['head_orig_to_split'] = head_orig_to_split

    np.savez_compressed(cache_path, **out)
    return out


def dna_cm_to_threejs_m(V_cm, center_cm=None):
    if center_cm is None:
        center_cm = np.array([0.0, 158.0, 3.0], dtype=np.float32)
    return ((V_cm.astype(np.float32) - center_cm[None, :]) * 0.01).astype(np.float32)


def pack_topology_binary(topo):
    meta = {'parts': {}}
    blobs = []
    offset = 0
    for name, _ in RENDER_PARTS:
        uvs = np.ascontiguousarray(topo[f'{name}_uvs'], '<f4')
        tris = np.ascontiguousarray(topo[f'{name}_tris'], '<u4')
        meta['parts'][name] = {
            'n_verts': int(len(uvs)),
            'n_tris': int(len(tris)),
            'uv_off': offset, 'uv_len': uvs.nbytes,
            'tri_off': offset + uvs.nbytes, 'tri_len': tris.nbytes,
        }
        blobs.append(uvs.tobytes())
        blobs.append(tris.tobytes())
        offset += uvs.nbytes + tris.nbytes
    # Append head_orig_to_split [24049] int32: the viewer moves the brow strands with the head vertices
    hmap = np.ascontiguousarray(topo['head_orig_to_split'], '<i4')
    meta['head_orig_to_split_off'] = offset
    meta['head_orig_to_split_len'] = hmap.nbytes
    blobs.append(hmap.tobytes())
    hdr = json.dumps(meta).encode('utf-8')
    pad = (-len(hdr)) % 4
    return struct.pack('<I', len(hdr) + pad) + hdr + (b' ' * pad) + b''.join(blobs)


def pack_head_positions_binary(rest_cm, topo):
    ctr = rest_cm[:24049].mean(axis=0).astype(np.float32)
    V_m = dna_cm_to_threejs_m(rest_cm, ctr)
    meta = {'parts': {}, 'center_cm': [round(float(x), 3) for x in ctr]}
    blobs = []
    offset = 0
    for name, _ in RENDER_PARTS:
        idx = topo[f'{name}_orig_global']
        pos = np.ascontiguousarray(V_m[idx], '<f4')
        meta['parts'][name] = {'n_verts': int(len(pos)), 'off': offset, 'len': pos.nbytes}
        blobs.append(pos.tobytes())
        offset += pos.nbytes
    hdr = json.dumps(meta).encode('utf-8')
    pad = (-len(hdr)) % 4
    return struct.pack('<I', len(hdr) + pad) + hdr + (b' ' * pad) + b''.join(blobs)


def blender_delta_to_threejs(d_bl):
    out = np.empty_like(d_bl, dtype=np.float32)
    out[..., 0] = d_bl[..., 0]
    out[..., 1] = d_bl[..., 2]
    out[..., 2] = -d_bl[..., 1]
    return out


def pack_arkit_binary(topo, arkit_npz=ARKIT_NPZ):
    if not os.path.isfile(arkit_npz):
        return None
    z = np.load(arkit_npz, allow_pickle=False)
    names = [str(x) for x in z['names']]
    SCALE = 1e-5
    d_head_3 = blender_delta_to_threejs(z['deltas_head'].astype(np.float32))
    direct_map = {
        'head': d_head_3,
        'teeth': blender_delta_to_threejs(z['deltas_teeth'].astype(np.float32)),
        'eyeL': blender_delta_to_threejs(z['deltas_eyeL'].astype(np.float32)),
        'eyeR': blender_delta_to_threejs(z['deltas_eyeR'].astype(np.float32)),
    }
    meta = {'names': names, 'scale_m': SCALE, 'parts': {}}
    blobs = []
    offset = 0
    for name, _ in RENDER_PARTS:
        if name in direct_map:
            idx = topo[f'{name}_orig_local']
            d_split = direct_map[name][:, idx, :]
        else:
            # eyelashes and eyeShell take the deltas of their nearest head_lod0 eyelid vertex
            nn = topo[f'{name}_head_nn']
            d_split = d_head_3[:, nn, :]
        q = np.clip(np.round(d_split / SCALE), -32767, 32767).astype('<i2')
        q = np.ascontiguousarray(q)
        meta['parts'][name] = {'n_bs': len(names), 'n_verts': int(d_split.shape[1]), 'off': offset, 'len': q.nbytes}
        blobs.append(q.tobytes())
        offset += q.nbytes
    hdr = json.dumps(meta).encode('utf-8')
    pad = (-len(hdr)) % 4
    return struct.pack('<I', len(hdr) + pad) + hdr + (b' ' * pad) + b''.join(blobs)
