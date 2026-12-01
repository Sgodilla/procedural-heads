"""Packs strand hair and eyebrow strands for the studio's Three.js viewer (pure NumPy, no Blender).

Hair: a library groom placed on the head ('obama_fade' is the library fade_4c groom with a hairline, length and grey
share set by hand for the Obama demo head). Brows: mh_brows.grow strands, each bound to its nearest head vertex so
the brows move with the 51 ARKit expressions in the viewer.
Viewer only: the Blender renders that the docs score (studio/likeness/lk_render.py) do not use this file.
"""
import json
import os
import struct
import sys
import numpy as np

CHARGEN = os.path.expandvars('${CHARGEN_REPO}')
SS = os.path.join(CHARGEN, 'scene_server')
for p in (SS, os.path.join(CHARGEN, 'mh_hair'), os.path.join(CHARGEN, 'mh_hair2')):
    if p not in sys.path:
        sys.path.insert(0, p)

MH_LIB = '/data/chargen_data/metahuman/lib_2026-11-10/mh_lib'
TOPO_NPZ = os.path.join(MH_LIB, 'identities', 'topology_lod0.npz')
HAIR_STORE = '/data/chargen_data/metahuman/hair2_work/store'
STYLES_JSON = os.path.join(CHARGEN, 'mh_hair2', 'styles2.json')

_CACHE = {}


def get_mt_topology():
    """Build hairlib/mh_topology Topology directly from topology_lod0.npz (pure numpy, no Blender)."""
    if 'topo' in _CACHE:
        return _CACHE['topo']
    import mh_topology as mt
    z = np.load(TOPO_NPZ, allow_pickle=False)
    fs = z['m0_face_sizes']
    assert (fs == 4).all(), 'head_lod0_mesh must be quads'
    F = z['m0_face_verts'].reshape(-1, 4).astype(np.int64)
    UVF = z['m0_corner_uv'].reshape(-1, 4, 2).astype(np.float64)
    topo = mt.Topology(F, UVF, n_verts=24049)
    _CACHE['topo'] = topo
    return topo


def get_hairlib():
    if 'H' in _CACHE:
        return _CACHE['H']
    import importlib, importlib.util, types
    spec = importlib.util.spec_from_file_location('scene_server_hairlib_loader', os.path.join(SS, 'hairlib', 'loader.py'))
    ld = importlib.util.module_from_spec(spec)
    sys.modules['scene_server_hairlib_loader'] = ld
    spec.loader.exec_module(ld)
    ld.load()
    H = types.SimpleNamespace(**{n: importlib.import_module('scene_server.hairlib.' + n)
                                 for n in ('catalogue', 'hair', 'topology', 'pigment', 'place')})
    _CACHE['H'] = H
    return H


def dna_to_blender_m(rest_cm):
    """DNA cm (+X left, +Y up, +Z front) -> Blender world metres (+X left, -Z back->+Y, +Y up->+Z)."""
    V = rest_cm[:24049].astype(np.float64)
    return np.stack([V[:, 0], -V[:, 2], V[:, 1]], axis=1) * 0.01


def blender_m_to_threejs_m(P_bl, ctr_cm):
    """Blender world metres -> centered Three.js metres matching mesh_pack.py."""
    ctr_m = ctr_cm.astype(np.float32) * 0.01
    out = np.empty(P_bl.shape, dtype=np.float32)
    out[..., 0] = P_bl[..., 0] - ctr_m[0]
    out[..., 1] = P_bl[..., 2] - ctr_m[1]
    out[..., 2] = -P_bl[..., 1] - ctr_m[2]
    return out


# Eyebrow settings set by hand for the Obama demo head. The viewer grows these brows on every head it shows.
OBAMA_BROW_PARAMS = {
    'seed': 7,
    'density_cm2': 220.0,
    'thickness_mm': [8.8, 8.0, 4.0],
    'length_mm': [6.0, 9.8],
    'head_length': 0.80,
    'tail_length': 0.72,
    'shape': {
        'row_blend': -0.08,
        'row_blend_tail': 0.08,
        'start': 0.28,
        'end': 4.30,
        'raise_mm': -0.4,
        'arch_mm': 1.1,
        'tail_drop_mm': 1.0,
        'points': 33,
    },
    'edge_soft': 0.56,
    'edge_soft_lower': 0.30,
    'head_fade': 0.18,
    'angle_deg': {'head': 72.0, 'lower': 28.0, 'upper': -22.0, 'tail': -10.0},
    'lift_deg': 12.0,
    'lay_down': 0.55,
    'points': 5,
    'root_um': 40.0,
    'tip_um': 10.0,
    'stray': {'share': 0.04, 'spread_mm': 1.4},
    'skin_tint': {'strength': 0.32, 'radius_mm': 2.2, 'full': 18, 'spec_cut': 0.55},
    'colour': {'melanin': 0.99, 'redness': 0.08, 'grey_frac': 0.04},
}


def pack_groom_binary(rest_cm, style='obama_fade', grey_frac=0.26, hair_rgb=(0.06, 0.055, 0.052)):
    """Grow and pack strand hair and skin-bound eyebrow strands for Three.js LineSegments.

    Binary layout: [u32 hdr_len][hdr_json][pad4][hair_segs_pos f32][hair_segs_col u8][brow_segs_pos f32][brow_anchor_vert i32]
    - hair_segs_pos: [N_hair_segs * 2, 3] float32 Three.js metres
    - hair_segs_col: [N_hair_segs * 2, 3] uint8 RGB (dark or grey, per strand)
    - brow_segs_pos: [N_brow_segs * 2, 3] float32 Three.js metres (neutral offsets)
    - brow_anchor_vert: [N_brow_segs * 2] int32 (nearest original head vertex 0..24048: the strand moves with it)
    """
    import mh_brows
    import mh_topology as mt
    from scipy.spatial import cKDTree

    ctr_cm = rest_cm[:24049].mean(axis=0).astype(np.float32)
    V_bl = dna_to_blender_m(rest_cm)
    topo = get_mt_topology()

    # 1. Grow the eyebrow strands
    P_b, _rad_b, _meta_b, _rec_b = mh_brows.grow(topo, V_bl, OBAMA_BROW_PARAMS)
    # P_b: [S, K, 3] -> convert to line segments [S*(K-1), 2, 3]
    P_b3 = blender_m_to_threejs_m(P_b, ctr_cm)
    S_b, K_b, _ = P_b3.shape
    b_segs = np.stack([P_b3[:, :-1, :], P_b3[:, 1:, :]], axis=2).reshape(-1, 3).astype('<f4')
    # Bind each brow strand's root to nearest original head_lod0 vertex (it moves with browInnerUp/Down)
    V_head_3 = blender_m_to_threejs_m(V_bl, ctr_cm)
    tree = cKDTree(V_head_3)
    _, root_vi = tree.query(P_b3[:, 0, :])  # [S_b]
    b_anchor = np.repeat(root_vi.astype('<i4'), (K_b - 1) * 2)

    # 2. Place the strand hair and a feathered hair-cap mesh under it (unless style == 'none')
    h_segs = np.zeros((0, 3), dtype='<f4')
    h_cols = np.zeros((0, 3), dtype=np.uint8)
    cap_pos = np.zeros((0, 3), dtype='<f4')
    cap_col = np.zeros((0, 4), dtype=np.uint8)
    cap_tri = np.zeros((0, 3), dtype='<u4')
    if style and style != 'none':
        H = get_hairlib()
        store_style = 'fade_4c' if style in ('obama_fade', 'fade_4c') else style
        skey = f'style_{store_style}'
        if 'ref' not in _CACHE:
            with np.load(os.path.join(HAIR_STORE, 'ref_head.npz'), allow_pickle=False) as z:
                _CACHE['ref'] = (np.asarray(z['V']), json.loads(str(z['meta'])))
        if skey not in _CACHE:
            sgroups, meta = H.place.load(os.path.join(HAIR_STORE, f'{store_style}.npz'))
            with open(STYLES_JSON) as f:
                sty = json.load(f)['styles'].get(store_style) or {}
            with open(os.path.join(HAIR_STORE, f'{store_style}.json')) as f:
                ent = H.catalogue.style_entry(json.load(f), sty, None)
            _CACHE[skey] = (sgroups, meta, sty, ent)
        sgroups, meta, sty, ent = _CACHE[skey]
        V_ref, ref_meta = _CACHE['ref']

        # Subsample strands before field placement (fewer strands to place and to draw)
        main_g = sgroups['main']
        n_total = len(main_g['counts'])
        want_s = min(16000, n_total)
        rng = np.random.default_rng(42)
        keep_mask = np.zeros(n_total, dtype=bool)
        keep_mask[rng.choice(n_total, want_s, replace=False)] = True
        sub_main = H.place.subset(main_g, keep_mask)
        # Keep every 4th point along each strand (and the root and tip)
        counts = sub_main['counts'].astype(np.int64)
        starts = np.cumsum(counts) - counts
        j = np.arange(len(sub_main['pts']), dtype=np.int64) - np.repeat(starts, counts)
        pm = (j % 4 == 0) | (j == np.repeat(counts - 1, counts))
        am = pm[sub_main['a_idx']]
        new_id = np.cumsum(pm, dtype=np.int64) - 1
        thin_main = dict(sub_main)
        thin_main.update(
            pts=np.ascontiguousarray(sub_main['pts'][pm]),
            rad=np.ascontiguousarray(sub_main['rad'][pm]),
            counts=np.add.reduceat(pm.astype(np.int32), starts).astype(np.int32),
            a_idx=new_id[sub_main['a_idx'][am]].astype(np.int32),
            a_bary=sub_main['a_bary'][am],
            a_loc=sub_main['a_loc'][am],
        )
        for kk in ('a_tri', 'a_tix'):
            if kk in sub_main:
                thin_main[kk] = sub_main[kk][am]

        # 'obama_fade': hairline offsets set by hand for the Obama demo head
        hl = dict(ent['scalp'])
        if style == 'obama_fade':
            hl.update({'front_mm': 9.0, 'temple_mm': 10.0, 'sideburn_mm': -4.0})

        out = H.hair.place_hair(
            {'main': thin_main}, meta, sty, V_ref, ref_meta, topo, V_bl,
            colour={**ent['colour'], 'melanin': 0.985, 'redness': 0.10, 'grey_frac': float(grey_frac)},
            hairline=hl, edge=dict(ent['edge']), thin=dict(ent['thin']), baby=None, seed=0,
            scalp_tint=dict(ent['scalp_tint']), mode='field',
        )
        pm_out = out['placed']['main']
        pts_bl = pm_out['pts'].astype(np.float32)
        cnts = pm_out['counts'].astype(np.int64)
        st_idx = np.cumsum(cnts) - cnts

        # Smooth head vertex normals in Three.js space (for the hair cap and the strand lift)
        F_q = topo.F  # [Nq, 4]
        T_all = np.vstack([F_q[:, [0, 1, 2]], F_q[:, [0, 2, 3]]])
        e1 = V_head_3[T_all[:, 1]] - V_head_3[T_all[:, 0]]
        e2 = V_head_3[T_all[:, 2]] - V_head_3[T_all[:, 0]]
        fn = np.cross(e1, e2)
        N_head = np.zeros_like(V_head_3, dtype=np.float64)
        np.add.at(N_head, T_all[:, 0], fn)
        np.add.at(N_head, T_all[:, 1], fn)
        np.add.at(N_head, T_all[:, 2], fn)
        nlen = np.linalg.norm(N_head, axis=1, keepdims=True)
        N_head = (N_head / np.maximum(nlen, 1e-8)).astype(np.float32)

        pts_3 = blender_m_to_threejs_m(pts_bl, ctr_cm)
        roots_3 = pts_3[st_idx]

        # Hair-cap sub-mesh: the head quads near the placed hair roots, with feathered alpha. It hides the skin
        # that shows between the 1 px WebGL hair lines.
        root_tree = cKDTree(roots_3)
        d_mm = root_tree.query(V_head_3)[0] * 1000.0
        q_min_d = d_mm[F_q].min(axis=1)
        keep_q = F_q[q_min_d < 8.5]
        if len(keep_q) > 0:
            cap_vidx = np.unique(keep_q)
            remap = np.full(len(V_head_3), -1, dtype=np.int32)
            remap[cap_vidx] = np.arange(len(cap_vidx), dtype=np.int32)
            cq = remap[keep_q]
            cap_tri = np.vstack([cq[:, [0, 1, 2]], cq[:, [0, 2, 3]]]).astype('<u4')
            # Lift 0.9 mm along the scalp normal (no z-fighting with the skin)
            cap_pos = (V_head_3[cap_vidx] + N_head[cap_vidx] * 0.0009).astype('<f4')
            d_cap = d_mm[cap_vidx]
            alpha_f = np.clip((7.4 - d_cap) / 5.0, 0.0, 1.0) ** 1.35
            # Dark scalp colour mixed with grey (more grey at the temples)
            c_rng = np.random.default_rng(777)
            v_pos = V_head_3[cap_vidx]
            temple_g = np.where((np.abs(v_pos[:, 0]) > 0.052) & (v_pos[:, 1] < 0.06), 0.24, 0.0)
            g_mix = np.clip(float(grey_frac) * 0.65 + temple_g + c_rng.normal(0.0, 0.07, len(cap_vidx)), 0.0, 0.68)
            base_dark = np.array([22.0, 20.0, 19.0], dtype=np.float32)
            base_silv = np.array([128.0, 126.0, 124.0], dtype=np.float32)
            rgb = base_dark[None, :] * (1.0 - g_mix[:, None]) + base_silv[None, :] * g_mix[:, None]
            rgb *= c_rng.uniform(0.84, 1.16, (len(cap_vidx), 1))
            cap_col = np.zeros((len(cap_vidx), 4), dtype=np.uint8)
            cap_col[:, :3] = np.clip(rgb, 12, 185).astype(np.uint8)
            cap_col[:, 3] = np.clip(alpha_f * 246.0, 0, 255).astype(np.uint8)

        # 'obama_fade': strands shortened to 0.44 of their length and lifted 1.1 mm along the scalp normal (set by hand)
        if style == 'obama_fade':
            _, root_head_vi = tree.query(roots_3)
            root_n = N_head[root_head_vi]
            r_rep = np.repeat(roots_3, cnts, axis=0)
            n_rep = np.repeat(root_n, cnts, axis=0)
            pts_3 = r_rep + (pts_3 - r_rep) * 0.44 + n_rep * 0.0011

        # Line segment pairs and per-strand colours (a grey strand is more likely at the temples)
        idx0, idx1, cols_s = [], [], []
        g_rng = np.random.default_rng(1337)
        base_c = np.array(hair_rgb, dtype=np.float32) * 255.0
        for s_i in range(len(cnts)):
            c = int(cnts[s_i])
            if c < 2:
                continue
            s0 = int(st_idx[s_i])
            r_pt = pts_3[s0]
            temple_boost = 0.24 if abs(float(r_pt[0])) > 0.054 and float(r_pt[1]) < 0.06 else 0.0
            is_grey = g_rng.random() < min(0.72, float(grey_frac) + temple_boost)
            if is_grey:
                gv = g_rng.uniform(130, 196)
                col = np.array([gv, gv * 0.99, gv * 0.98], dtype=np.float32)
            else:
                jit = g_rng.uniform(0.75, 1.35)
                col = np.clip(base_c * jit, 10, 68)
            for k in range(c - 1):
                idx0.append(s0 + k)
                idx1.append(s0 + k + 1)
                cols_s.append(col)
        if idx0:
            p0 = pts_3[idx0]
            p1 = pts_3[idx1]
            h_segs = np.stack([p0, p1], axis=1).reshape(-1, 3).astype('<f4')
            cs = np.array(cols_s, dtype=np.uint8)
            h_cols = np.stack([cs, cs], axis=1).reshape(-1, 3)

    b_segs = np.ascontiguousarray(b_segs, '<f4')
    b_anchor = np.ascontiguousarray(b_anchor, '<i4')
    h_segs = np.ascontiguousarray(h_segs, '<f4')
    h_cols = np.ascontiguousarray(h_cols, np.uint8)
    cap_pos = np.ascontiguousarray(cap_pos, '<f4')
    cap_col = np.ascontiguousarray(cap_col, np.uint8)
    cap_tri = np.ascontiguousarray(cap_tri, '<u4')

    def pad4(b):
        rem = (-len(b)) % 4
        return b + (b'\x00' * rem)

    b_hpos = pad4(h_segs.tobytes())
    b_hcol = pad4(h_cols.tobytes())
    b_bpos = pad4(b_segs.tobytes())
    b_banc = pad4(b_anchor.tobytes())
    b_cpos = pad4(cap_pos.tobytes())
    b_ccol = pad4(cap_col.tobytes())
    b_ctri = pad4(cap_tri.tobytes())

    off = 0
    meta_out = {'style': style, 'n_hair_verts': int(len(h_segs)), 'n_brow_verts': int(len(b_segs)),
                'n_cap_verts': int(len(cap_pos)), 'n_cap_tris': int(len(cap_tri))}
    for k, raw_arr, blk in (
        ('hpos', h_segs, b_hpos), ('hcol', h_cols, b_hcol),
        ('bpos', b_segs, b_bpos), ('banc', b_anchor, b_banc),
        ('cpos', cap_pos, b_cpos), ('ccol', cap_col, b_ccol), ('ctri', cap_tri, b_ctri),
    ):
        meta_out[f'{k}_off'] = off
        meta_out[f'{k}_len'] = len(raw_arr.tobytes())
        off += len(blk)
    hdr = json.dumps(meta_out).encode('utf-8')
    hpad = (-len(hdr)) % 4
    return (struct.pack('<I', len(hdr) + hpad) + hdr + (b' ' * hpad) +
            b_hpos + b_hcol + b_bpos + b_banc + b_cpos + b_ccol + b_ctri)


if __name__ == '__main__':
    import time
    t0 = time.time()
    rest = np.load(sys.argv[1])                                  # a head's rest positions (.npy, DNA cm)
    blob = pack_groom_binary(rest, style='obama_fade')
    print(f'Packed groom binary: {len(blob)/1e6:.2f} MB in {time.time()-t0:.2f}s')
