"""Mesh guard and static mesh-quality numbers for sampler v2.1 (identity_spec_v21.py). chargen mh_trial, 2026-11-12.
numpy. The definitions are review A's (agent_tmp/review_a_wp4/r_mesh_quality.py and r_blink_scan.py), copied
here because those are scripts; `validate` checks that this module gives review A's numbers on every v2 face.

  <python with numpy> -I mesh_guard_v21.py validate --v1lib <lib_2026-11-10/mh_lib> --v2lib <lib_2026-11-12_v2> \
        --eval-dir <wp4/box/fetched/eval> --review-dir <agent_tmp/review_a_wp4> --out <guard_validation.json>

Static quality (head LOD0, the topology's polygons fan-triangulated, as the rig check): per edge the 29 presets' shortest
and longest length, per triangle their smallest area and mean normal (presets = the PR states of the v1 library, each
patch the preset alone). Per face: edge_min_ratio_to_preset_min, edges_under_0.5x / 0.25x_preset_min, eye_edges_under_0.5x
(edges with both vertices in the eye patches 7 / 8 by largest translation field, patch 19 left out), eye_edge_min_ratio,
edges_over_2x_preset_max, tris_under_0.1x_preset_min_area, tris_flipped_vs_presets (normal against the presets' mean),
shortest_edge_mm.
Predicted blink (no rig): the blink motions of the 10 WP4 v2 rigs (posed 'blink' minus neutral, head LOD0, metres, Blender
axes; the eval files of wp4/box/fetched/eval) added to the face's rest mesh; per motion the largest edge length ratio
(Blender's triangles of the eval); blink_pred = the median over the 10 motions. X8's reference maximum of the rig check's
edge_ratio_max is 14.85 (its G1 limit 1.25 x 14.85 = 18.56).
Guard of v2.1 (PREREG_WP4_v21.md), every face of the person must have
  G1 'edge'       no edge under 0.25 x the presets' minimum
  G2 'blink'      blink_pred <= 14.85
  G3 'eye_edges' / 'flips'  no more eye-region edges under 0.5 x, and no more flipped triangles, than the person's v2 face
                  of the same level (the v2 rest file).
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import face_model as FM  # noqa: E402

NH = 24049
NV = 33845
EDGE_MIN_RATIO = 0.25
BLINK_MAX = 14.85
GROUP_KEYS = ['0', '1+2', '3', '4', '5+6', '7+8', '9+10', '11+12', '13', '14+15', '16', '17', '18', '20+21', '19']
QUALITY_KEYS = ('edge_min_ratio_to_preset_min', 'edges_under_0.5x_preset_min', 'edges_under_0.25x_preset_min', 'eye_edges_under_0.5x',
                'eye_edge_min_ratio', 'edges_over_2x_preset_max', 'tris_under_0.1x_preset_min_area', 'tris_flipped_vs_presets', 'shortest_edge_mm')


def to_blender_m(R):
    """Rest mesh (cm, DNA axes) -> metres, Blender axes (as the eval files)."""
    return np.stack([R[:, 0], -R[:, 2], R[:, 1]], 1) / 100.0


class MeshGuard:
    def __init__(self, v1lib, eval_dir, v2lib=None):
        self.M = FM.load_model(os.path.join(v1lib, 'face_model_presets.npz'))
        tz = np.load(os.path.join(v1lib, 'identities', 'topology_lod0.npz'))
        fs, fv = tz['m0_face_sizes'], tz['m0_face_verts']
        T, o = [], 0
        for n in fs:
            p = fv[o:o + n]
            for k in range(1, n - 1):
                T.append((p[0], p[k], p[k + 1]))
            o += n
        self.T = np.array(T, np.int64)
        T = self.T
        self.E = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1), axis=0)
        Dtr = np.asarray(self.M['Dtr'])[:NH]
        dom = np.argmax(np.where(np.arange(Dtr.shape[1])[None, :] == 19, -np.inf, Dtr), axis=1)
        eye_v = np.isin(dom, [7, 8])
        self.eye_e = eye_v[self.E[:, 0]] & eye_v[self.E[:, 1]]
        G = []
        self.pr_files = sorted(glob.glob(os.path.join(v1lib, 'identities', 'PR', '*', 'state.json')))
        for f in self.pr_files:
            st = json.load(open(f))
            if 'patch_weights' in st:
                V = FM.rest_from_presets(st, self.M, check_mix=False).astype(np.float64)[:NH]
            else:
                nm = st['preset']
                V = FM.rest_from_presets(dict(st, n_patches=22, patch_weights={g: {nm: 1.0} for g in GROUP_KEYS}), self.M, check_mix=False).astype(np.float64)[:NH]
            G.append(self.geo(V))
        if len(G) != 29:
            raise RuntimeError(f'{len(G)} preset states, not 29')
        self.Lmin = np.min([g[0] for g in G], 0)
        self.Lmax = np.max([g[0] for g in G], 0)
        self.Amin = np.min([g[1] for g in G], 0)
        Nm = np.mean([g[2] for g in G], 0)
        self.Nm = Nm / np.maximum(np.linalg.norm(Nm, axis=1), 1e-30)[:, None]
        self.eval_files = sorted(f for f in os.listdir(eval_dir) if f.endswith('.npz'))
        if len(self.eval_files) != 10:
            raise RuntimeError(f'{len(self.eval_files)} eval files in {eval_dir}, not the 10 WP4 rigs')
        Ds, Tb = [], None
        for f in self.eval_files:
            z = np.load(os.path.join(eval_dir, f))
            names = [str(x) for x in z['names']]
            H = z['head'].astype(np.float64)
            Ds.append(H[names.index('blink')] - H[0])
            Tb = z['tri_head'].astype(np.int64)
        self.Eb = np.unique(np.sort(np.concatenate([Tb[:, [0, 1]], Tb[:, [1, 2]], Tb[:, [2, 0]]]), axis=1), axis=0)
        self.dE = [D[self.Eb[:, 0]] - D[self.Eb[:, 1]] for D in Ds]
        self.v2lib = v2lib
        self._v2 = {}
        self.last_meshes = None

    # -- review A's numbers
    def geo(self, V):
        E, T = self.E, self.T
        L = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
        n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
        a = np.linalg.norm(n, axis=1) / 2
        return L, a, n / np.maximum(2 * a, 1e-30)[:, None]

    def score(self, V):
        """V: head LOD0 [24049, 3] float64 cm."""
        L, a, n = self.geo(V)
        rc = L / self.Lmin
        rs = L / self.Lmax
        ra = a / np.maximum(self.Amin, 1e-30)
        flip = (n * self.Nm).sum(1) < 0
        return {'edge_min_ratio_to_preset_min': float(rc.min()), 'edges_under_0.5x_preset_min': int((rc < 0.5).sum()),
                'edges_under_0.25x_preset_min': int((rc < 0.25).sum()), 'eye_edges_under_0.5x': int((rc[self.eye_e] < 0.5).sum()),
                'eye_edge_min_ratio': float(rc[self.eye_e].min()), 'edges_over_2x_preset_max': int((rs > 2).sum()),
                'tris_under_0.1x_preset_min_area': int((ra < 0.1).sum()), 'tris_flipped_vs_presets': int(flip.sum()),
                'shortest_edge_mm': float(L.min() * 10)}

    def blink(self, V):
        """Predicted blink edge_ratio_max: median over the 10 borrowed motions. V: head LOD0 [24049, 3] cm."""
        Vw = to_blender_m(V)
        e0 = Vw[self.Eb[:, 0]] - Vw[self.Eb[:, 1]]
        L0 = np.maximum(np.linalg.norm(e0, axis=1), 1e-12)
        return float(np.median([(np.linalg.norm(e0 + d, axis=1) / L0).max() for d in self.dE]))

    def measure(self, R32):
        """All numbers of one rest mesh (float32 [33845, 3] or [24049+, 3], cm)."""
        V = np.asarray(R32).astype(np.float64)[:NH]
        out = self.score(V)
        out['blink_pred'] = self.blink(V)
        return out

    def rest(self, face):
        """float32 [33845, 3]: the presets model with the state's own rigid parts (rebuild-checked by the caller)."""
        return FM.rest_from_presets(face, self.M, check_mix=False)

    def v2_numbers(self, fid):
        if fid not in self._v2:
            if self.v2lib is None:
                raise RuntimeError('the guard needs the v2 library for G3')
            R = np.fromfile(os.path.join(self.v2lib, 'identities', 'rest', fid + '.f32'), '<f4').reshape(-1, 3)
            self._v2[fid] = self.measure(R)
        return self._v2[fid]

    # -- the guard (identity_spec_v21.Sampler21.person calls it)
    def verdict(self, num, ref):
        """'' when the face passes G1-G3, else the first failing guard."""
        if num['edges_under_0.25x_preset_min'] > 0:
            return 'edge'
        if not num['blink_pred'] <= BLINK_MAX:
            return 'blink'
        if num['eye_edges_under_0.5x'] > ref['eye_edges_under_0.5x']:
            return 'eye_edges'
        if num['tris_flipped_vs_presets'] > ref['tris_flipped_vs_presets']:
            return 'flips'
        return ''

    def __call__(self, k, cand, v2_faces, sampler):
        levels, meshes, why = {}, {}, ''
        for lv in sorted(cand):
            f2 = v2_faces[lv]
            R = self.rest({'id': f2['id'], 'coeffs': cand[lv], 'patch_weights': f2['patch_weights'], 'n_patches': f2['n_patches']})
            num = self.measure(R)
            ref = self.v2_numbers(f2['id'])
            w = self.verdict(num, ref)
            levels[lv] = {'G1_edge_min_ratio': round(num['edge_min_ratio_to_preset_min'], 6), 'G2_blink_pred': round(num['blink_pred'], 6),
                          'G3_eye_edges_under_0.5x': num['eye_edges_under_0.5x'], 'G3_eye_edges_under_0.5x_v2': ref['eye_edges_under_0.5x'],
                          'G3_tris_flipped': num['tris_flipped_vs_presets'], 'G3_tris_flipped_v2': ref['tris_flipped_vs_presets'], 'refused_by': w}
            meshes[lv] = R
            why = why or w
        self.last_meshes = meshes
        return why == '', {'why': why, 'levels': levels}


def validate(a):
    """This module's numbers for every v2 face against review A's mesh_quality.json (v2) and blink_scan.json (v2)."""
    t0 = time.time()
    G = MeshGuard(a.v1lib, a.eval_dir, a.v2lib)
    mq = {r['id']: r['v2'] for r in json.load(open(os.path.join(a.review_dir, 'mesh_quality.json')))['rows']}
    bs = {r['id']: r['v2'] for r in json.load(open(os.path.join(a.review_dir, 'blink_scan.json')))}
    worst = {k: 0.0 for k in QUALITY_KEYS + ('blink_pred',)}
    n, missing = 0, []
    for fid in sorted(mq):
        if fid not in bs:
            missing.append(fid)
            continue
        num = G.v2_numbers(fid)
        for k in QUALITY_KEYS:
            worst[k] = max(worst[k], abs(float(num[k]) - float(mq[fid][k])))
        worst['blink_pred'] = max(worst['blink_pred'], abs(num['blink_pred'] - bs[fid]))
        n += 1
    rep = {'faces': n, 'missing_in_blink_scan': missing, 'largest_abs_difference_to_review_a': worst, 'eval_files': G.eval_files,
           'pr_states': len(G.pr_files), 'edges': int(len(G.E)), 'triangles': int(len(G.T)), 'eye_edges': int(G.eye_e.sum()),
           'blink_edges': int(len(G.Eb)), 'seconds': round(time.time() - t0, 1)}
    json.dump(rep, open(a.out, 'w'), indent=1)
    print('@@MESH_GUARD_VALIDATE@@', json.dumps(rep))
    return 0 if n == 1800 and not missing and all(v == 0.0 for v in worst.values()) else 1


def main(argv=None):
    ap = argparse.ArgumentParser(prog='mesh_guard_v21.py')
    sub = ap.add_subparsers(dest='cmd', required=True)
    v = sub.add_parser('validate')
    v.add_argument('--v1lib', required=True)
    v.add_argument('--v2lib', required=True)
    v.add_argument('--eval-dir', required=True)
    v.add_argument('--review-dir', required=True)
    v.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    return validate(a)


if __name__ == '__main__':
    sys.exit(main())
