"""The photo fitter's oval-POINT calibration (the fitter round, 29 Nov 2026, after the sliding outline made the fit worse on
TRAIN people at every weight): the reader's face-outline (oval) points as FIXED points on the mesh (the correspondence's
barycentric points, like the inner points), with calibrate_bias.py's per-point offset as a quadratic in the fitted
yaw: b(yaw) = c0 + c1 yaw + c2 yaw^2 (face axes, iod units). Only where the point's triangle faces the camera
(photo_fit.VIS_MIN). TRAIN-block people only. Same inputs as calibrate_outline.py; OUT = CALIB_IN with the oval
points' coef and n filled in (the inner points' unchanged).

    <measure python> -I -B calibrate_oval_points.py TREE FIT_MODEL CALIB_IN PHOTOS.jsonl STAGE OUT.npz [NPROC]
"""
import copy
import glob
import hashlib
import json
import multiprocessing as mp
import os
import sys

TREE, FITM, CALIN, PHOTOS, STAGE, OUT = sys.argv[1:7]
NPROC = int(sys.argv[7]) if len(sys.argv) > 7 else 2
START = os.path.join(STAGE, 'pool', 'pool_mean_state.json')
CORR = os.path.expandvars('${CHARGEN_STUDIO}/likeness/data/mh_mp_corresp.npz')
PCA = '/data/chargen_data/agent_tmp/studio/likeness/model/pca.npz'
LIB = '/data/chargen_data/metahuman/lib_2026-11-10/mh_lib'
NHEAD = 24049
SIGMA = 0.05
YAW_MAX, YAW_AGREE = 60.0, 15.0
_G = {}


def cand_index(np, FM):
    """build_fit_model.py's outline candidates (head vertices of the face patches, not the ear/neck ones, in front),
    checked against the fit model's cand_mean."""
    P = np.load(PCA)
    mean = P['mean'].astype(np.float64)
    pw = np.load(os.path.join(LIB, 'patch_weights.npz'))['W'].astype(np.float32)[:NHEAD]
    face = pw[:, [7, 8, 9, 10, 16, 17, 18, 20, 21]].sum(1) > 0.5
    bad = (pw[:, [11, 12, 13, 19]].sum(1) > 0.3) | (mean[:NHEAD, 2] < -1.0)
    cand = np.where(face & ~bad)[0]
    assert len(cand) == len(FM.cand_mean) and np.allclose(mean[cand], FM.cand_mean, atol=1e-3), 'candidates differ'
    return cand


def setup():
    if _G:
        return _G
    sys.path.insert(0, os.path.join(TREE, 'tools', 'rl0'))
    sys.path.insert(0, TREE)
    import numpy as np
    import rl0_lib as RL
    from scene_server.measure import photo_fit as PF
    FM = PF.FitModel(FITM)
    _G.update(np=np, RL=RL, PF=PF, FM=FM, cor=np.load(CORR), cand=cand_index(np, FM))
    return _G


def one(job):
    pid, state, sha, photos = job
    G = setup()
    np, RL, PF, FM = G['np'], G['RL'], G['PF'], G['FM']
    M = RL.FaceModel(TREE, START, {pid: (state, sha)})
    V = M.person(pid)
    tv, bary = G['cor']['tri_verts'], G['cor']['bary']
    fm = copy.copy(FM)
    fm.lm_mean = (bary[:, :, None] * V[tv]).sum(1)
    fm.tri_mean = V[tv]
    fm.cand_mean = V[G['cand']]
    out = []
    for ph in photos:
        v = PF.View(ph['pts'], ph['W'], ph['H'], yaw_deg=-ph['mp_pose'][0] if ph.get('mp_pose') else 0.0, rest=True)
        f = PF.fit(fm, [v], z_fixed=np.zeros(FM.K), sigma=SIGMA, exclude=('oval',))
        y = float(v.yaw_pitch_roll()[0])
        y0 = -float(ph['mp_pose'][0]) if ph.get('mp_pose') else y
        if abs(y) > YAW_MAX or abs(y - y0) > YAW_AGREE:
            continue
        ov = np.asarray(FM.oval, np.int64)
        uv, _ = v.project(f.lm_points(v, ov))
        vis = f.visibility(v, ov) > PF.VIS_MIN
        b = PF.bias_of(v, uv, ov)[ov]
        b[~vis] = np.nan
        out.append((y, {int(i): b[k].tolist() for k, i in enumerate(ov) if vis[k]}))
    return out


def main():
    import numpy as np
    stage = os.path.basename(STAGE.rstrip('/'))
    assert stage == 'stage_ra_trn', 'calibration uses the TRAIN block only'
    by = {}
    for ln in open(PHOTOS):
        r = json.loads(ln)
        if r.get('found') and r.get('stage') == stage and r.get('expression') == 'neutral' and r.get('mp_pose'):
            by.setdefault(r['pid'], []).append(r)
    jobs = []
    cap = int(os.environ.get('CAL_MAX_PEOPLE', '0'))
    for pid, ph in sorted(by.items())[:cap or None]:
        st = glob.glob(os.path.join(STAGE, 'blocks', '*', pid, 'state.json'))
        if len(st) != 1:
            st = glob.glob(os.path.join(STAGE, 'blocks', '*', pid, 'state.json'))
        assert len(st) == 1, pid
        jobs.append((pid, st[0], hashlib.sha256(open(st[0], 'rb').read()).hexdigest(), ph))
    print('train people', len(jobs), 'neutral photos', sum(len(j[3]) for j in jobs), flush=True)
    rows = []
    with mp.Pool(NPROC, maxtasksperchild=10) as pool:
        for k, r in enumerate(pool.imap_unordered(one, jobs)):
            rows += r
            if k % 25 == 0:
                print(k, flush=True)
    yaw = np.array([r[0] for r in rows])
    A = np.stack([np.ones_like(yaw), yaw, yaw ** 2], 1)
    base = dict(np.load(CALIN, allow_pickle=False))
    coef, n = base['coef'].copy(), base['n'].copy()
    before, after = [], []
    for i in [int(x) for x in setup()['FM'].oval]:
        B = np.array([r[1].get(i, [np.nan, np.nan]) for r in rows], np.float64)
        ok = np.isfinite(B[:, 0]) & (np.abs(B).max(1) < 0.5)          # a wild reading stays out
        n[i] = int(ok.sum())
        if n[i] >= 20:
            for c in range(2):
                coef[i, c] = np.linalg.lstsq(A[ok], B[ok, c], rcond=None)[0]
            before.append(B[ok])
            after.append(B[ok] - A[ok] @ coef[i].T)
    rb = float(np.sqrt(np.mean(np.concatenate(before) ** 2))) if before else float('nan')
    ra = float(np.sqrt(np.mean(np.concatenate(after) ** 2))) if after else float('nan')
    base.update(coef=coef, n=n, ovalpt_rmse_before=rb, ovalpt_rmse_after=ra, ovalpt_photos=np.int64(len(rows)))
    np.savez(OUT, **base)
    print('oval-point calibration', OUT, '| photos', len(rows), '| oval points calibrated', len(before),
          '| rmse (iod units) before', round(rb, 4), 'after', round(ra, 4))


if __name__ == '__main__':
    main()
