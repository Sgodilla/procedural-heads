"""The photo fitter's OUTLINE calibration (the fitter round, after GATE C's photo check): where the landmark
reader puts its face-outline (oval) points on OUR renders of heads whose true mesh is known, against the head's own
silhouette in the same direction. TRAIN-block people only (stage_ra_trn), as calibrate_bias.py; never dev, eval or a
test block. Code and our own renders against mesh truth: no learned judge, no label.

Why a ratio and not calibrate_bias.py's offset: the outline term slides (photo_fit.Fitter.contour_rows: per oval point
below the eyes, the outermost head point in that direction from the nose), so the reader's outline is compared with
the head's silhouette radius, not with a fixed point on the mesh. On our renders the reader's outline is not the
silhouette (the studio fitter's bias problem); per oval point the ratio rho = reader radius / silhouette radius, as a
quadratic in the fitted yaw (degrees), is what the fit divides the photo's radius by.

For every neutral photo: the person's true head (rl0's face model) as the fit model's mean (landmarks and outline
candidates), the camera fitted to the reader's inner points with the shape held at the truth (no outline term), then
contour_rows' choice per oval point and the ratio.

    <measure python> -I -B calibrate_outline.py TREE FIT_MODEL CALIB_IN PHOTOS.jsonl STAGE OUT.npz [NPROC]
    CAL_MAX_PEOPLE=N: the first N train people by id (calibrate_bias.py's cap; the rest stay for tuning)
OUT: CALIB_IN's arrays plus oval_coef [478, 3], oval_n [478], oval_rmse_before / after (ratio units: 1 - rho, and the
residual after the fit), oval_photos. MetaHuman-derived readings: D: or a rented machine, never git.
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
        got = f.contour_rows(v)
        if not got or not got[0]:
            continue
        cr, c = got
        C = fm.cand_mean - fm.centre
        uv, _ = v.project(C)
        rho = {}
        for j, u, rg, i in cr:
            rad = float(((uv[j] - c) * u).sum())
            if rad > 1e-6:
                rho[int(i)] = rg / rad
        out.append((y, rho))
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
    R = np.full((len(rows), 478), np.nan)
    for n, (_y, rho) in enumerate(rows):
        for i, x in rho.items():
            R[n, i] = x
    A = np.stack([np.ones_like(yaw), yaw, yaw ** 2], 1)
    coef = np.zeros((478, 3))
    coef[:, 0] = 1.0
    n = np.zeros(478, np.int64)
    res = []
    for i in range(478):
        ok = np.isfinite(R[:, i]) & (np.abs(R[:, i] - 1.0) < 0.5)        # a wild pick (another surface) stays out
        n[i] = int(ok.sum())
        if n[i] >= 20:
            coef[i] = np.linalg.lstsq(A[ok], R[ok, i], rcond=None)[0]
            res.append(R[ok, i] - A[ok] @ coef[i])
    ok = np.isfinite(R) & (np.abs(R - 1.0) < 0.5)
    before = float(np.sqrt(np.mean((R[ok] - 1.0) ** 2)))
    after = float(np.sqrt(np.mean(np.concatenate(res) ** 2))) if res else float('nan')
    base = dict(np.load(CALIN, allow_pickle=False))
    base.update(oval_coef=coef, oval_n=n, oval_rmse_before=before, oval_rmse_after=after, oval_photos=np.int64(len(rows)),
                oval_fit_model_sha256=np.array(hashlib.sha256(open(FITM, 'rb').read()).hexdigest()))
    np.savez(OUT, **base)
    used = np.where(n >= 20)[0]
    print('outline calibration', OUT, '| photos', len(rows), '| oval points calibrated', len(used),
          '| mean rho at yaw 0', round(float(coef[used, 0].mean()), 4) if len(used) else None,
          '| rmse (1 - rho) before', round(before, 4), 'after', round(after, 4))


if __name__ == '__main__':
    main()
