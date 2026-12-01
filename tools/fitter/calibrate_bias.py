"""The photo fitter's reader calibration: where the landmark reader puts its points on OUR renders of
heads whose true mesh is known, against where the fitter's fixed point-on-mesh map (barycentric weights) puts them.
TRAIN-block people only (the data run's stage_ra_trn); never dev, eval or a test block. A calibrated instrument like
readout.py's table: code and our own renders against mesh truth, no learned judge, no label.

For every neutral photo: the person's true head (rl0's face model), the camera fitted to the reader's points with the
shape held at the truth (photo_fit.Fitter on that head; no outline term), and the offset (photo point - projected
point) in the face's axes in units of the inter-ocular distance. Per point, a quadratic in the fitted yaw (degrees)
by least squares over the photos that see that point: b(yaw) = c0 + c1 yaw + c2 yaw^2.

    <measure python> -I -B calibrate_bias.py TREE FIT_MODEL PHOTOS.jsonl STAGE OUT.npz [NPROC]
    CAL_MAX_PEOPLE=N: the first N train people by id (the others of the cache stay out, for tuning)
OUT (MetaHuman-derived readings: D: or a rented machine, never git): coef [478, 2, 3], n [478] photos per point,
yaw_range [2], rmse_before / rmse_after (iod units, on the calibration photos), stage, photos.
"""
import copy
import glob
import hashlib
import json
import multiprocessing as mp
import os
import sys

TREE, FITM, PHOTOS, STAGE, OUT = sys.argv[1:6]
NPROC = int(sys.argv[6]) if len(sys.argv) > 6 else 2
START = os.path.join(STAGE, 'pool', 'pool_mean_state.json')
CORR = os.path.expandvars('${CHARGEN_STUDIO}/likeness/data/mh_mp_corresp.npz')
SIGMA = 0.05
YAW_MAX, YAW_AGREE = 60.0, 15.0     # photos whose fitted yaw is within 60 deg and within 15 deg of the reader's own
_G = {}


def setup(pids=None):
    if _G:
        return _G
    sys.path.insert(0, os.path.join(TREE, 'tools', 'rl0'))
    sys.path.insert(0, TREE)
    import numpy as np
    import rl0_lib as RL
    from scene_server.measure import photo_fit as PF
    _G.update(np=np, RL=RL, PF=PF, FM=PF.FitModel(FITM), cor=np.load(CORR))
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
    out = []
    for ph in photos:
        v = PF.View(ph['pts'], ph['W'], ph['H'], yaw_deg=-ph['mp_pose'][0] if ph.get('mp_pose') else 0.0, rest=True)
        f = PF.fit(fm, [v], z_fixed=np.zeros(FM.K), sigma=SIGMA, exclude=('oval',))
        _res, uv, idx, vis = f.residuals(v)
        b = PF.bias_of(v, uv, idx)
        b[idx[~vis]] = np.nan
        y = float(v.yaw_pitch_roll()[0])
        y0 = -float(ph['mp_pose'][0]) if ph.get('mp_pose') else y      # the reader's yaw has the other sign
        if abs(y) <= YAW_MAX and abs(y - y0) <= YAW_AGREE:          # a camera fit that flipped or ran off is left out
            out.append((y, b.tolist()))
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
    cap = int(os.environ.get('CAL_MAX_PEOPLE', '0'))          # the first N train people (the rest stay for tuning)
    for pid, ph in sorted(by.items())[:cap or None]:
        st = glob.glob(os.path.join(STAGE, 'blocks', '*', pid, 'state.json'))
        if len(st) != 1:                                     # D: is a USB drive: one retry of a listing that failed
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
    B = np.array([r[1] for r in rows])                                     # [n, 478, 2]
    A = np.stack([np.ones_like(yaw), yaw, yaw ** 2], 1)
    coef = np.zeros((478, 2, 3))
    n = np.zeros(478, np.int64)
    for i in range(478):
        ok = np.isfinite(B[:, i, 0])
        n[i] = int(ok.sum())
        if n[i] >= 20:
            for c in range(2):
                coef[i, c] = np.linalg.lstsq(A[ok], B[ok, i, c], rcond=None)[0]
    pred = np.einsum('nk,lck->nlc', A, coef)
    before = float(np.sqrt(np.nanmean(B ** 2)))
    after = float(np.sqrt(np.nanmean((B - pred) ** 2)))
    np.savez(OUT, coef=coef, n=n, yaw_range=np.array([yaw.min(), yaw.max()]), rmse_before=before, rmse_after=after,
             stage=np.array(stage), photos=np.int64(len(rows)), fit_model_sha256=np.array(
                 hashlib.sha256(open(FITM, 'rb').read()).hexdigest()))
    print('calibration', OUT, '| photos', len(rows), '| yaw', round(float(yaw.min()), 1), round(float(yaw.max()), 1),
          '| rmse (iod units) before', round(before, 4), 'after', round(after, 4))


if __name__ == '__main__':
    main()
