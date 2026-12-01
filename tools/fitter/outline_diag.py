"""Outline diagnosis (TRAIN people only): at the outline-off fit, the photo's outline radius (divided by the
calibrated ratio) over the fitted head's silhouette radius, per oval point; and the same with the TRUE head's
silhouette under the same camera. Prints medians. <measure python> -I -B outline_diag.py TREE FITM CALIB PHOTOS STAGE N"""
import glob, hashlib, json, os, sys, copy
TREE, FITM, CALIB, PHOTOS, STAGE, N = sys.argv[1:7]
sys.path.insert(0, os.path.join(TREE, 'tools', 'rl0')); sys.path.insert(0, TREE); sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import rl0_lib as RL
from scene_server.measure import photo_fit as PF
import calibrate_outline as CL
FM = PF.FitModel(FITM); CAL = PF.Calibration(CALIB)
cand = CL.cand_index(np, FM)
cor = np.load(CL.CORR)
START = os.path.join(STAGE, 'pool', 'pool_mean_state.json')
by = {}
for ln in open(PHOTOS):
    r = json.loads(ln)
    if r.get('found') and r.get('stage') == 'stage_ra_trn' and r.get('expression') == 'neutral' and r.get('mp_pose'):
        by.setdefault(r['pid'], []).append(r)
pids = sorted(by)[300:300 + int(N)]
fitr, truer, yaws = [], [], []
for pid in pids:
    st = glob.glob(os.path.join(STAGE, 'blocks', '*', pid, 'state.json'))[0]
    M = RL.FaceModel(TREE, START, {pid: (st, hashlib.sha256(open(st, 'rb').read()).hexdigest())})
    V = M.person(pid)
    for ph in by[pid][:2]:
        f = PF.fit_photos(FM, [{'pts': ph['pts'], 'W': ph['W'], 'H': ph['H'], 'yaw0': -ph['mp_pose'][0], 'rest': True}],
                          calib=CAL, sigma=0.08, outline=False)
        v = f.views[0]
        y = v.yaw_pitch_roll()[0]
        raw = np.asarray(ph['pts'], np.float64)[:478, :2]
        v.pts = v.pts.copy(); v.pts[FM.oval] = raw[FM.oval]
        v.rg_scale = CAL.oval_rho(y)
        cr, c = f.contour_rows(v)
        C = FM.cand_mean + FM.cand_B[:, :, :f.K] @ f.z - FM.centre
        uv, _ = v.project(C)
        Ct = V[cand] - FM.centre
        uvt, _ = v.project(Ct)
        for j, u, rg, i in cr:
            fitr.append(rg / float(((uv[j] - c) * u).sum()))
            # the true head's silhouette in the same direction (outermost true candidate within 4 deg)
            d = uvt - c; ang = np.arctan2(d[:, 1], d[:, 0]); ag = np.arctan2(u[1], u[0])
            ok = np.abs((ang - ag + np.pi) % (2 * np.pi) - np.pi) < np.radians(4)
            if ok.any():
                truer.append(rg / float(np.linalg.norm(d[ok], axis=1).max()))
            yaws.append(y)
fitr, truer = np.array(fitr), np.array(truer)
print('oval points', len(fitr), '| corrected photo radius / FITTED head silhouette: median', round(float(np.median(fitr)), 4),
      'IQR', np.round(np.percentile(fitr, [25, 75]), 4), '| / TRUE head silhouette (same camera): median',
      round(float(np.median(truer)), 4), 'IQR', np.round(np.percentile(truer, [25, 75]), 4))
