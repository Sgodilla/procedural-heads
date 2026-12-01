"""Fitter gate (laptop, numpy, no Blender): the seen-face gap to each drawn person's TRUE head, in mm, on
the RL reward v3's point set (the rl0 truth packs' 12,851 visible head-skin points: no teeth, saliva or eyeballs), per
face region (the committed rule's six: brows_forehead, eyes_lids, nose, mouth_lips, cheeks, jaw_chin), for
  start  the pooled-mean start head (no edit)
  (a)    the current Round A recipe: the scripted Round A build of the person (its final face, rl0's scores of the
         data run's records: read-out + compare_shape steps), and per photo the served read-out alone on that photo
         (a refusal leaves the start head)
  (b)    the studio's likeness fitter as it is, on one photo: sigma 0.02, outline term on, expression fitted, no
         calibration
  (c)    the fitter with the solver's corrections, per photo and with all of a person's photos together: the reader's
         offset calibrated on TRAIN-block renders (calibrate_bias.py); a photo read at rest holds its expression at
         zero; a photo with a smile or parted lips has its mouth points left out; outline term off
Each fit is mapped onto the 23 face controls (what an episode builds: 'ctl') and also scored raw ('raw': the fitted
PCA head itself, buildable only by a weights tool, for reference).
Only dev and eval people for the gate; --tune runs the same on TRAIN people (truth from the face model) to choose
settings without looking at dev or eval. Photos from cache_photos.py; nothing is a label.
    <measure python> -I -B gate.py TREE FIT_MODEL CALIB PHOTOS.jsonl OUT NPROC PACKS SCORES
    <measure python> -I -B gate.py TREE FIT_MODEL CALIB PHOTOS.jsonl OUT NPROC --tune STAGE PIDS_FROM PIDS_TO
GATE_SET: sigma=..,K=.. overrides of (c) (tuning). Writes OUT.jsonl, one line per person.
"""
import glob
import hashlib
import json
import multiprocessing as mp
import os
import sys

TREE, FITM, CALIB, PHOTOS, OUT, NPROC = sys.argv[1:7]
TUNE = sys.argv[7] == '--tune'
if TUNE:
    TSTAGE, T_FROM, T_TO = sys.argv[8], int(sys.argv[9]), int(sys.argv[10])
    PACKS, SCORES = [], []
else:
    PACKS, SCORES = sys.argv[7].split(','), sys.argv[8].split(',')
PCA = '/data/chargen_data/agent_tmp/studio/likeness/model/pca.npz'
START = '/data/chargen_data/agent_tmp/r3b/b/stage_ra_dev/pool/pool_mean_state.json'
SET = dict(kv.split('=') for kv in os.environ.get('GATE_SET', '').split(',') if kv)
C_SIGMA = float(SET.get('sigma', 0.05))
C_K = int(SET['K']) if 'K' in SET else None
C_OUTLINE = {'1': True, '0': False}.get(SET.get('outline', ''), None)   # None: on when CALIB has the outline ratio
C_CW = float(SET.get('cw', 1.0))                                       # the outline term's weight
C_OP = float(SET.get('op', 0.0))      # > 0: the oval as fixed calibrated points of this weight (no sliding outline)
_G = {}


def setup():
    if _G:
        return _G
    sys.path.insert(0, os.path.join(TREE, 'tools', 'rl0'))
    sys.path.insert(0, TREE)
    import numpy as np
    import rl0_lib as RL
    from runner import reward_v3 as RW
    from scene_server.measure import photo_fit as PF
    from scene_server.measure import expr_signal as XS, shape as S
    M = RL.FaceModel(TREE, START, {})
    packs = {}
    for p in PACKS:
        doc, z = RL.load_pack(p)
        assert doc['start_sha256'] == M.start_sha256
        names = [str(n) for n in z['region_names']]
        regs = {n: z['region_seen'] == i for i, n in enumerate(names) if (z['region_seen'] == i).any()}
        for i, pid in enumerate(z['pids']):
            packs[str(pid)] = (z['rt_seen'][i], regs, [int(x) for x in z['fv']], z['idx_seen'])
    sets, rid, rnames = M.point_sets()
    idx = sets['seen']
    regs0 = {n: rid['seen'] == i for i, n in enumerate(rnames) if (rid['seen'] == i).any()}
    fv = RW.front_axes(M.built({})[idx])
    P = np.load(PCA)
    FM = PF.FitModel(FITM)
    _G.update(np=np, RL=RL, RW=RW, PF=PF, XS=XS, S=S, M=M, packs=packs, FM=FM, idx=idx, regs0=regs0, fv=fv,
              CAL=PF.Calibration(CALIB), pmean=P['mean'][idx].astype(np.float64),
              pB=(P['U'][:FM.K][:, idx, :].astype(np.float64) * P['sigma'][:FM.K, None, None]).transpose(1, 2, 0))
    return _G


def truth(pid, state=None):
    G = setup()
    if pid in G['packs']:
        return G['packs'][pid][:3]
    sha = hashlib.sha256(open(state, 'rb').read()).hexdigest()
    M = G['RL'].FaceModel(TREE, START, {pid: (state, sha)})
    return M.person(pid)[G['idx']], G['regs0'], G['fv']


def gap(T, pts):
    G = setup()
    rt, regs, fv = T
    s = G['RW'].shape_numbers(pts, rt, fv, regs)
    return {'g3': round(s['g3'], 4), 'g2': round(s['g2'], 4), 'p95': round(s['p95'], 4),
            'regions': {k: round(v, 4) for k, v in s['regions'].items()}}


def built_gap(T, sums):
    G = setup()
    return gap(T, G['M'].built(sums)[G['idx']])


def flags_of(ph):
    """The served expression tests on a cached reading (readout.face_points' own)."""
    G = setup()
    np, XS, S = G['np'], G['XS'], G['S']
    pts = np.asarray(ph['pts'], np.float64)
    det = {'pts': pts, 'bs_names': list(ph['bs']), 'bs': list(ph['bs'].values())}
    return XS.flags(XS.values(det, S.measures_mm(pts, 1.0)['eye_spacing']))


def fit_b(ph):
    G = setup()
    PF = G['PF']
    v = PF.View(ph['pts'], ph['W'], ph['H'], yaw_deg=-ph['mp_pose'][0] if ph.get('mp_pose') else 0.0)
    return PF.fit(G['FM'], [v], sigma=0.02)


def fit_c(photos):
    G = setup()
    rows = []
    for ph in photos:
        fl = flags_of(ph)
        rows.append({'pts': ph['pts'], 'W': ph['W'], 'H': ph['H'], 'yaw0': -ph['mp_pose'][0] if ph.get('mp_pose') else 0.0,
                     'rest': not any(fl.values()),
                     'exclude': ('mouth',) if (fl['smile'] or fl['lips_apart']) else ()})
    return G['PF'].fit_photos(G['FM'], rows, calib=G['CAL'], sigma=C_SIGMA, K=C_K, outline=C_OUTLINE, contour_w=C_CW,
                              oval_points=C_OP)


def scored(T, f):
    G = setup()
    np = G['np']
    z = np.zeros(G['FM'].K)
    z[:len(f.z)] = f.z
    ctl = G['FM'].controls(z)
    w = G['FM'].weights(z)
    out_shape = gap(T, G['M'].built({}, shape=w)[G['idx']]) if w is not None else None
    return {'ctl': built_gap(T, ctl), 'raw': gap(T, G['pmean'] + G['pB'] @ z), 'shape': out_shape, 'edits': ctl,
            'z': [round(float(x), 4) for x in z],
            'views': [{'yaw': round(v.yaw_pitch_roll()[0], 1), 'expr': f.expression(v), 'res': f.residuals(v)[0]}
                      for v in f.views]}


def mean_edits(readout, edits):
    """The mean of the read-out's rows and the fitter's edits, control by control (a control the read-out does not
    serve: the fitter's edit alone)."""
    out = dict(edits)
    for k, v in readout.items():
        n = f'face.adjust_{k}'
        out[n] = 0.5 * (float(v) + float(edits.get(n, 0.0)))
    return out


def shape_blend(T, readout, c):
    """The full shape plus, as E2 deltas on top, half the read-out's difference from the fitter's own control
    reading (the mean blend of the read-out and the fitter, on the full-shape head)."""
    G = setup()
    w = G['FM'].weights(c['z'])
    sums = {f'face.adjust_{k}': 0.5 * (float(v) - float(c['edits'].get(f'face.adjust_{k}', 0.0)))
            for k, v in readout.items()}
    return gap(T, G['M'].built(sums, shape=w)[G['idx']])


def person(job):
    pid, photos, script, state = job
    T = truth(pid, state)
    out = {'pid': pid, 'script': script, 'start': built_gap(T, {}), 'photos': []}
    photos = sorted(photos, key=lambda x: x['ref'])
    for ph in photos:
        r = {'ref': ph['ref'], 'yaw': ph['yaw'], 'expression': ph['expression'], 'flags': flags_of(ph),
             'readout_refused': ph.get('readout_refused')}
        r['a'] = built_gap(T, {f'face.adjust_{k}': v for k, v in (ph.get('readout') or {}).items()})
        try:
            if not TUNE:
                r['b'] = scored(T, fit_b(ph))
            r['c'] = scored(T, fit_c([ph]))
            if ph.get('readout'):                               # the read-out and the fitter together: their mean
                r['ac'] = built_gap(T, mean_edits(ph['readout'], r['c']['edits']))
        except Exception as e:                                  # noqa: BLE001
            r['error'] = f'{type(e).__name__}: {str(e)[:200]}'
        out['photos'].append(r)
    first = next((ph for ph in photos if ph.get('readout')), None)
    out['a_readout'] = built_gap(T, {f'face.adjust_{k}': v for k, v in ((first or {}).get('readout') or {}).items()})
    out['a_readout_ref'] = first['ref'] if first else None
    try:
        out['c_all'] = scored(T, fit_c(photos))
        if first:
            out['ac_all'] = built_gap(T, mean_edits(first['readout'], out['c_all']['edits']))
            out['shape_ac'] = shape_blend(T, first['readout'], out['c_all'])
    except Exception as e:                                      # noqa: BLE001
        out['c_all_error'] = f'{type(e).__name__}: {str(e)[:200]}'
    return out


def main():
    import numpy as np
    photos = {}
    for ln in open(PHOTOS):
        r = json.loads(ln)
        if r.get('found') and r.get('pts') and r.get('mp_pose'):
            photos.setdefault(r['pid'], []).append(r)
    jobs = []
    if TUNE:
        assert os.path.basename(TSTAGE.rstrip('/')) == 'stage_ra_trn', 'tuning uses the TRAIN block only'
        pids = sorted(p for p in photos if photos[p][0]['stage'] == 'stage_ra_trn')[T_FROM:T_TO]
        for p in pids:
            st = glob.glob(os.path.join(TSTAGE, 'blocks', '*', p, 'state.json'))[0]
            jobs.append((p, photos[p], None, st))
    else:
        script = {}
        for s in SCORES:
            for p, v in json.load(open(s))['people'].items():
                sc = v.get('script') or {}
                script[p] = {'valid': sc.get('valid'), 'shape': sc.get('shape')}
        for pk in PACKS:
            for p in np.load(pk + '.npz')['pids']:
                p = str(p)
                if p in photos:
                    jobs.append((p, photos[p], script.get(p), None))
    lim = int(os.environ.get('GATE_N', '0'))
    if lim:
        jobs = jobs[:lim]
    done = set()
    if os.path.isfile(OUT + '.jsonl'):
        done = {json.loads(ln)['pid'] for ln in open(OUT + '.jsonl')}
    jobs = [j for j in jobs if j[0] not in done]
    print('people', len(jobs), 'done', len(done), 'settings', {'sigma': C_SIGMA, 'K': C_K, 'outline': C_OUTLINE,
                                                               'cw': C_CW, 'op': C_OP}, flush=True)
    with mp.Pool(int(NPROC), maxtasksperchild=10) as pool, open(OUT + '.jsonl', 'a') as f:
        for k, r in enumerate(pool.imap_unordered(person, jobs)):
            f.write(json.dumps(r) + '\n')
            f.flush()
            if k % 10 == 0:
                print(k, r['pid'], flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
