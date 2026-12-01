"""face_fit's own expression read: the all-photos fit of each person under one REST/MOUTH policy, scored
as gate.py scores (c): the seen-face gap of the fitted full shape to the TRUE head (g3, mm, reward v3's points), and
the full shape plus half the read-out's difference ('shape_ac', gate.py's shape_blend).
Policies (per photo: is it held at rest, is its mouth left out):
  true      the scripted solver's plan (families_r3a.face_fit_plan): the shot's TRUE expression (reference only)
  xs        gate.py (c) = GATE C: the served expression tests (expr_signal flags) on the picture
  served    the tool itself: face_fit_body.auto_read on the picture (what measure.face_fit now does by default)
  xs_in     as xs, but a posed photo keeps its mouth (its expression fitted)
  free      no photo held at rest; the mouth left out where xs flags a smile or parted lips
  xsfit:T   xs, or the fitter's own free-fit read (strongest non-blink row >= T; DET.jsonl from expr_detect_study.py)
TRAIN people (truth from their state) choose; dev + eval (the rl0 truth packs) only check. Numeric, no Blender.
Outputs hold mm against true heads: D: only, never git.
    <measure python> -I -B auto_gate.py TREE PHOTOS.jsonl OUT.jsonl NPROC POLICY --train STAGE FROM TO [DET.jsonl]
    <measure python> -I -B auto_gate.py TREE PHOTOS.jsonl OUT.jsonl NPROC POLICY --packs [DET.jsonl]
"""
import glob
import hashlib
import json
import multiprocessing as mp
import os
import sys

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
TREE, PHOTOS, OUT, NPROC, POLICY, MODE = sys.argv[1:7]
FITM = os.path.join(os.environ.get('CHARGEN_FITTER_DIR') or '/data/chargen_data/agent_tmp/fitter/model', 'fit_model_v2.npz')
CALIB = os.path.join(os.environ.get('CHARGEN_FITTER_DIR') or '/data/chargen_data/agent_tmp/fitter/model', 'reader_calib_v1.npz')
START = '/data/chargen_data/agent_tmp/r3b/b/stage_ra_dev/pool/pool_mean_state.json'
PACKS = ('/data/chargen_data/agent_tmp/rl0/truth_ra1_dev', '/data/chargen_data/agent_tmp/rl0/truth_ra1_eval')
if MODE == '--train':
    TSTAGE, T_FROM, T_TO = sys.argv[7], int(sys.argv[8]), int(sys.argv[9])
    DETF = sys.argv[10] if len(sys.argv) > 10 else ''
else:
    DETF = sys.argv[7] if len(sys.argv) > 7 else ''
_G = {}


def setup():
    if _G:
        return _G
    sys.path.insert(0, os.path.join(TREE, 'tools', 'rl0'))
    sys.path.insert(0, TREE)
    import numpy as np
    import rl0_lib as RL
    from runner import reward_v3 as RW
    from scene_server.measure import photo_fit as PF, face_fit_body as FB
    from scene_server.measure import expr_signal as XS, shape as S
    M = RL.FaceModel(TREE, START, {})
    packs = {}
    if MODE == '--packs':
        for p in PACKS:
            doc, z = RL.load_pack(p)
            assert doc['start_sha256'] == M.start_sha256
            names = [str(n) for n in z['region_names']]
            regs = {n: z['region_seen'] == i for i, n in enumerate(names) if (z['region_seen'] == i).any()}
            for i, pid in enumerate(z['pids']):
                packs[str(pid)] = (z['rt_seen'][i], regs, [int(x) for x in z['fv']])
    sets, rid, rnames = M.point_sets()
    idx = sets['seen']
    regs0 = {n: rid['seen'] == i for i, n in enumerate(rnames) if (rid['seen'] == i).any()}
    fv = RW.front_axes(M.built({})[idx])
    det = {}
    if DETF:
        for ln in open(DETF):
            r = json.loads(ln)
            det[(r['pid'], r['ref'])] = r
    _G.update(np=np, RL=RL, RW=RW, PF=PF, FB=FB, XS=XS, S=S, M=M, packs=packs, idx=idx, regs0=regs0, fv=fv,
              FM=PF.FitModel(FITM), CAL=PF.Calibration(CALIB), det=det)
    return _G


def truth(pid, state=None):
    G = setup()
    if pid in G['packs']:
        return G['packs'][pid]
    sha = hashlib.sha256(open(state, 'rb').read()).hexdigest()
    M = G['RL'].FaceModel(TREE, START, {pid: (state, sha)})
    return M.person(pid)[G['idx']], G['regs0'], G['fv']


def gap(T, pts):
    G = setup()
    rt, regs, fv = T
    s = G['RW'].shape_numbers(pts, rt, fv, regs)
    return {'g3': round(s['g3'], 4), 'regions': {k: round(v, 4) for k, v in s['regions'].items()}}


def xs_flags(ph):
    G = setup()
    np = G['np']
    pts = np.asarray(ph['pts'], np.float64)
    d = {'pts': pts, 'bs_names': list(ph['bs']), 'bs': list(ph['bs'].values())}
    return G['XS'].flags(G['XS'].values(d, G['S'].measures_mm(pts, 1.0)['eye_spacing']))


def plan(ph):
    """(rest, mouth_out, posed) of one photo under POLICY."""
    G = setup()
    if POLICY == 'true':
        posed = ph['expression'] != 'neutral'
        return not posed, posed, posed
    if POLICY == 'served':
        a = G['FB'].auto_read({'pts': ph['pts'], 'bs_names': list(ph['bs']), 'bs': list(ph['bs'].values())})
        return a['rest'], a['mouth_out'], not a['rest']
    fl = xs_flags(ph)
    mouth = fl['smile'] or fl['lips_apart']
    anyf = any(fl.values())
    if POLICY == 'xs':
        return not anyf, mouth, anyf
    if POLICY == 'xs_in':
        return not anyf, False, anyf
    if POLICY == 'free':
        return False, mouth, anyf
    if POLICY.startswith('xsfit:'):
        t = float(POLICY.split(':')[1])
        d = G['det'].get((ph['pid'], ph['ref']))
        nb = max([v for n, v in (d or {}).get('fit', {}).get('top', []) if not n.startswith('blink')] or [0.0])
        posed = anyf or nb >= t
        return not posed, mouth or (nb >= t), posed
    raise SystemExit(f'unknown policy {POLICY}')


def person(job):
    pid, photos, state = job
    G = setup()
    np, PF, FM = G['np'], G['PF'], G['FM']
    T = truth(pid, state)
    photos = sorted(photos, key=lambda x: x['ref'])
    rows, per = [], []
    for ph in photos:
        if abs(ph['mp_pose'][0]) > 60.0:                 # the tool refuses it; the fit goes on without it
            continue
        rest, mouth, posed = plan(ph)
        rows.append({'pts': ph['pts'], 'W': ph['W'], 'H': ph['H'], 'yaw0': -ph['mp_pose'][0], 'rest': rest,
                     'exclude': ('mouth',) if mouth else ()})
        per.append({'ref': ph['ref'], 'expression': ph['expression'], 'yaw': ph['yaw'], 'rest': rest, 'mouth_out': mouth,
                    'posed_read': posed})
    out = {'pid': pid, 'policy': POLICY, 'photos': per, 'start': gap(T, G['M'].built({})[G['idx']])}
    if not rows:
        out['error'] = 'no photo within 60 deg'
        return out
    f = PF.fit_photos(FM, rows, calib=G['CAL'])
    z = np.zeros(FM.K)
    z[:len(f.z)] = f.z
    w = FM.weights(z)
    out['shape'] = gap(T, G['M'].built({}, shape=w)[G['idx']])
    first = next((ph for ph in photos if ph.get('readout')), None)
    if first:
        edits = FM.controls(z)
        sums = {f'face.adjust_{k}': 0.5 * (float(v) - float(edits.get(f'face.adjust_{k}', 0.0)))
                for k, v in first['readout'].items()}
        out['shape_ac'] = gap(T, G['M'].built(sums, shape=w)[G['idx']])
    return out


def main():
    import numpy as np
    photos = {}
    for ln in open(PHOTOS):
        r = json.loads(ln)
        if r.get('found') and r.get('pts') and r.get('mp_pose') and r.get('bs'):
            photos.setdefault(r['pid'], []).append(r)
    jobs = []
    if MODE == '--train':
        assert os.path.basename(TSTAGE.rstrip('/')) == 'stage_ra_trn', 'choices use the TRAIN block only'
        pids = sorted(p for p in photos if photos[p][0]['stage'] == 'stage_ra_trn')[T_FROM:T_TO]
        for p in pids:
            st = glob.glob(os.path.join(TSTAGE, 'blocks', '*', p, 'state.json'))[0]
            jobs.append((p, photos[p], st))
    else:
        for pk in PACKS:
            for p in np.load(pk + '.npz')['pids']:
                if str(p) in photos:
                    jobs.append((str(p), photos[str(p)], None))
    print('people', len(jobs), 'policy', POLICY, flush=True)
    with mp.Pool(int(NPROC), maxtasksperchild=20) as pool, open(OUT, 'x') as f:
        for k, r in enumerate(pool.imap_unordered(person, jobs)):
            f.write(json.dumps(r) + '\n')
            f.flush()
    print('done', flush=True)


if __name__ == '__main__':
    main()
