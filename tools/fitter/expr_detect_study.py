"""The fitter round, face_fit's own expression read: per cached photo, the two picture-only signals the
tool can use to tell a photo at rest from one that shows an expression, beside the photo's true expression (the
shot's, from the cache; used only to count hits, misses and false alarms, never by the tool):
  xs     the served expression tests (expr_signal.py: lip gap, mouth-smile score, blink score) and their flags
  fit    the photo fitter's own read: one free fit of the photo (expression fitted, no region left out, the served
         calibration and sigma), its expression rows' strengths (top 3) and their sum
Numeric, no Blender. Output holds readings of MetaHuman renders: D: only, never git.
    <measure python> -I -B expr_detect_study.py TREE PHOTOS.jsonl OUT.jsonl NPROC
"""
import json
import multiprocessing as mp
import os
import sys

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
TREE, PHOTOS, OUT, NPROC = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
FITM = os.path.join(os.environ.get('CHARGEN_FITTER_DIR') or '/data/chargen_data/agent_tmp/fitter/model', 'fit_model_v2.npz')
CALIB = os.path.join(os.environ.get('CHARGEN_FITTER_DIR') or '/data/chargen_data/agent_tmp/fitter/model', 'reader_calib_v1.npz')
_G = {}


def setup():
    if not _G:
        sys.path.insert(0, TREE)
        import numpy as np
        from scene_server.measure import photo_fit as PF, expr_signal as XS, shape as S
        _G.update(np=np, PF=PF, XS=XS, S=S, FM=PF.FitModel(FITM), CAL=PF.Calibration(CALIB))
    return _G


def one(ph):
    G = setup()
    np, PF, XS, S = G['np'], G['PF'], G['XS'], G['S']
    pts = np.asarray(ph['pts'], np.float64)
    det = {'pts': pts, 'bs_names': list(ph['bs']), 'bs': list(ph['bs'].values())}
    xv = XS.values(det, S.measures_mm(pts, 1.0)['eye_spacing'])
    row = {'stage': ph['stage'], 'pid': ph['pid'], 'ref': ph['ref'], 'expression': ph['expression'], 'yaw': ph['yaw'],
           'pitch': ph.get('pitch'), 'shot': ph.get('shot'), 'xs': {k: round(v, 4) for k, v in xv.items()},
           'xs_flags': XS.flags(xv)}
    yaw0 = -ph['mp_pose'][0] if ph.get('mp_pose') else 0.0
    try:
        f = PF.fit_photos(G['FM'], [{'pts': pts, 'W': ph['W'], 'H': ph['H'], 'yaw0': yaw0, 'rest': False}],
                          calib=G['CAL'])
        v = f.views[0]
        e = np.asarray(v.e, np.float64)
        names = G['FM'].expr_rows
        order = np.argsort(-e)
        row['fit'] = {'top': [[names[i], round(float(e[i]), 3)] for i in order[:3]],
                      'sum': round(float(e.sum()), 3),
                      'sum_no_blink': round(float(sum(e[i] for i, n in enumerate(names) if not n.startswith('blink'))), 3),
                      'mouth_pct': f.residuals(v)[0].get('mouth'), 'yaw_fit': round(v.yaw_pitch_roll()[0], 1)}
    except Exception as ex:                                   # noqa: BLE001
        row['error'] = f'{type(ex).__name__}: {str(ex)[:200]}'
    return row


def main():
    rows = [json.loads(ln) for ln in open(PHOTOS)]
    rows = [r for r in rows if r.get('found') and r.get('pts') and r.get('bs')]
    print('photos', len(rows), flush=True)
    with mp.Pool(NPROC) as pool, open(OUT, 'x') as f:
        for k, r in enumerate(pool.imap_unordered(one, rows, chunksize=4)):
            f.write(json.dumps(r) + '\n')
            if k % 100 == 0:
                print(k, flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
