"""Fitter gate (laptop, no Blender): the landmark reader on the reference photos of drawn dev / eval
people, once, into a cache (one JSON line per photo), with each photo's shot facts from the person's target.json
(yaw, pitch, expression) and the served face read-out (measure.face_points) on it: its rows or its refusal.
    <measure python> -I -B cache_photos.py TREE OUT.jsonl NPROC STAGE [STAGE ...]   (CACHE_MAX_PEOPLE=N: the first
    N people of each stage by folder name, e.g. a calibration sample of the train block)
STAGE: a data run's stage folder (blocks/<block>/<pid>/target.json, refs/<pid>/<ref>.png). OUT stays on D:
(readings of MetaHuman renders). Nothing here is a label: no grouping of the people is read."""
import glob
import json
import multiprocessing as mp
import os
import sys

TREE, OUT, NPROC, STAGES = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:]


def jobs():
    out = []
    cap = int(os.environ.get('CACHE_MAX_PEOPLE', '0'))
    for st in STAGES:
        tjs = sorted(glob.glob(os.path.join(st, 'blocks', '*', '*', 'target.json')))
        for tj in tjs[:cap] if cap else tjs:
            t = json.load(open(tj))
            pid = t['person_id']
            for s in t['shots']:
                v = s['slots']['camera.set_view']
                path = os.path.join(st, 'refs', pid, s['ref'] + '.png')
                if os.path.isfile(path):
                    out.append({'stage': os.path.basename(st.rstrip('/')), 'pid': pid, 'ref': s['ref'], 'path': path,
                                'yaw': v['yaw_deg'], 'pitch': v['pitch_deg'], 'roll': v['roll_deg'],
                                'expression': s.get('expression'), 'shot': s.get('pilot_name'),
                                'focal_mm': s['slots']['camera.set_lens']['focal_mm']})
    return out


_M = {}


def work(j):
    import numpy as np
    from PIL import Image
    if not _M:
        sys.path.insert(0, TREE)
        import scene_server.measure as M
        from scene_server.measure import mp as MP, pose as PO, readout as RO, expr_signal as XS, shape as S
        assets = os.environ.get('CHARGEN_MEASURE_ASSETS')
        if assets:
            for name in ('face_landmarker', 'segmenter'):
                old, sha = M.FROZEN[name]
                M.FROZEN[name] = (os.path.join(assets, 'models', 'mediapipe', os.path.basename(old)), sha)
        _M.update(m=MP.MediaPipe(segmenter=False), PO=PO, RO=RO, XS=XS, S=S)
    m, PO, RO, XS, S = _M['m'], _M['PO'], _M['RO'], _M['XS'], _M['S']
    r = dict(j)
    rgb = np.asarray(Image.open(j['path']).convert('RGB'))
    H, W = rgb.shape[:2]
    d = m.detect_tta9(rgb)
    r.update(W=W, H=H, found=bool(d is not None and d.get('found')))
    if d is None:
        return r
    r['pts'] = np.asarray(d['pts'], np.float64).round(3).tolist()
    r['sd_px'] = d['sd_px']
    r['mp_pose'] = d.get('pose')
    r['bs'] = {k: round(float(v), 4) for k, v in zip(d['bs_names'] or (), d['bs'] if d['bs'] is not None else ())}
    n = len(PO.model()[0])
    pts = np.asarray(d['pts'], np.float64)[:n]
    sol = PO.solve(pts, W, H)
    r['sol'] = None if sol is None else [float(x) for x in sol[:3]]
    # the served read-out's own tests, in its order (readout.face_points)
    why = None
    if not r['found']:
        why = 'no_face'
    elif float(np.ptp(pts, 0).max()) < PO.MIN_FACE_FRAC * H or sol is None:
        why = 'no_face'
    elif not RO.in_range(float(sol[0]), float(sol[1]), RO.table()):
        why = 'not_front'
    elif any(XS.flags(XS.values(d, S.measures_mm(d['pts'], 1.0)['eye_spacing'])).values()):
        why = 'not_rest'
    r['readout_refused'] = why
    if why is None:
        t = RO.table()
        e = RO.edits(pts, float(sol[0]), float(sol[1]), t)
        r['readout'] = {str(nm): round(float(np.clip(e[k], t['lo'][k], t['hi'][k])), 2)
                        for k, nm in enumerate(t['names']) if bool(t['served'][k])}
    return r


if __name__ == '__main__':
    J = jobs()
    done = set()
    if os.path.isfile(OUT):
        done = {(x['stage'], x['pid'], x['ref']) for x in map(json.loads, open(OUT))}
    J = [j for j in J if (j['stage'], j['pid'], j['ref']) not in done]
    print('photos to read', len(J), 'already cached', len(done), flush=True)
    with mp.Pool(NPROC, maxtasksperchild=100) as pool, open(OUT, 'a') as f:
        for k, r in enumerate(pool.imap_unordered(work, J, chunksize=2)):
            f.write(json.dumps(r) + '\n')
            f.flush()
            if k % 50 == 0:
                print(k, flush=True)
    print('done', flush=True)
