"""fit.4: measure.hair end to end through the measure service's own start (prepare: pins, the face-ID
guard, every MEASURE_MODULES body) on study photos, against hair_study.py's rows of the same photos.
Per photo: the service's reply (the read word, or its refusal), the body's signals against the study row's (the hat
class merged, as hair_read_eval.py reads them; max abs difference per key) and the read of the study row's signals with
the same constants. Prints the agreement and the read's hits against the true class (photos within the yaw limit).
CPU only (MediaPipe), no Blender.
    CHARGEN_MEASURE_ASSETS=<assets> <measure python> -I -B hair_read_check.py TREE PHOTOS.jsonl HS2.jsonl OUT.jsonl NPROC"""
import hashlib
import json
import multiprocessing as mp
import os
import sys

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
TREE = sys.argv[1]
_G = {}
TEXTURE = {'none': 'none', 'straight': 'loose', 'wavy': 'loose', 'curly': 'tight', 'coily': 'tight'}
CROP = ('fade_4c', 'twa_4c')         # fit.5: prim/hair.py's CROP


def setup():
    if not _G:
        sys.path.insert(0, os.path.join(TREE, 'scene_server'))
        import measure.service as SV
        from measure import hair_read_body as HB
        A = os.environ.get('CHARGEN_MEASURE_ASSETS')
        D = SV.prepare(A)
        _G.update(SV=SV, HB=HB, D=D)
    return _G


def study_signals(r, keys):
    m = 'sil2' in r and r['sil2'].get('status') == 'ok'
    s, t = (r['sil2'], r['tex2']) if m else (r['sil'], r['tex'])
    d = {k: s.get(k) for k in ('r_temple', 'r_ear', 'crown_h', 'scalp', 'below_chin', 'hair_area')}
    d.update({k: t.get(k) for k in t if k.startswith(('coh', 'hp', 'ori'))})
    d['forehead'] = r.get('forehead2' if m else 'forehead')
    d['top_hair'] = (r.get('top2' if m else 'top') or {}).get('hair')
    d['cens_bottom'] = 1.0 if s.get('cens_bottom') else 0.0
    d['brow_chin_u'] = s.get('brow_chin_u')
    d['cens_crown'] = 1.0 if s.get('cens_crown') else 0.0
    d['pitch'] = float(r['mp_pose'][1]) if r.get('mp_pose') else None
    return {k: d.get(k) for k in keys}


def one(job):
    ph, row = job
    G = setup()
    SV, HB, D = G['SV'], G['HB'], G['D']
    out = {k: ph.get(k) for k in ('stage', 'pid', 'ref')}
    out['truth'] = TEXTURE.get((ph.get('truth') or {}).get('group'))
    if out['truth'] == 'tight':                                   # fit.5: the read word of the true style
        out['truth'] = 'tight-crop' if (ph.get('truth') or {}).get('style') in CROP else 'tight-longer'
    with open(ph['path'], 'rb') as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    msg = {'name': 'measure.hair', 'images': {'image': [{'id': ph['ref'], 'kind': 'reference', 'path': ph['path'],
                                                          'sha256': sha}]}, 'args': {}, 'trusted': {}}
    try:
        rep = D.measure(msg)
        out['reply'] = rep['value']['texture']
        out['length'] = rep['value'].get('length')
        out['p'] = rep['log'].get('hair_read', {}).get('p')
        out['yaw'] = rep['log'].get('hair_read', {}).get('yaw_deg')
    except Exception as e:                    # noqa: BLE001 - the refusal or defect is the outcome
        out['reply'] = None
        out['refused'] = f'{type(e).__name__}: {e}'[:200]
    if row is not None and row.get('status') == 'ok' and row['sil'].get('status') == 'ok':
        c = HB.assets()
        ref = study_signals(row, c['keys'])
        out['study_read'] = HB.read(HB.probabilities(c, ref))[0]
        if out['study_read'] == 'tight':                          # fit.5: the length read of the study's signals
            cl = HB.assets_len()
            out['study_read'] = HB.LEN_WORDS[HB.length(cl, study_signals(row, cl['keys']))[0]][0]
        if out['reply'] is not None:
            import cv2
            import numpy as np
            img = SV.Image({'id': ph['ref'], 'kind': 'reference', 'sha256': sha}, open(ph['path'], 'rb').read())
            ctx = SV.Ctx(D, {})
            det = ctx.det(img)
            got = HB.signals(ctx.rgb(img), np.asarray(det['pts_plain'], np.float64), ctx.seg(img), cv2)
            diffs = {k: (abs(float(got[k]) - float(ref[k])) if got.get(k) is not None and ref.get(k) is not None
                         else (0.0 if got.get(k) is None and ref.get(k) is None else None)) for k in c['keys']}
            out['max_diff'] = max((v for v in diffs.values() if v is not None), default=0.0)
            out['missing_mismatch'] = [k for k, v in diffs.items() if v is None]
    return out


def main():
    PHOTOS, HS2, OUT, NPROC = sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
    rows = {}
    for ln in open(HS2):
        r = json.loads(ln)
        rows[(r['stage'], r['pid'], r['ref'])] = r
    jobs = [(p, rows.get((p['stage'], p['pid'], p['ref']))) for p in map(json.loads, open(PHOTOS))]
    with mp.get_context('spawn').Pool(NPROC) as pool, open(OUT, 'w') as f:
        res = []
        for r in pool.imap_unordered(one, jobs, chunksize=4):
            f.write(json.dumps(r) + '\n')
            res.append(r)
    read = [r for r in res if r['reply'] is not None]
    both = [r for r in read if r.get('study_read') is not None]
    agree = sum(r['reply'] == r['study_read'] for r in both)
    hit = sum(r['reply'] == r['truth'] for r in read if r['truth'] is not None)
    diffs = sorted(r.get('max_diff', 0.0) for r in both)
    print(f'photos {len(res)} | read {len(read)} refused {len(res) - len(read)} | with a study row {len(both)}: '
          f'service read = study read {agree}/{len(both)} | max signal diff median {diffs[len(diffs) // 2] if diffs else 0} '
          f'max {diffs[-1] if diffs else 0} | missing mismatches {sum(bool(r.get("missing_mismatch")) for r in both)} | '
          f'hits vs truth {hit}/{sum(r["truth"] is not None for r in read)}')
    for r in res:
        if r['reply'] is None or r.get('study_read') not in (None, r['reply']):
            print(' ', r['stage'], r['pid'], r['ref'], 'reply', r['reply'], 'study', r.get('study_read'),
                  r.get('refused', '')[:120], r.get('p'))


if __name__ == '__main__':
    main()
