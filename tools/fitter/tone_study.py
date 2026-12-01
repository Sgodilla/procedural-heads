"""Skin tone class from a photo, robust to exposure (the fitter round, 29 Nov 2026, after GATE C's photo check: the raw
cheek L* rule chose T1_light on a brightly lit portrait). Laptop, measure python, no Blender. Evaluation only.

Per photo of a drawn person (neutral, |yaw| <= 30, the reader's cached points): the cheeks' and the eye whites'
(colour_body.sclera_mask) median linear RGB, as rendered and with the exposure scaled by GAINS (linear RGB x gain,
clipped at 1: a brighter or darker light, blown highlights included). Features:
  L       the cheek L* (the old rule)
  ita     the cheek ITA (atan((L - 50) / b))
  hue     the cheek hue angle atan2(b, a)
  sclera  log(Y_cheek / Y_sclera): the skin's luminance against the photo's own white reference (the eye whites)
Rule per feature: the nearest of the four tone classes' TRAIN medians (gain 1). Accuracy (share of photos whose class
is the drawn one) on TRAIN (fit) and on dev + eval (test), per gain.

    <measure python> -I -B tone_study.py TREE OUT.json NPROC TRAIN_PHOTOS.jsonl TEST_PHOTOS.jsonl STAGE [STAGE ...]
STAGE folders give each person's drawn tone (target.json skin calls). Outputs: D: only (readings of MetaHuman renders).
"""
import glob
import json
import math
import multiprocessing as mp
import os
import sys

TREE, OUT, NPROC, TRAIN, TEST = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
STAGES = sys.argv[6:]
GAINS = (0.6, 1.0, 1.6, 2.5)
TONES = ('T1_light', 'T2_medium', 'T3_tan', 'T4_deep')
FEATS = ('L', 'ita', 'hue', 'sclera')
_M = {}


def tones():
    out = {}
    for st in STAGES:
        for tj in glob.glob(os.path.join(st, 'blocks', '*', '*', 'target.json')):
            t = json.load(open(tj))
            for name, a in (t.get('skin') or {}).get('calls') or []:
                if name == 'skin.set_tone':
                    out[t['person_id']] = a['tone']
    return out


def work(job):
    import numpy as np
    from PIL import Image
    if not _M:
        sys.path.insert(0, TREE)
        import scene_server.measure as M
        from scene_server.measure import mp as MP, colour as CO, colour_body as CB, lab as LAB
        assets = os.environ.get('CHARGEN_MEASURE_ASSETS')
        if assets:
            for name in ('face_landmarker', 'segmenter'):
                old, sha = M.FROZEN[name]
                M.FROZEN[name] = (os.path.join(assets, 'models', 'mediapipe', os.path.basename(old)), sha)
        _M.update(m=MP.MediaPipe(segmenter=True), CO=CO, CB=CB, LAB=LAB)
    m, CO, CB, LAB = _M['m'], _M['CO'], _M['CB'], _M['LAB']
    rgb = np.asarray(Image.open(job['path']).convert('RGB'))
    pts = np.asarray(job['pts'], np.float64)
    cm = m.segment(rgb)
    lin = LAB.u8_to_lin(rgb)
    out = {'pid': job['pid'], 'ref': job['ref'], 'set': job['set'], 'feats': {}}
    scl = CB.sclera_mask(pts, rgb.shape[:2])
    for g in GAINS:
        lg = np.clip(lin * g, 0.0, 1.0)
        ch = CO.skin_colour(lin=lg, pts=pts, cm=cm, min_px=200)['regions'].get('cheek')
        sc = LAB.stats(lg[scl], min_px=60)
        if ch is None:
            continue
        L, a, b = ch['L'], ch['a'], ch['b']
        f = {'L': L, 'ita': math.degrees(math.atan2(L - 50.0, max(b, 1e-3))), 'hue': math.degrees(math.atan2(b, a))}
        if sc is not None:
            yc = float(LAB.luminance(np.asarray(ch['median_rgb'])))
            ys = float(LAB.luminance(np.asarray(sc['median_rgb'])))
            if yc > 0 and ys > 0:
                f['sclera'] = math.log(yc / ys)
        out['feats'][str(g)] = f
    return out


def main():
    import statistics
    tone_of = tones()
    jobs = []
    for path, set_ in ((TRAIN, 'train'), (TEST, 'test')):
        for ln in open(path):
            r = json.loads(ln)
            if not (r.get('found') and r.get('pts') and r.get('expression') == 'neutral'):
                continue
            if abs(float(r.get('yaw') or 0.0)) > 30 or r['pid'] not in tone_of:
                continue
            if set_ == 'train' and r.get('stage') != 'stage_ra_trn':
                continue
            if set_ == 'test' and r.get('stage') == 'stage_ra_trn':
                continue
            jobs.append({'pid': r['pid'], 'ref': r['ref'], 'path': r['path'], 'pts': r['pts'], 'set': set_})
    print('photos', {s: sum(j['set'] == s for j in jobs) for s in ('train', 'test')}, flush=True)
    rows = []
    with mp.Pool(NPROC, maxtasksperchild=50) as pool:
        for k, r in enumerate(pool.imap_unordered(work, jobs, chunksize=2)):
            rows.append(r)
            if k % 100 == 0:
                print(k, flush=True)
    cen = {}
    for f in FEATS:
        cen[f] = {}
        for t in TONES:
            xs = [r['feats']['1.0'][f] for r in rows if r['set'] == 'train' and tone_of[r['pid']] == t
                  and f in r['feats'].get('1.0', {})]
            cen[f][t] = statistics.median(xs) if xs else None
    acc = {}
    for s in ('train', 'test'):
        for g in GAINS:
            for f in FEATS:
                n = ok = 0
                for r in rows:
                    v = r['feats'].get(str(g), {}).get(f)
                    if r['set'] != s or v is None:
                        continue
                    pick = min((t for t in TONES if cen[f][t] is not None), key=lambda t: abs(v - cen[f][t]))
                    n += 1
                    ok += pick == tone_of[r['pid']]
                acc[f'{s} gain {g} {f}'] = [ok, n]
    res = {'centres': cen, 'accuracy': acc, 'gains': GAINS, 'photos': len(rows)}
    json.dump({'summary': res, 'rows': rows}, open(OUT, 'w'))
    print(json.dumps(cen, indent=1))
    for k, (ok, n) in acc.items():
        print(k, f'{ok}/{n}', round(ok / n, 3) if n else None)


if __name__ == '__main__':
    main()
