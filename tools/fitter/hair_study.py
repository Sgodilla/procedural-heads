"""The fitter round, Phase 1b: picture-only hair signals of one photo, for a hair read-out the model calls
and copies (style group / length / curl, colour and grey share). Per photo, beside the person's true hair (the
target's hair.grow_style and hair.set_colour; used only to count hits, never by the read):
  silhouette  scene_server/measure/hair.measure (face units: r_temple, r_ear, crown_h, scalp, below_chin, hair_area,
              censoring flags) + top shares + visible forehead
  texture     orientation coherence of the structure tensor over the eroded hair class at a fixed face scale
              (u = 300 px temple to temple) and three smoothing scales; the high-pass contrast of log luminance
  colour      linear RGB of the darkest 10 % / the median of the hair pixels, the face-skin median, the brightest
              and least coloured share (grey strands), and the sclera-free lum ratios
Numeric, CPU only, no Blender. The output holds readings of MetaHuman renders: D: only, never git.
    <measure python> -I -B hair_study.py TREE PHOTOS.jsonl OUT.jsonl NPROC
PHOTOS rows: {stage, pid, ref, path, yaw, truth: {...}} (one per photo)."""
import json
import multiprocessing as mp
import os
import sys

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
TREE = sys.argv[1]
_G = {}


def setup():
    if not _G:
        sys.path.insert(0, TREE)
        import cv2
        import numpy as np
        import scene_server.measure as SM
        from scene_server.measure import mp as MP, hair as MH
        A = os.environ.get('CHARGEN_MEASURE_ASSETS')
        if A:       # service.repoint_assets: paths only, the pinned sha256 stays
            for name in ('face_landmarker', 'segmenter'):
                path, sha = SM.FROZEN[name]
                SM.FROZEN[name] = (os.path.join(A, 'models', 'mediapipe', os.path.basename(path)), sha)
        cv2.setNumThreads(1)
        _G.update(cv2=cv2, np=np, MH=MH, M=MP.MediaPipe(segmenter=True), pose=MP.pose_from_R)
    return _G


def lin(np, rgb8):
    c = rgb8 / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def texture(G, rgb, P, cm):
    cv2, np, MH = G['cv2'], G['np'], G['MH']
    u = float(np.linalg.norm(P[MH.TEMPLE[0]] - P[MH.TEMPLE[1]]))
    s = 300.0 / max(u, 1.0)
    g = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32), None, fx=s, fy=s,
                   interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    m = cv2.resize((cm == 1).astype(np.uint8), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
    m = cv2.erode(m, np.ones((9, 9), np.uint8)) > 0
    out = {'u_px': round(u, 1), 'scale': round(s, 3), 'tex_px': int(m.sum())}
    if m.sum() < 50:
        return out
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    for sig in (1.5, 3.0, 6.0, 12.0, 24.0):
        J11, J22, J12 = (cv2.GaussianBlur(a, (0, 0), sig) for a in (gx * gx, gy * gy, gx * gy))
        c = np.sqrt((J11 - J22) ** 2 + 4 * J12 ** 2) / np.maximum(J11 + J22, 1e-3)
        out[f'coh{sig:g}'] = round(float(np.median(c[m])), 4)
    lg = np.log(g + 4.0)
    for sig in (1.5, 4.0):
        hp = lg - cv2.GaussianBlur(lg, (0, 0), sig)
        out[f'hp{sig:g}'] = round(float(np.median(np.abs(hp[m]))), 5)
    # the dominant orientation's spread over the hair (straight hair: one direction locally and smooth over the head)
    J11, J22, J12 = (cv2.GaussianBlur(a, (0, 0), 6.0) for a in (gx * gx, gy * gy, gx * gy))
    th = 0.5 * np.arctan2(2 * J12, J11 - J22)
    z = np.exp(2j * th)
    for big in (10.0, 20.0, 40.0):
        zs = cv2.GaussianBlur(z.real.astype(np.float32), (0, 0), big) + 1j * cv2.GaussianBlur(
            z.imag.astype(np.float32), (0, 0), big)
        out[f'ori{big:g}'] = round(float(np.median(np.abs(zs)[m])), 4)
    return out


def colour(G, rgb, cm):
    cv2, np = G['cv2'], G['np']
    k = np.ones((5, 5), np.uint8)
    hm = cv2.erode((cm == 1).astype(np.uint8), k) > 0
    sm = cv2.erode((cm == 3).astype(np.uint8), k) > 0
    out = {'hair_px': int(hm.sum()), 'skin_px': int(sm.sum())}
    if hm.sum() < 200 or sm.sum() < 200:
        return out
    L = lin(np, rgb.astype(np.float64))
    hp, sp = L[hm], L[sm]
    W = np.array([0.2126, 0.7152, 0.0722])
    lum = hp @ W
    dark = lum < np.percentile(lum, 10)
    chroma = (hp.max(1) - hp.min(1)) / np.maximum(hp.max(1), 1e-4)
    d0 = float(np.median(lum[dark]))
    out.update(dark=[round(float(x), 5) for x in np.median(hp[dark], 0)],
               med=[round(float(x), 5) for x in np.median(hp, 0)],
               p90=[round(float(x), 5) for x in np.percentile(hp, 90, axis=0)],
               skin=[round(float(x), 5) for x in np.median(sp, 0)],
               grey3=round(float(((lum > 3.0 * d0) & (chroma < 0.35)).mean()), 4),
               grey5=round(float(((lum > 5.0 * d0) & (chroma < 0.25)).mean()), 4),
               chroma_med=round(float(np.median(chroma)), 4),
               chroma_dark=round(float(np.median(chroma[dark])), 4),
               lum_p50_over_dark=round(float(np.median(lum) / max(d0, 1e-5)), 3),
               lum_p90_over_dark=round(float(np.percentile(lum, 90) / max(d0, 1e-5)), 3))
    return out


def forehead(G, P, cm):
    np, MH = G['np'], G['MH']
    u = float(np.linalg.norm(P[MH.TEMPLE[0]] - P[MH.TEMPLE[1]]))
    xm = float(np.mean(P[list(MH.MID), 0]))
    yb = float(np.mean(P[list(MH.BROW), 1]))
    x0, x1 = int(round(xm - 0.2 * u)), int(round(xm + 0.2 * u)) + 1
    sub = cm[:max(int(round(yb)), 0), max(0, x0):x1] == 3
    if not sub.any():
        return 0.0
    rows = np.where(sub.mean(1) > 0.5)[0]
    top = float(rows.min()) if len(rows) else float(np.where(sub.any(1))[0].min())
    return round((yb - top) / max(u, 1.0), 4)


def one(ph):
    try:
        return _one(ph)
    except Exception as e:      # one bad photo never stops the study
        return {**{k: ph.get(k) for k in ('stage', 'pid', 'ref', 'truth', 'split')}, 'status': f'error: {e!r}'[:300]}


def _one(ph):
    G = setup()
    cv2, np, MH, M = G['cv2'], G['np'], G['MH'], G['M']
    row = {k: ph.get(k) for k in ('stage', 'pid', 'ref', 'yaw', 'expression', 'truth', 'split')}
    bgr = cv2.imread(ph['path'])
    if bgr is None:
        row['status'] = 'unreadable'
        return row
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    det = M.detect(rgb)
    if det is None:
        row['status'] = 'no_face'
        return row
    cm = M.segment(rgb)
    P = det['pts']
    sil = MH.measure(P, cm, cv2)
    row['status'] = 'ok'
    row['size'] = [int(rgb.shape[1]), int(rgb.shape[0])]
    row['mp_pose'] = [round(v, 2) for v in G['pose'](det['mat'][:3, :3])] if det.get('mat') is not None else None
    row['sil'] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in sil.items()}
    row['top'] = MH.top_shares(P, cm) if sil.get('status') == 'ok' else None
    row['forehead'] = forehead(G, P, cm)
    row['tex'] = texture(G, rgb, P, cm)
    row['col'] = colour(G, rgb, cm)
    # v2: the segmenter's "others" (hat) class counted as hair (dark coily hair often reads as hat: api.json hair_guards)
    cm2 = cm.copy()
    cm2[cm2 == 5] = 1
    row['others_px'] = int((cm == 5).sum())
    if row['others_px']:
        sil2 = MH.measure(P, cm2, cv2)
        row['sil2'] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in sil2.items()}
        row['top2'] = MH.top_shares(P, cm2) if sil2.get('status') == 'ok' else None
        row['forehead2'] = forehead(G, P, cm2)
        row['tex2'] = texture(G, rgb, P, cm2)
        row['col2'] = colour(G, rgb, cm2)
    return row


def main():
    PHOTOS, OUT, NPROC = sys.argv[2], sys.argv[3], int(sys.argv[4])
    rows = [json.loads(ln) for ln in open(PHOTOS)]
    done = set()
    if os.path.exists(OUT):
        done = {(r['stage'], r['pid'], r['ref']) for r in map(json.loads, open(OUT))}
    todo = [r for r in rows if (r['stage'], r['pid'], r['ref']) not in done]
    print(f'photos {len(rows)} done {len(done)} todo {len(todo)}', flush=True)
    with mp.get_context('spawn').Pool(NPROC) as pool, open(OUT, 'a') as f:
        for i, r in enumerate(pool.imap_unordered(one, todo, chunksize=4)):
            f.write(json.dumps(r) + '\n')
            if i % 100 == 0:
                f.flush()
                print(i, flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
