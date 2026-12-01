"""hair (extent part): E3's hair-silhouette measures of one image, in face units (u = the MediaPipe face width at the
temple row). measure() is design/primitives/e3_hair/e3_obs.py measure() copied verbatim (the same code read R0's real
photos, the DiffLocks renders and the E3 renders); top_shares() is e3_segtop.top_shares on given points and mask.
The measure service does not import design/ code; e10_parity.py checks this copy against e3_obs on the same arrays.

  r = extent(M, rgb)                  # M = mp.MediaPipe; segmenter mask + plain-pass points -> measure() + top shares
  r = measure(P, cm, cv2)             # any category mask: the segmenter's, or a render's truth mask (objindex.py)
Keys: r_temple, r_ear, crown_h, scalp, below_chin, hair_area (+ censoring flags, u_px, eye_tilt_deg). Deferred
(BUILD_PLAN s1.5): curl_class (GPU VLM only), mm units (face units here), length_class.
"""
import math

import numpy as np

TEMPLE = (162, 389)
EAR = (234, 454)
BROW = (70, 63, 105, 66, 107, 336, 296, 334, 293, 300)
MID = (10, 151, 9, 8, 168, 6)
IRIS = (468, 473)
CHIN = 152
OVAL = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149,
        150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)
OUT = 255
MEASURES = ('r_temple', 'r_ear', 'crown_h', 'scalp', 'below_chin', 'hair_area')



def measure(P, cm, cv2):
    """Measures from 478 landmark pixels P (x, y) and the category mask cm (H, W); module docstring."""
    H, W = cm.shape
    pad = int(round(0.35 * max(H, W)))
    cmp_ = cv2.copyMakeBorder(cm, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=OUT)
    Q = P + pad
    a, b = Q[IRIS[0]], Q[IRIS[1]]
    th = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    if abs(th) > 90:
        th -= math.copysign(180.0, th)
    c = 0.5 * (a + b)
    M = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), th, 1.0)
    Hp, Wp = cmp_.shape
    m = cv2.warpAffine(cmp_, M, (Wp, Hp), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=OUT)
    Q = Q @ M[:, :2].T + M[:, 2]
    out = {'status': 'ok', 'eye_tilt_deg': round(th, 2)}
    xl_t, xr_t = sorted((Q[TEMPLE[0], 0], Q[TEMPLE[1], 0]))
    xl_e, xr_e = sorted((Q[EAR[0], 0], Q[EAR[1], 0]))
    u = xr_t - xl_t
    out['u_px'] = round(float(u), 1)
    if u < 20:
        out['status'] = 'tiny_face'
        return out
    xm = float(np.mean(Q[list(MID), 0]))
    y_t = float(np.mean(Q[list(TEMPLE), 1]))
    y_e = float(np.mean(Q[list(EAR), 1]))
    y_b = float(np.mean(Q[list(BROW), 1]))
    y_c = float(Q[CHIN, 1])
    out['mid_offset'] = round((xm - 0.5 * (xl_t + xr_t)) / u, 4)
    # rows relative to the brow line (0) and the chin (1): where the two width rows sit on this face
    out['t_temple'] = round((y_t - y_b) / max(y_c - y_b, 1e-6), 4)
    out['t_ear'] = round((y_e - y_b) / max(y_c - y_b, 1e-6), 4)
    out['brow_chin_u'] = round((y_c - y_b) / u, 4)
    # main hair: components of the hair class reaching into the head zone
    hair = (m == 1).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(hair, connectivity=8)
    x0, x1 = int(max(0, xm - 1.3 * u)), int(min(Wp, xm + 1.3 * u))
    y0, y1 = int(max(0, y_b - 1.6 * u)), int(min(Hp, y_c + 0.3 * u))
    zone = lab[y0:y1, x0:x1]
    cnt = np.bincount(zone.ravel(), minlength=n)
    keep = np.zeros(n, bool)
    keep[1:] = cnt[1:] >= max(20, int(0.0005 * u * u))
    main = keep[lab]
    # skin: only the components that hold a face point (forehead, nose bridge, cheeks), not skin-coloured background
    sk = ((m == 2) | (m == 3)).astype(np.uint8)
    ns, slab = cv2.connectedComponents(sk, connectivity=8)
    seeds = [slab[int(round(Q[i, 1])), int(round(Q[i, 0]))] for i in (151, 9, 6, 50, 280, 1)
             if 0 <= int(round(Q[i, 1])) < Hp and 0 <= int(round(Q[i, 0])) < Wp]
    sk_keep = np.zeros(ns, bool)
    for s_ in seeds:
        if s_ > 0:
            sk_keep[s_] = True
    skin = sk_keep[slab]
    infr = m != OUT
    out['hair_px'] = int(main.sum())
    oval = Q[list(OVAL)].astype(np.float32).reshape(-1, 1, 2)
    face_area = float(abs(cv2.contourArea(oval)))
    out['hair_area'] = round(out['hair_px'] / max(face_area, 1.0), 4)

    def width(yr, xl, xr):
        band = max(1, int(round(0.03 * u)))
        rows = range(max(0, int(round(yr)) - band), min(Hp, int(round(yr)) + band + 1))
        L, R, cl, cr = [], [], False, False
        for y in rows:
            xs = np.flatnonzero(main[y])
            lft = xs[xs < xm]
            rgt = xs[xs > xm]
            el = (xm - lft.min()) if lft.size else 0.0
            er = (rgt.max() - xm) if rgt.size else 0.0
            L.append(max(el, xm - xl))
            R.append(max(er, xr - xm))
            if lft.size and (lft.min() == 0 or not infr[y, lft.min() - 1]):
                cl = True
            if rgt.size and (rgt.max() >= Wp - 1 or not infr[y, rgt.max() + 1]):
                cr = True
        return (float(np.median(L)) + float(np.median(R))) / max(xr - xl, 1e-6), cl or cr

    out['r_temple'], out['cens_temple'] = width(y_t, xl_t, xr_t)
    out['r_ear'], out['cens_ear'] = width(y_e, xl_e, xr_e)
    out['r_temple'] = round(out['r_temple'], 4)
    out['r_ear'] = round(out['r_ear'], 4)
    # head top in the central columns (main hair or skin above the brow line)
    cx0, cx1 = int(round(xm - 0.5 * u)), int(round(xm + 0.5 * u)) + 1
    top = None
    cens_top = False
    yb = int(round(y_b))
    sub = (main[:yb, cx0:cx1] | skin[:yb, cx0:cx1])
    if sub.any():
        colany = sub.any(0)
        first = np.argmax(sub, axis=0)
        ffr = np.argmax(infr[:yb, cx0:cx1], axis=0)
        top = int(first[colany].min())
        cens_top = bool(((first - ffr) <= 1)[colany].any())
    if top is not None:
        out['crown_h'] = round((y_b - top) / u, 4)
        out['cens_crown'] = cens_top
        ys0 = top
        ys1 = int(round(top + 0.35 * (y_b - top))) + 1
        sx0, sx1 = int(round(xm - 0.35 * u)), int(round(xm + 0.35 * u)) + 1
        hh = int(main[ys0:ys1, sx0:sx1].sum())
        ss = int(skin[ys0:ys1, sx0:sx1].sum())
        out['scalp'] = round(ss / (hh + ss), 4) if hh + ss >= 10 else None
    else:
        out['crown_h'] = None
        out['scalp'] = None
        out['cens_crown'] = None
    # lowest hair below the chin
    bx0, bx1 = int(max(0, xm - 1.5 * u)), int(min(Wp, xm + 1.5 * u))
    rows_any = np.flatnonzero(main[:, bx0:bx1].any(1))
    if rows_any.size:
        low = int(rows_any.max())
        out['below_chin'] = round((low - y_c) / u, 4)
        out['cens_bottom'] = bool(low >= Hp - 1 or not infr[min(low + 1, Hp - 1), bx0:bx1][main[low, bx0:bx1]].all())
    else:
        out['below_chin'] = None
        out['cens_bottom'] = None
    return out


SEG_NAMES = ['background', 'hair', 'body_skin', 'face_skin', 'clothes', 'others']


def top_shares(P, cm):
    """Class shares in the head-top box (brow line - 1.2 u up to the brow line, midline +- 0.6 u), as a share of the
    non-background pixels in the box (e3_segtop.top_shares without its own detection)."""
    H, W = cm.shape
    u = abs(P[TEMPLE[1], 0] - P[TEMPLE[0], 0])
    xm = P[list(MID), 0].mean()
    yb = P[list(BROW), 1].mean()
    y0, y1 = int(max(0, yb - 1.2 * u)), int(yb)
    x0, x1 = int(max(0, xm - 0.6 * u)), int(min(W, xm + 0.6 * u))
    nb = np.bincount(cm[y0:y1, x0:x1].ravel(), minlength=6)[:6]
    fg = max(int(nb.sum() - nb[0]), 1)
    r = {SEG_NAMES[i]: round(float(nb[i] / fg), 3) for i in range(1, 6)}
    r['background_share_of_box'] = round(float(nb[0] / max(nb.sum(), 1)), 3)
    return r


def extent(M, rgb, det=None, cm=None):
    """The hair extent of one image: the plain-pass points (or det['pts_plain'] / det['pts'] when given) and the
    segmenter's mask (or cm)."""
    import cv2
    if det is None:
        det = M.detect(rgb)
    if det is None:
        return {'status': 'no_face'}
    P = det.get('pts_plain', det['pts'])
    if cm is None:
        cm = M.segment(rgb)
    r = measure(P, cm, cv2)
    if r.get('status') == 'ok':
        r['top_shares'] = top_shares(P, cm)
    return r
