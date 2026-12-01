"""texture_face v0: build a skin albedo for the fitted ICT head from the photos (project, de-light, blend, fill).

  venv_tools/bin/python -I harness/texture_face.py --fit fit.json --out DIR [--size 2048]

For every texel of the head's face and back-head tiles: its point on the fitted head in each photo (with that photo's
fitted expression), whether the photo sees it (depth test), how squarely (cosine squared), and whether the photo's
pixel there is skin (MediaPipe segmentation). Each photo's shading is removed by fitting second-order spherical
harmonics on the head's normals (one albedo assumed for the skin), the photos are blended by weight, unseen texels are
filled from the mirrored side of the face, and the rest by pull-push inpainting.
Writes DIR/albedo.png (2 tiles side by side: u 0-1 face, 1-2 back of head; the asset's UV_skin map is u/2),
DIR/coverage.png and DIR/texture.json. The texture is never a copy of a photo: it is resampled into the UV layout.
"""
import argparse
import json
import math
import os
import sys
import time

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '8')

import cv2
import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import compare  # noqa: E402

MODEL = os.path.join(ROOT, 'assets', 'ict', 'ict_model.npz')



DEFAULT_SKIN = np.array([0.45, 0.27, 0.19])  # light-medium skin, linear; only for all-monochrome inputs

def srgb_to_lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def triangulate(faces):
    tris, src = [], []
    for i, f in enumerate(faces):
        if f[3] < 0:
            tris.append(f[:3]); src.append(i)
        else:
            tris.append([f[0], f[1], f[2]]); src.append(i)
            tris.append([f[0], f[2], f[3]]); src.append(i)
    return np.array(tris), np.array(src)


def raster(P, W, H, Z=None, chunk=4_000_000):
    """Rasterise triangles P (T,3,2) in pixel units (pixel centres at integer + 0.5), batched by bounding-box size.
    Returns tri id (H,W) (-1 = empty), barycentrics (H,W,3) and depth (inf = empty); with Z the nearest wins."""
    T = len(P)
    tid = np.full(H * W, -1, np.int32)
    bary = np.zeros((H * W, 3), np.float32)
    zbuf = np.full(H * W, np.inf, np.float32)
    x0 = np.floor(P[:, :, 0].min(1) - 0.5).astype(np.int64)
    x1 = np.ceil(P[:, :, 0].max(1) - 0.5).astype(np.int64)
    y0 = np.floor(P[:, :, 1].min(1) - 0.5).astype(np.int64)
    y1 = np.ceil(P[:, :, 1].max(1) - 0.5).astype(np.int64)
    keep = (x1 >= 0) & (y1 >= 0) & (x0 < W) & (y0 < H)
    ax, ay = P[:, 0, 0], P[:, 0, 1]
    bx, by = P[:, 1, 0], P[:, 1, 1]
    cx, cy = P[:, 2, 0], P[:, 2, 1]
    den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    keep &= np.abs(den) > 1e-12
    size = np.maximum(x1 - x0, y1 - y0) + 1
    cands = []
    s = 1
    while True:
        sel = np.where(keep & (size <= s) & (size > s // 2 if s > 1 else True))[0]
        if len(sel):
            per = max(1, chunk // (s * s))
            for c0 in range(0, len(sel), per):
                t = sel[c0:c0 + per]
                r = np.arange(s)
                xs = x0[t][:, None, None] + r[None, None, :] + 0.5
                ys = y0[t][:, None, None] + r[None, :, None] + 0.5
                d = den[t][:, None, None]
                w0 = ((by[t] - cy[t])[:, None, None] * (xs - cx[t][:, None, None]) +
                      (cx[t] - bx[t])[:, None, None] * (ys - cy[t][:, None, None])) / d
                w1 = ((cy[t] - ay[t])[:, None, None] * (xs - cx[t][:, None, None]) +
                      (ax[t] - cx[t])[:, None, None] * (ys - cy[t][:, None, None])) / d
                w2 = 1 - w0 - w1
                ins = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4) & (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
                k, iy, ix = np.nonzero(ins)
                if not len(k):
                    continue
                pix = (ys[k, iy, 0].astype(np.int64)) * W + xs[k, 0, ix].astype(np.int64)
                ww = np.stack([w0[k, iy, ix], w1[k, iy, ix], w2[k, iy, ix]], 1)
                zz = (ww * Z[t[k]]).sum(1) if Z is not None else np.zeros(len(k))
                cands.append((pix, t[k], ww, zz))
        if s >= size[keep].max(initial=1):
            break
        s *= 2
    if cands:
        pix = np.concatenate([c[0] for c in cands])
        tt = np.concatenate([c[1] for c in cands])
        ww = np.concatenate([c[2] for c in cands])
        zz = np.concatenate([c[3] for c in cands])
        order = np.lexsort((zz, pix))  # by pixel, then nearest first
        pix, tt, ww, zz = pix[order], tt[order], ww[order], zz[order]
        first = np.ones(len(pix), bool)
        first[1:] = pix[1:] != pix[:-1]
        tid[pix[first]] = tt[first]
        bary[pix[first]] = ww[first]
        zbuf[pix[first]] = zz[first]
    return tid.reshape(H, W), bary.reshape(H, W, 3), zbuf.reshape(H, W)


def raster_slow(P, W, H, Z=None):
    """Reference rasteriser (one triangle at a time); kept for testing raster()."""
    tid = np.full((H, W), -1, np.int32)
    bary = np.zeros((H, W, 3), np.float32)
    zbuf = np.full((H, W), np.inf, np.float32)
    x0s = np.clip(np.floor(P[:, :, 0].min(1)).astype(int), 0, W - 1)
    x1s = np.clip(np.ceil(P[:, :, 0].max(1)).astype(int), 0, W - 1)
    y0s = np.clip(np.floor(P[:, :, 1].min(1)).astype(int), 0, H - 1)
    y1s = np.clip(np.ceil(P[:, :, 1].max(1)).astype(int), 0, H - 1)
    for t in range(len(P)):
        x0, x1, y0, y1 = x0s[t], x1s[t], y0s[t], y1s[t]
        if x1 < x0 or y1 < y0:
            continue
        (ax, ay), (bx, by), (cx, cy) = P[t]
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-12:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        w0 = ((by - cy) * (xs - cx) + (cx - bx) * (ys - cy)) / den
        w1 = ((cy - ay) * (xs - cx) + (ax - cx) * (ys - cy)) / den
        w2 = 1 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not inside.any():
            continue
        sl = (slice(y0, y1 + 1), slice(x0, x1 + 1))
        if Z is not None:
            z = w0 * Z[t, 0] + w1 * Z[t, 1] + w2 * Z[t, 2]
            inside &= z < zbuf[sl]
            zbuf[sl] = np.where(inside, z, zbuf[sl])
        tid[sl] = np.where(inside, t, tid[sl])
        b = np.stack([w0, w1, w2], -1)
        bary[sl] = np.where(inside[..., None], b, bary[sl])
    return tid, bary, zbuf


def bilinear(img, x, y):
    """Sample img (H,W,C) at pixel coordinates (pixel centres at integer + 0.5)."""
    H, W = img.shape[:2]
    x = np.clip(x - 0.5, 0, W - 1.001)
    y = np.clip(y - 0.5, 0, H - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy) +
            img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)


def vertex_normals(X, tris):
    n = np.cross(X[tris[:, 1]] - X[tris[:, 0]], X[tris[:, 2]] - X[tris[:, 0]])
    vn = np.zeros_like(X)
    for k in range(3):
        np.add.at(vn, tris[:, k], n)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def sh9(n):
    x, y, z = n[:, 0], n[:, 1], n[:, 2]
    return np.stack([np.ones_like(x), x, y, z, x * y, y * z, 3 * z * z - 1, x * z, x * x - y * y], 1)


def skin_mask(mp, bgr, box):
    """MediaPipe skin classes (body and face skin) on a face-centred crop, mapped back to the photo."""
    H, W = bgr.shape[:2]
    x0, y0, x1, y1 = box
    side = 3.0 * max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    X0, Y0 = int(max(cx - side / 2, 0)), int(max(cy - side / 2, 0))
    X1, Y1 = int(min(cx + side / 2, W)), int(min(cy + side / 2, H))
    crop = cv2.cvtColor(bgr[Y0:Y1, X0:X1], cv2.COLOR_BGR2RGB)
    seg = mp.segment(crop)
    m = np.zeros((H, W), np.uint8)
    m[Y0:Y1, X0:X1] = np.isin(seg, (2, 3)).astype(np.uint8)
    k = max(3, int(0.01 * side) | 1)
    return cv2.erode(m, np.ones((k, k), np.uint8)) > 0


def pull_push(col, w, levels=12):
    """Fill texels with w == 0 from a multi-resolution weighted average."""
    pyr = [(col * w[..., None], w.copy())]
    for _ in range(levels):
        c, ww = pyr[-1]
        if min(ww.shape) < 4:
            break
        c2 = cv2.resize(c, (c.shape[1] // 2, c.shape[0] // 2), interpolation=cv2.INTER_AREA)
        w2 = cv2.resize(ww, (ww.shape[1] // 2, ww.shape[0] // 2), interpolation=cv2.INTER_AREA)
        pyr.append((c2, w2))
    c, ww = pyr[-1]
    est = c / np.maximum(ww, 1e-8)[..., None]
    for c, ww in reversed(pyr[:-1]):
        up = cv2.resize(est, (c.shape[1], c.shape[0]), interpolation=cv2.INTER_LINEAR)
        a = np.clip(ww, 0, 1)[..., None]
        est = np.where(ww[..., None] > 1e-8, c / np.maximum(ww, 1e-8)[..., None], 0) * a + up * (1 - a)
    return est


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fit', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--size', type=int, default=2048)
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    fit = json.load(open(a.fit))
    z = np.load(MODEL, allow_pickle=False)
    N, ID, EX = z['neutral'].astype(np.float64), z['identity'], z['expression']
    ex_names = [str(x) for x in z['expression_names']]
    faces, uv, fuv, fpart = z['faces'], z['uv'], z['face_uv'], z['face_part']
    alpha = np.array(fit['identity'], np.float64)
    Xid = N + np.tensordot(alpha, ID.astype(np.float64), 1)
    head = np.where(fpart == 0)[0]
    tris, src = triangulate(faces[head])
    tuv, _ = triangulate(fuv[head])
    # occluders for the depth test: the whole head surface (eyes and teeth are inside or behind it)
    T = a.size
    Wt, Ht = 2 * T, T
    P = np.stack([uv[tuv][:, :, 0] / 2 * Wt, (1 - uv[tuv][:, :, 1]) * Ht], -1)
    tid, bary, _ = raster(P, Wt, Ht)
    filled = tid >= 0
    ti = tid[filled]
    B = bary[filled].astype(np.float64)
    t_uv = time.time() - t0
    fid, mp = compare.FaceID(), compare.MP()
    acc = np.zeros((filled.sum(), 3))
    wsum = np.zeros(filled.sum())
    per_photo = []
    photo_alb, photo_w, photo_mono = [], [], []
    lum_acc = np.zeros(filled.sum())
    chroma_acc = np.zeros((filled.sum(), 3))
    cwsum = np.zeros(filled.sum())
    pos_n = np.einsum('kj,kjd->kd', B, Xid[tris[ti]])  # neutral-expression texel positions (for mirroring)
    for ph in fit['photos']:
        img = cv2.imread(ph['path'], cv2.IMREAD_COLOR)
        img = cv2.resize(img, (ph['width'], ph['height']), interpolation=cv2.INTER_AREA) \
            if (img.shape[1], img.shape[0]) != (ph['width'], ph['height']) else img
        X = Xid.copy()
        for name, wv in ph['expression'].items():
            X += wv * EX[ex_names.index(name)]
        R, _ = cv2.Rodrigues(np.array(ph['rvec']))
        Xc = X @ R.T + np.array(ph['tvec'])
        f, cx, cy = ph['focal'], ph['cx'], ph['cy']
        uvp = np.stack([f * Xc[:, 0] / Xc[:, 2] + cx, f * Xc[:, 1] / Xc[:, 2] + cy], 1)
        _, _, zbuf = raster(uvp[tris], ph['width'], ph['height'], Z=Xc[:, 2][tris])
        vn = vertex_normals(Xc, tris)
        pt = np.einsum('kj,kjd->kd', B, Xc[tris[ti]])
        nt = np.einsum('kj,kjd->kd', B, vn[tris[ti]])
        nt /= np.maximum(np.linalg.norm(nt, axis=1, keepdims=True), 1e-12)
        pu = f * pt[:, 0] / pt[:, 2] + cx
        pv = f * pt[:, 1] / pt[:, 2] + cy
        inside = (pu >= 0) & (pu < ph['width'] - 1) & (pv >= 0) & (pv < ph['height'] - 1)
        iu = np.clip(pu.astype(int), 0, ph['width'] - 1)
        iv = np.clip(pv.astype(int), 0, ph['height'] - 1)
        vis = inside & (pt[:, 2] <= zbuf[iv, iu] + 0.002)
        cosv = np.clip(np.einsum('kd,kd->k', nt, -pt / np.linalg.norm(pt, axis=1, keepdims=True)), 0, 1)
        faces_found = fid.detect(img)
        box = max(faces_found, key=lambda q: (q['box'][2] - q['box'][0]) * (q['box'][3] - q['box'][1]))['box'] \
            if faces_found else [0, 0, ph['width'], ph['height']]
        skin = skin_mask(mp, img, box)
        lm = np.array(ph.get('landmarks_detected') or [], np.float64)
        if lm.shape == (68, 2):
            # eye openings and the inner mouth are not skin: eye whites and teeth must not paint the lids or lips
            holes = np.zeros(skin.shape, np.uint8)
            iod = np.linalg.norm(lm[36:42].mean(0) - lm[42:48].mean(0))
            for idx in (range(36, 42), range(42, 48), range(60, 68)):
                poly = lm[list(idx)]
                c = poly.mean(0)
                poly = c + (poly - c) * 1.15  # a little beyond the lid and lip lines
                cv2.fillPoly(holes, [np.round(poly).astype(np.int32)], 1)
            holes = cv2.dilate(holes, np.ones((3, 3), np.uint8), iterations=max(1, int(0.02 * iod)))
            skin &= holes == 0
        w = vis * cosv ** 2 * skin[iv, iu]
        lin = srgb_to_lin(img[..., ::-1].astype(np.float64) / 255.0)  # RGB, linear
        col = bilinear(lin, pu, pv)
        # De-light: fit S(n) per channel on well-seen skin texels, divide it out, keep the photo's median level.
        sel = w > 0.3
        info = {'path': ph['path'], 'texels_seen': int((w > 0).sum()), 'texels_fit': int(sel.sum())}
        if sel.sum() > 500:
            Y = sh9(nt[sel])
            reg = np.diag([0, 1e-3, 1e-3, 1e-3, 1e-2, 1e-2, 1e-2, 1e-2, 1e-2]) * len(Y)
            S = np.zeros((len(nt), 3))
            Yall = sh9(nt)
            for c in range(3):
                L = np.linalg.solve(Y.T @ Y + reg, Y.T @ col[sel, c])
                S[:, c] = Yall @ L
            med = np.median(col[sel], axis=0)
            Smax = np.percentile(S[sel], 95, axis=0)
            Sc = np.maximum(S, 0.2 * Smax)
            albedo = col / Sc * np.median(S[sel], axis=0)
            w = w * np.clip(S.min(1) / (0.4 * Smax.min()), 0, 1)  # trust shadowed texels less
            info['median_lin'] = med.round(4).tolist()
            info['shading_range'] = [round(float(np.percentile(S[sel, 1], 5)), 4),
                                     round(float(np.percentile(S[sel, 1], 95)), 4)]
        else:
            albedo = col
        photo_alb.append(albedo)
        photo_w.append(w)
        photo_mono.append(bool(compare.is_monochrome(img)))
        per_photo.append(info)
    # Specular highlights. A texel is a highlight in photo i when it is much brighter there than in another photo
    # that sees it well (after matching the photos' exposure): highlights move with the view, albedo does not.
    # Texels no other photo sees use a local test instead: brighter than the surrounding ~2 cm of skin and, in
    # colour photos, whiter. Dark deviations are always kept (brows, stubble, moles carry identity), and at most
    # 6% of a photo's seen texels are suppressed, so white hair or a white moustache cannot be wiped out.
    lumw = np.array([0.2126, 0.7152, 0.0722])
    Ls = [al @ lumw for al in photo_alb]
    sig_loc = 0.1 * T

    def local_mean(vals, wts):
        im = np.zeros((Ht, Wt), np.float32)
        wm = np.zeros((Ht, Wt), np.float32)
        im[filled] = vals * wts
        wm[filled] = wts
        bi = cv2.GaussianBlur(im, (0, 0), sig_loc)
        bw = cv2.GaussianBlur(wm, (0, 0), sig_loc)
        return (bi / np.maximum(bw, 1e-6))[filled]
    for i, (al, w) in enumerate(zip(photo_alb, photo_w)):
        Li = Ls[i]
        ref = np.full(len(Li), np.inf)
        for j in range(len(photo_alb)):
            if j == i:
                continue
            co = (w > 0.3) & (photo_w[j] > 0.3)
            if co.sum() < 500:
                continue
            k = float(np.median(Li[co] / np.maximum(Ls[j][co], 1e-6)))
            ok = photo_w[j] > 0.3
            ref[ok] = np.minimum(ref[ok], k * Ls[j][ok])
        has = np.isfinite(ref)
        rel_loc = Li / np.maximum(local_mean(Li, w), 1e-6)
        # excess brightness: over the local skin, and also over the other photos where they see the texel
        ex = rel_loc.copy()
        ex[has] = np.minimum(ex[has], Li[has] / np.maximum(ref[has], 1e-6))
        if not photo_mono[i]:
            ch = (al.max(1) - al.min(1)) / np.maximum(Li, 1e-6)
            ex = np.where(ch < 0.8 * local_mean(ch, w), ex, 1.0)   # colour photos: highlights are whiter
        seen_i = w > 0
        if seen_i.any():
            thr = max(1.4, float(np.percentile(ex[seen_i], 96)))   # never more than ~4% of seen texels
        else:
            thr = 1.4
        sp = np.clip((ex - thr) / 0.4, 0, 1)
        w = w * (1 - sp)
        per_photo[i]['highlight_texels'] = int(((sp > 0) & seen_i).sum())
        per_photo[i]['highlight_fraction'] = round(float((sp[seen_i] > 0).mean()), 4) if seen_i.any() else 0.0
        per_photo[i]['monochrome'] = photo_mono[i]
        # lightness from every photo; colour (per-channel ratio to lightness) only from colour photos
        lum_acc += Li * w
        wsum += w
        if not photo_mono[i]:
            chroma_acc += al / np.maximum(Li, 1e-6)[:, None] * w[:, None]
            cwsum += w
    L_bl = lum_acc / np.maximum(wsum, 1e-8)
    if (cwsum > 0.05).any():
        chroma = chroma_acc / np.maximum(cwsum, 1e-8)[:, None]
        good = cwsum > 0.05
        fallback = np.median(chroma[good], axis=0)
        chroma[~good] = fallback          # texels only monochrome photos saw: the face's typical colour
        colour_source = 'colour photos'
    else:
        chroma = np.tile(DEFAULT_SKIN / (DEFAULT_SKIN @ lumw), (len(L_bl), 1))
        colour_source = 'all photos monochrome: default skin tone, set the real one by hand'
    col = L_bl[:, None] * chroma
    seen = wsum > 0.05
    # Mirror fill: an unseen texel takes the colour of the texel at its mirrored position on the face.
    tree = cKDTree(pos_n[seen])
    mir = pos_n.copy()
    mir[:, 0] *= -1
    d, j = tree.query(mir[~seen], k=1)
    src_idx = np.where(seen)[0][j]
    ok = d < 0.003
    col_m = col.copy()
    w_m = np.minimum(wsum, 1.0)
    fill_idx = np.where(~seen)[0][ok]
    col_m[fill_idx] = col[src_idx[ok]]
    w_m[fill_idx] = np.minimum(wsum[src_idx[ok]], 1.0) * 0.8
    # Image-space fill for the rest.
    img = np.zeros((Ht, Wt, 3), np.float32)
    wimg = np.zeros((Ht, Wt), np.float32)
    img[filled] = col_m
    wimg[filled] = np.clip(w_m, 0, 1)
    full = pull_push(img.astype(np.float32), wimg.astype(np.float32))
    # Feathered composite: photo colour where it is well seen, fading into the smooth fill over ~1% of the atlas,
    # so coverage edges (hairline, jaw shadow, mirror boundary) do not leave seams.
    sig = max(2.0, 0.008 * T)
    a_ = cv2.GaussianBlur(np.clip(wimg * 2, 0, 1), (0, 0), sig)
    a_ = np.minimum(a_, np.clip(wimg * 4, 0, 1))[..., None]
    out = img * a_ + full * (1 - a_)
    # dilate into the gutters so mip-mapping and bilinear lookups never see black
    srgb = (lin_to_srgb(out) * 255 + 0.5).astype(np.uint8)
    cv2.imwrite(os.path.join(a.out, 'albedo.png'), cv2.cvtColor(srgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(a.out, 'coverage.png'), (np.clip(wimg, 0, 1) * 255).astype(np.uint8))
    rec = {'fit': os.path.abspath(a.fit), 'size': [Wt, Ht], 'texels_head': int(filled.sum()),
           'seen_fraction': round(float(seen.mean()), 3), 'mirror_filled_fraction': round(float(len(fill_idx) / len(seen)), 3),
           'photos': per_photo, 'colour_source': colour_source,
           'seconds': round(time.time() - t0, 1), 'uv_raster_seconds': round(t_uv, 1)}
    with open(os.path.join(a.out, 'texture.json'), 'w') as f:
        json.dump(rec, f, indent=1)
    print(json.dumps(rec, indent=1))


if __name__ == '__main__':
    main()
