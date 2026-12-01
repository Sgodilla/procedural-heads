"""Paint the head's base colour map (MetaHuman DiffuseUV layout) from the uploaded front photo.

  texture.py --fit FIT_DIR --photo PHOTO.npz --out DIR [--view front] [--size 2048] [--index 0]

For every texel of head_lod0: its point on the fitted, posed head; whether the photo's fitted camera sees it (depth
test against the whole head), how squarely (cos^2, grazing angles fade out), and whether the photo pixel is skin
(MediaPipe face/body skin, eye openings and the inner mouth cut out). The photo's low-frequency lighting is removed
with a second-order spherical-harmonic shading fit on the head normals; isolated specular highlights are suppressed.
Texels the photo sees poorly take the mirrored texel's colour; the rest is a MetaHuman library base skin, colour
matched to the photo, feathered in. No image-generation model is involved; every pixel is the photo's own, resampled.

Levels (a rule, not a per-person setting): the library tone is chosen from the photo's skin lightness (L* > 68 T1,
> 57 T2, > 44 T3, else T4), and the photo albedo is scaled so its median luminance on the well-seen face equals that
tone map's on the same texels; the library map's chroma is matched to the photo's there.
Writes DIR/albedo.png (sRGB), DIR/coverage.png, DIR/texture.json. Run with chargen/venv_tools python.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.expandvars('${CHARGEN_REPO}/harness'))
from texture_face_next import raster, bilinear, srgb_to_lin, lin_to_srgb, sh9, pull_push  # noqa: E402

LIB = '/data/chargen_data/metahuman/lib_2026-11-10/mh_lib'
NHEAD = 24049
UVCACHE = '/data/chargen_data/agent_tmp/studio/likeness/model'
CORR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'mh_mp_corresp.npz')
R_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
L_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
IN_LIP = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
# MediaPipe face oval, clockwise from the forehead top; the lower part 454 -> chin 152 -> 234 is the jaw line
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149,
        150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
JAW = OVAL[OVAL.index(454):OVAL.index(234) + 1]
BROWS = ([70, 63, 105, 66, 107, 55, 65, 52, 53, 46], [300, 293, 334, 296, 336, 285, 295, 282, 283, 276])
OUT_LIP = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
TONES = [('T1_light', 's0', 68.0), ('T2_medium', 's1', 57.0), ('T3_tan', 's2', 44.0), ('T4_deep', 's3', -1.0)]


def head_tris():
    z = np.load(os.path.join(LIB, 'identities', 'topology_lod0.npz'), allow_pickle=False)
    q = z['m0_face_verts'].reshape(-1, 4)
    quv = z['m0_corner_uv'].reshape(-1, 4, 2)
    tris = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]], 0)
    tuv = np.concatenate([quv[:, [0, 1, 2]], quv[:, [0, 2, 3]]], 0)
    return tris, tuv


def vnormals(X, tris):
    n = np.cross(X[tris[:, 1]] - X[tris[:, 0]], X[tris[:, 2]] - X[tris[:, 0]])
    vn = np.zeros_like(X)
    for k in range(3):
        np.add.at(vn, tris[:, k], n)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def skin_lightness(rgb, seg, pts):
    """Median L* (0-100) of the central face skin (the general_fitter rule's region)."""
    H, W = seg.shape
    x0, x1 = pts[:, 0].min(), pts[:, 0].max()
    y0, y1 = pts[:, 1].min(), pts[:, 1].max()
    yy, xx = np.mgrid[0:H, 0:W]
    roi = (seg == 3) & (xx >= x0 + 0.15 * (x1 - x0)) & (xx <= x1 - 0.15 * (x1 - x0)) & \
          (yy >= y0 + 0.15 * (y1 - y0)) & (yy <= y1 - 0.25 * (y1 - y0))
    lab = cv2.cvtColor(rgb[roi].reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float64)
    L = lab[:, 0] * 100.0 / 255.0
    keep = (L >= np.percentile(L, 20)) & (L <= np.percentile(L, 85))
    return float(np.median(L[keep]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fit', required=True)
    ap.add_argument('--photo', required=True)
    ap.add_argument('--view', default='front')
    ap.add_argument('--out', required=True)
    ap.add_argument('--size', type=int, default=2048)
    ap.add_argument('--index', type=int, default=0)
    ap.add_argument('--no-delight', action='store_true')
    ap.add_argument('--no-warp', action='store_true')
    ap.add_argument('--debug', action='store_true')
    ap.add_argument('--eye-scale', type=float, default=1.06)
    ap.add_argument('--hole-dilate', type=float, default=0.01)
    ap.add_argument('--no-spec', action='store_true', help='skip the dichromatic specular removal')
    ap.add_argument('--spec-pct', type=float, default=95.0, help='white excess below this percentile is kept')
    ap.add_argument('--spec-margin', type=float, default=1.10, help='only texels this much brighter than local')
    ap.add_argument('--no-sym', action='store_true', help='skip the low-frequency colour/level symmetrisation')
    ap.add_argument('--body-skin', action='store_true', help='v1 behaviour: also paint body skin below the jaw')
    ap.add_argument('--tone', default=None, help='force a library tone folder (diagnostics only)')
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    fit = json.load(open(os.path.join(a.fit, 'fit.json')))
    v = fit['views'][a.view]
    cam = v['cam']
    R, t, f = np.array(cam['R']), np.array(cam['t']), float(cam['f'])
    ctr = np.array(v['center'])
    Vp = np.load(os.path.join(a.fit, f'posed_{a.view}.npy')).astype(np.float64)[:NHEAD]
    Vn = np.load(os.path.join(a.fit, 'neutral.npy')).astype(np.float64)[:NHEAD]
    ph = np.load(a.photo, allow_pickle=False)
    meta = json.loads(str(ph['meta']))
    pts, seg = ph['pts'].astype(np.float64), ph['seg']
    bgr = cv2.imread(meta['path'], cv2.IMREAD_COLOR)
    Hp, Wp = bgr.shape[:2]
    rgb8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    lin = srgb_to_lin(rgb8.astype(np.float64) / 255.0)

    # --- UV raster
    tris, tuv = head_tris()
    T = a.size
    cache = os.path.join(UVCACHE, f'uvraster_{T}.npz')
    if os.path.isfile(cache):
        zc = np.load(cache)
        tid, bary = zc['tid'], zc['bary']
    else:
        P = np.stack([tuv[:, :, 0] * T, (1 - tuv[:, :, 1]) * T], -1)
        tid, bary, _ = raster(P, T, T)
        os.makedirs(UVCACHE, exist_ok=True)
        np.savez(cache, tid=tid, bary=bary)
    filled = tid >= 0
    ti = tid[filled]
    B = bary[filled].astype(np.float64)
    n_tex = int(filled.sum())
    print(f'uv raster {time.time() - t0:.1f}s', flush=True)

    # --- camera space, photo depth buffer
    Xc = (Vp - ctr) @ R.T + t
    uvp = np.stack([f * Xc[:, 0] / Xc[:, 2] + Wp * 0.5, f * Xc[:, 1] / Xc[:, 2] + Hp * 0.5], 1)
    _, _, zbuf = raster(uvp[tris], Wp, Hp, Z=Xc[:, 2][tris])
    print(f'photo raster {time.time() - t0:.1f}s', flush=True)
    vn = vnormals(Xc, tris)
    pt = np.einsum('kj,kjd->kd', B, Xc[tris[ti]])
    nt = np.einsum('kj,kjd->kd', B, vn[tris[ti]])
    nt /= np.maximum(np.linalg.norm(nt, axis=1, keepdims=True), 1e-12)
    pu = f * pt[:, 0] / pt[:, 2] + Wp * 0.5
    pv = f * pt[:, 1] / pt[:, 2] + Hp * 0.5
    # landmark residual warp: the fit leaves ~1-2% IOD residuals at lids, brows and lips; move each texel's photo
    # coordinate by the smoothly interpolated residual of nearby landmarks so these lines land on the right texels
    if not a.no_warp:
        cor = np.load(CORR)
        tight = cor['tight_mask'].copy()
        tight[468:] = False
        li = np.where(tight)[0]
        P3 = (cor['bary'][li][:, :, None] * Xc[cor['tri_verts'][li]]).sum(1)
        u_m = np.stack([f * P3[:, 0] / P3[:, 2] + Wp * 0.5, f * P3[:, 1] / P3[:, 2] + Hp * 0.5], 1)
        res_l = pts[li] - u_m
        sg = 0.04 * float(np.linalg.norm(pts[468] - pts[473]))
        disp = np.zeros((len(pu), 2))
        wsum = np.full(len(pu), 0.3)
        q = np.stack([pu, pv], 1)
        for c0 in range(0, len(q), 200000):
            d2 = ((q[c0:c0 + 200000, None, :] - u_m[None]) ** 2).sum(-1)
            K = np.exp(-0.5 * d2 / sg ** 2)
            disp[c0:c0 + 200000] = K @ res_l
            wsum[c0:c0 + 200000] += K.sum(1)
        disp /= wsum[:, None]
        pu, pv = pu + disp[:, 0], pv + disp[:, 1]
        info_warp = {'landmark_residual_median_px': round(float(np.median(np.linalg.norm(res_l, axis=1))), 2)}
    else:
        info_warp = {}
    inside = (pu >= 1) & (pu < Wp - 2) & (pv >= 1) & (pv < Hp - 2)
    iu = np.clip(pu.astype(int), 0, Wp - 1)
    iv = np.clip(pv.astype(int), 0, Hp - 1)
    vis = inside & (pt[:, 2] <= zbuf[iv, iu] + 0.25)
    cosv = np.clip(np.einsum('kd,kd->k', nt, -pt / np.linalg.norm(pt, axis=1, keepdims=True)), 0, 1)

    # --- skin mask: face + body skin, eroded; eye openings and inner mouth removed
    skin = np.isin(seg, (2, 3) if a.body_skin else (3,)).astype(np.uint8)
    iod = float(np.linalg.norm(pts[468] - pts[473]))
    if not a.body_skin:
        # nothing below the jaw line: the region under the lower face oval (ear level -> chin -> ear level) is cut,
        # so the neck, the chin's cast shadow and the collar never reach the map (the base skin covers them)
        jl = pts[JAW]
        cut = np.concatenate([jl, [[jl[-1, 0], Hp + 10], [jl[0, 0], Hp + 10]]]).astype(np.int32)
        cm = np.zeros(skin.shape, np.uint8)
        cv2.fillPoly(cm, [cut], 1)
        skin = skin & (cm == 0)
    k = max(3, int(0.02 * iod) | 1)
    skin = cv2.erode(skin, np.ones((k, k), np.uint8))
    holes = np.zeros(skin.shape, np.uint8)
    for idx, sc in ((R_EYE, a.eye_scale), (L_EYE, a.eye_scale), (IN_LIP, 1.0)):
        poly = pts[idx]
        c = poly.mean(0)
        cv2.fillPoly(holes, [np.round(c + (poly - c) * sc).astype(np.int32)], 1)
    holes = cv2.dilate(holes, np.ones((3, 3), np.uint8), iterations=max(1, int(a.hole_dilate * iod)))
    skin = skin & (holes == 0)
    # soft edge of the skin mask (distance to the boundary, ~1.5% IOD ramp)
    dist = cv2.distanceTransform(skin, cv2.DIST_L2, 3)
    skin_soft = np.clip(dist / max(1.0, 0.06 * iod), 0, 1)
    w = vis * np.clip((cosv - 0.12) / 0.45, 0, 1) ** 2 * skin_soft[iv, iu]
    # texel starvation: where a triangle's photo footprint is far smaller than its texture footprint (relative to the
    # face's typical ratio) the photo is smeared into streaks (lids under a fold, the nostril rims): fade it out
    def tri_area(Q):
        return 0.5 * np.abs((Q[:, 1, 0] - Q[:, 0, 0]) * (Q[:, 2, 1] - Q[:, 0, 1]) -
                            (Q[:, 2, 0] - Q[:, 0, 0]) * (Q[:, 1, 1] - Q[:, 0, 1]))
    a_img = tri_area(uvp[tris])
    a_uv = tri_area(tuv * T)
    ratio = a_img / np.maximum(a_uv, 1e-9)
    rt = ratio[ti]
    ref_r = float(np.median(rt[w > 0.5])) if (w > 0.5).any() else 1.0
    starve = np.clip((rt / ref_r - 0.15) / 0.25, 0, 1)
    if a.debug:
        dbgf = {'vis': vis.astype(float), 'cos': np.clip((cosv - 0.12) / 0.45, 0, 1), 'skin': skin_soft[iv, iu], 'starve': starve}
        for nm, arr in dbgf.items():
            im_ = np.zeros((T, T), np.float32)
            im_[filled] = arr
            cv2.imwrite(os.path.join(a.out, f'dbg_{nm}.png'), (np.clip(im_[500:900, 560:1500], 0, 1) * 255).astype(np.uint8))
    w = w * starve
    col = bilinear(lin, pu, pv)
    lumw = np.array([0.2126, 0.7152, 0.0722])

    def local_mean(vals, wts, sig):
        vals = np.asarray(vals, np.float32)
        nd = vals.ndim
        v2 = vals if nd == 2 else vals[:, None]
        im = np.zeros((T, T, v2.shape[1]), np.float32)
        wm = np.zeros((T, T), np.float32)
        im[filled] = v2 * wts[:, None]
        wm[filled] = wts
        num = np.stack([cv2.GaussianBlur(im[..., c], (0, 0), sig) for c in range(v2.shape[1])], -1)
        den = cv2.GaussianBlur(wm, (0, 0), sig)
        r = (num / np.maximum(den, 1e-6)[..., None])[filled]
        return (r if nd == 2 else r[:, 0]), den[filled]

    # --- specular removal (dichromatic): a texel = a * diffuse chroma + s * white. The diffuse chroma is the face's
    # median chroma; s is solved per texel by least squares. Only the white excess above the face's 95th percentile
    # is removed, and only where the texel is >10% brighter than its ~2.5 cm neighbourhood (highlights brighten; brows,
    # lips and warm patches are darker or more saturated -> s <= 0); ~3% of the seen face on the test photo. Wider
    # removal (the 60th percentile with no margin, 28% of texels; or the 85th with a 5% margin) flattened the face.
    seen0 = w > 0.3
    if not a.no_spec and seen0.sum() > 500:
        Lc = col @ lumw
        cd = np.median(col[seen0] / np.maximum(Lc[seen0, None], 1e-6), axis=0)
        cd = cd / np.linalg.norm(cd)
        one = np.ones(3) / np.sqrt(3.0)
        A = np.stack([cd, one], 1)                                 # 3 x 2
        coef = col @ A @ np.linalg.inv(A.T @ A)                    # n x 2: (a, s) in the normalised basis
        s_raw = np.maximum(coef[:, 1], 0) / np.sqrt(3.0)           # per-channel white added
        Lloc, _ = local_mean(Lc, w, 0.05 * T)
        gate = np.clip((Lc / np.maximum(Lloc, 1e-6) - a.spec_margin) / 0.2, 0, 1)
        floor = float(np.percentile(s_raw[seen0], a.spec_pct))
        s_eff = np.maximum(s_raw - floor, 0) * gate
        s_eff = np.minimum(s_eff, 0.7 * col.min(1))
        col = col - s_eff[:, None]
        frac = s_eff / np.maximum(Lc, 1e-6)
        w = w * np.clip(1 - (frac - 0.1) / 0.3, 0.3, 1)
        info_spec = {'spec_texels_frac': round(float((frac[seen0] > 0.05).mean()), 4),
                     'spec_p99_frac': round(float(np.percentile(frac[seen0], 99)), 4)}
    else:
        info_spec = {}

    # --- de-light: SH9 shading on well-seen texels (one albedo assumed for skin)
    sel = w > 0.3
    info = {**info_warp, **info_spec, 'texels': n_tex, 'texels_seen': int((w > 0.05).sum()), 'texels_fit': int(sel.sum()), 'iod_px': iod}
    if not a.no_delight and sel.sum() > 500:
        Y = sh9(nt[sel])
        reg = np.diag([0, 1e-3, 1e-3, 1e-3, 1e-2, 1e-2, 1e-2, 1e-2, 1e-2]) * len(Y)
        S = np.zeros((n_tex, 3))
        Yall = sh9(nt)
        for c in range(3):
            Lc = np.linalg.solve(Y.T @ Y + reg, Y.T @ col[sel, c])
            S[:, c] = Yall @ Lc
        Smax = np.percentile(S[sel], 95, axis=0)
        Sc = np.maximum(S, 0.25 * Smax)
        alb = col / Sc * np.median(S[sel], axis=0)
        w = w * np.clip(S.min(1) / (0.2 * Smax.min()), 0, 1)
        info['shading_p5_p95'] = [round(float(np.percentile(S[sel, 1], 5)), 4), round(float(np.percentile(S[sel, 1], 95)), 4)]
    else:
        alb = col

    # --- specular highlights: brighter than the ~2 cm neighbourhood and whiter; at most 4% of seen texels
    Lt = alb @ lumw
    sig = 0.02 * T
    ex = Lt / np.maximum(local_mean(Lt, w, sig)[0], 1e-6)
    ch = (alb.max(1) - alb.min(1)) / np.maximum(Lt, 1e-6)
    ex = np.where(ch < 0.85 * local_mean(ch, w, sig)[0], ex, 1.0)
    seen = w > 0.05
    thr = max(1.3, float(np.percentile(ex[seen], 96))) if seen.any() else 1.3
    sp = np.clip((ex - thr) / 0.3, 0, 1)
    w = w * (1 - sp)
    info['highlight_fraction'] = round(float((sp[seen] > 0).mean()), 4)

    if a.debug:
        dbg = np.zeros((T, T, 3), np.float32)
        dbg[filled] = np.clip(alb * 3, 0, 1)
        cv2.imwrite(os.path.join(a.out, 'dbg_raw.png'), (lin_to_srgb(dbg)[..., ::-1] * 255).astype(np.uint8))
        dw = np.zeros((T, T), np.float32)
        dw[filled] = w
        cv2.imwrite(os.path.join(a.out, 'dbg_w.png'), (np.clip(dw, 0, 1) * 255).astype(np.uint8))
    pos = np.einsum('kj,kjd->kd', B, Vn[tris[ti]])
    # --- low-frequency symmetrisation: skin albedo is close to left/right symmetric, side light is not. The ~1.5 cm
    # low-pass of log colour (features excluded: brows, lips, eye openings) is replaced by the mean of itself and its
    # mirror texel's, and its chroma is held within +-6% of the face median. Fine detail (pores, moles) is untouched.
    if not a.no_sym and (w > 0.3).sum() > 500:
        feat = np.zeros(seg.shape, np.uint8)
        for poly in BROWS + (OUT_LIP, R_EYE, L_EYE):
            pp = pts[list(poly)]
            c = pp.mean(0)
            cv2.fillPoly(feat, [np.round(c + (pp - c) * 1.25).astype(np.int32)], 1)
        fe = feat[iv, iu] > 0
        wl = w * (~fe)
        lg = np.log(np.maximum(alb, 1e-4))
        sig_s = 0.03 * T
        lf, cw = local_mean(lg, wl, sig_s)
        tree_all = cKDTree(pos)
        mpos = pos.copy()
        mpos[:, 0] *= -1
        dm, jm = tree_all.query(mpos, k=1, distance_upper_bound=1.0, workers=4)
        jm = np.minimum(jm, len(pos) - 1)
        cmax = float(np.percentile(cw[w > 0.3], 50))
        sup = np.clip(cw / max(cmax, 1e-6) / 0.5, 0, 1)
        supm = np.where(dm < 1.0, sup[jm], 0.0)
        # both sides supported -> the mean of the two; one side unsupported -> unchanged
        tgt = lf + (lf[jm] - lf) * (0.5 * np.minimum(sup, supm))[:, None]
        # chroma bound around the face median (log r-g, log b-g)
        sel_s = w > 0.5
        med = np.median(lf[sel_s], axis=0)
        chm = np.array([med[0] - med[1], med[2] - med[1]])
        ch_t = np.stack([tgt[:, 0] - tgt[:, 1], tgt[:, 2] - tgt[:, 1]], 1)
        ch_c = chm + np.clip(ch_t - chm, -0.06, 0.06)
        tgt = np.stack([tgt[:, 1] + ch_c[:, 0], tgt[:, 1], tgt[:, 1] + ch_c[:, 1]], 1)
        corr = np.clip(tgt - lf, -0.5, 0.5) * np.clip(sup, 0, 1)[:, None]
        alb = alb * np.exp(corr)
        info['sym_mean_abs_corr_log'] = round(float(np.abs(corr[sel_s]).mean()), 4)
    # --- mirror fill on the neutral head (texels the photo sees poorly take their mirror texel)
    good = w > 0.25
    tree = cKDTree(pos[good])
    mir = pos.copy()
    mir[:, 0] *= -1
    weak = np.where(w < 0.1)[0]
    d, j = tree.query(mir[weak], k=1, distance_upper_bound=0.25, workers=4)
    j = np.minimum(j, int(good.sum()) - 1)
    ok = d < 0.25
    src = np.where(good)[0][j[ok]]
    gain_m = np.clip(w[src] - w[weak[ok]], 0, 1) * 0.85
    alb[weak[ok]] = (alb[weak[ok]] * w[weak[ok], None] + alb[src] * gain_m[:, None]) / \
        np.maximum(w[weak[ok], None] + gain_m[:, None], 1e-6)
    w[weak[ok]] = w[weak[ok]] + gain_m
    info['mirror_filled'] = int(ok.sum())

    # --- library base skin: tone by the photo's skin lightness, colour matched to the photo albedo
    Lstar = skin_lightness(rgb8, seg, pts)
    tone, folder = next((tn, fo) for tn, fo, thr_ in TONES if Lstar > thr_)
    if a.tone:
        tone, folder = next((tn, fo) for tn, fo, _ in TONES if fo == a.tone)
    base8 = cv2.cvtColor(cv2.imread(os.path.join(LIB, 'skins2k', f'i{a.index:03d}', folder, 'Face_Basecolor.png'),
                                    cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if base8.shape[0] != T:
        base8 = cv2.resize(base8, (T, T), interpolation=cv2.INTER_AREA)
    base = srgb_to_lin(base8.astype(np.float64) / 255.0)
    bt = base[filled]
    ref = w > 0.5
    k_l = float(np.median(bt[ref] @ lumw) / max(np.median(alb[ref] @ lumw), 1e-6))
    alb = alb * k_l
    g_c = np.median(alb[ref], axis=0) / np.maximum(np.median(bt[ref], axis=0), 1e-6)
    base_m = np.clip(base * g_c[None, None, :], 0, 1)
    info.update({'skin_Lstar': round(Lstar, 1), 'tone': tone, 'folder': folder, 'index': a.index, 'level_gain': round(k_l, 4),
                 'base_chroma_gain': [round(float(x), 4) for x in g_c]})

    # --- composite: photo where well seen, feathered into the matched base
    img = np.zeros((T, T, 3), np.float32)
    wimg = np.zeros((T, T), np.float32)
    img[filled] = np.clip(alb, 0, 1)
    wimg[filled] = np.clip(w, 0, 1)
    fillc = pull_push(img, (wimg > 0.2).astype(np.float32) * wimg)
    a_ = cv2.GaussianBlur(np.clip(wimg * 2.5, 0, 1), (0, 0), max(2.0, 0.004 * T))
    a_ = np.minimum(a_, np.clip(wimg * 4, 0, 1))
    # photo detail where seen; outside, the base map (its own detail), with a low-frequency pull to the photo fill
    near = cv2.GaussianBlur((wimg > 0.2).astype(np.float32), (0, 0), 0.03 * T)
    base_lp = cv2.GaussianBlur(base_m.astype(np.float32), (0, 0), 0.02 * T)
    fill_lp = cv2.GaussianBlur(fillc.astype(np.float32), (0, 0), 0.02 * T)
    base_adj = np.clip(base_m * (1 + np.clip(near, 0, 1)[..., None] * (fill_lp / np.maximum(base_lp, 1e-4) - 1)), 0, 1)
    out = img * a_[..., None] + base_adj * (1 - a_[..., None])
    srgb = (lin_to_srgb(out) * 255 + 0.5).astype(np.uint8)
    cv2.imwrite(os.path.join(a.out, 'albedo.png'), cv2.cvtColor(srgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(a.out, 'coverage.png'), (np.clip(a_, 0, 1) * 255).astype(np.uint8))
    info['seconds'] = round(time.time() - t0, 1)
    json.dump(info, open(os.path.join(a.out, 'texture.json'), 'w'), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == '__main__':
    main()
