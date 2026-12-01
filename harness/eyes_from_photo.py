"""Iris colour from reference photos, for headtools.eye_materials(iris_rgb).

For each photo: SCRFD face, face-centred crop, MediaPipe 478 landmarks (468-477 are the irises). Inside each eye
opening, the iris annulus (0.4-0.9 of the iris radius, so the pupil and the limbal edge stay out) gives the observed
iris colour and the visible sclera gives a local exposure reference under the same light. The returned albedo is
observed iris x (reference sclera luminance / observed sclera luminance), in linear RGB, keeping the photo's
colour balance like the skin texture does. Monochrome photos only give
lightness; if every photo is monochrome the hue falls back to a mid brown at the measured lightness.

  venv_tools/bin/python -I harness/eyes_from_photo.py --images a.jpg b.jpg --out eyes.json [--vis dir]
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare  # noqa: E402

# MediaPipe eye contours in drawing order (subject's right eye = image left in a frontal photo).
EYES = {
    'right': {'contour': [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
              'iris': 468, 'ring': [469, 470, 471, 472], 'inner_corner': 133},
    'left': {'contour': [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249],
             'iris': 473, 'ring': [474, 475, 476, 477], 'inner_corner': 362},
}
SCLERA_REF = np.array([0.78, 0.74, 0.70])   # headtools sclera base colour (linear)
DEFAULT_IRIS = np.array([0.12, 0.07, 0.04])  # mid brown (linear), used for hue when no photo has colour


def srgb_to_lin(c):
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def crop_to_orig(face):
    """Inverse of compare.face_crop: crop pixel -> original pixel."""
    x0, y0, x1, y1 = face['box']
    side = 3.0 * max(x1 - x0, y1 - y0)
    c = np.array([(x0 + x1) / 2, (y0 + y1) / 2 - 0.15 * (y1 - y0)])
    k = compare.CROP / side
    return lambda q: (q - compare.CROP / 2) / k + c


def eye_samples(rgb_lin, pts, eye):
    h, w = rgb_lin.shape[:2]
    poly = np.round(pts[eye['contour']]).astype(np.int32)
    open_mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(open_mask, [poly], 1)
    eye_h = np.ptp(pts[eye['contour']][:, 1])
    k = max(1, int(round(0.12 * eye_h)))
    inner = cv2.erode(open_mask, np.ones((2 * k + 1, 2 * k + 1), np.uint8))  # keep away from the lash line
    c = pts[eye['iris']]
    r = float(np.mean(np.linalg.norm(pts[eye['ring']] - c, axis=1)))
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.hypot(xx - c[0], yy - c[1])
    iris = (d > 0.4 * r) & (d < 0.9 * r) & (open_mask > 0)
    corner = np.hypot(xx - pts[eye['inner_corner']][0], yy - pts[eye['inner_corner']][1])
    sclera = (d > 1.2 * r) & (inner > 0) & (corner > 0.8 * r)  # the caruncle at the inner corner is pink
    out = {'iris_radius_px': round(r, 1), 'iris_px': int(iris.sum()), 'sclera_px': int(sclera.sum())}
    for name, m in (('iris', iris), ('sclera', sclera)):
        px = rgb_lin[m]
        if len(px) < 12:
            out[name] = None
            continue
        lum = px @ np.array([0.2126, 0.7152, 0.0722])
        med = np.median(lum)
        keep = (lum < 1.8 * med) & (lum > 0.3 * med) if name == 'iris' else (lum >= np.percentile(lum, 30)) & (
            lum <= np.percentile(lum, 90))  # sclera: drop lash shadow and highlights
        out[name] = np.median(px[keep] if keep.sum() >= 8 else px, axis=0)
    return out, iris, sclera


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--images', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--vis')
    a = ap.parse_args()
    fid, mp = compare.FaceID(), compare.MP()
    per_photo, irises, mono_lum, skin_lin = [], [], [], []
    for p in a.images:
        bgr = cv2.imread(p, cv2.IMREAD_COLOR)
        if bgr is None:
            per_photo.append({'path': p, 'error': 'cannot read'})
            continue
        faces = fid.detect(bgr)
        if not faces:
            per_photo.append({'path': p, 'error': 'no face'})
            continue
        face = max(faces, key=lambda f: (f['box'][2] - f['box'][0]) * (f['box'][3] - f['box'][1]))
        crop = compare.face_crop(bgr, face)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        lm = mp.landmarks(rgb)
        if lm is None:
            per_photo.append({'path': p, 'error': 'no landmarks'})
            continue
        mono = compare.is_monochrome(crop)
        to_orig = crop_to_orig(face)
        pts = to_orig(lm['pts'])
        if np.ptp(pts[EYES['right']['contour']][:, 0]) < np.ptp(lm['pts'][EYES['right']['contour']][:, 0]):
            pts, src = lm['pts'], rgb          # photo is smaller than the crop: sample the crop
        else:
            src = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb_lin = srgb_to_lin(src / 255.0)
        rec = {'path': p, 'monochrome': bool(mono), 'yaw': lm['yaw'], 'eyes': {}}
        seg = mp.segment(rgb)
        skin_px = srgb_to_lin(rgb[seg == 3] / 255.0)
        if len(skin_px) > 200:
            skin_lin.append(np.median(skin_px, axis=0))
        vis = cv2.cvtColor(src, cv2.COLOR_RGB2BGR) if a.vis else None
        for side, eye in EYES.items():
            s, im, sm = eye_samples(rgb_lin, pts, eye)
            rec['eyes'][side] = {k: (v.round(4).tolist() if isinstance(v, np.ndarray) else v) for k, v in s.items()}
            if s['iris'] is not None and s['sclera'] is not None and s['sclera_px'] >= 12:
                lum = lambda c: float(c @ np.array([0.2126, 0.7152, 0.0722]))
                ratio = lum(s['iris']) / max(lum(s['sclera']), 1e-4)
                rec['eyes'][side]['iris_to_sclera'] = round(ratio, 3)
                if ratio > 0.75:   # glare (glasses) or a washed-out eye: the sclera is no white reference
                    rec['eyes'][side]['rejected'] = 'iris not darker than sclera'
                else:
                    # exposure only: the skin texture keeps each photo's colour balance, so the iris does too
                    # (scleras photograph warm, and a per-channel white balance on them turns brown irises mauve)
                    k = lum(SCLERA_REF) / max(lum(s['sclera']), 1e-4)
                    alb = np.clip(s['iris'] * k, 0, 1)
                    rec['eyes'][side]['iris_albedo'] = alb.round(4).tolist()
                    (mono_lum if mono else irises).append(alb)
            if vis is not None:
                vis[im] = (0.5 * vis[im] + [0, 0, 127]).astype(np.uint8)
                vis[sm] = (0.5 * vis[sm] + [127, 0, 0]).astype(np.uint8)
        if vis is not None:
            os.makedirs(a.vis, exist_ok=True)
            cv2.imwrite(os.path.join(a.vis, os.path.splitext(os.path.basename(p))[0] + '_eyes.png'), vis)
        per_photo.append(rec)
    def robust(xs):
        xs = np.array(xs)
        ll = np.log(xs.mean(1) + 1e-4)
        mad = np.median(np.abs(ll - np.median(ll))) + 1e-3
        keep = np.abs(ll - np.median(ll)) <= 2.5 * mad
        return np.median(xs[keep], axis=0), int(keep.sum()), float(np.exp(mad))
    spread = None
    if irises:
        iris, n_used, spread = robust(irises)
        method = 'colour photos, sclera-referenced'
        chroma = float((iris.max() - iris.min()) / max(iris.mean(), 1e-4))
        if skin_lin:
            sk = np.median(np.array(skin_lin), axis=0)
            hue = lambda c: math.degrees(math.atan2(math.sqrt(3) * (c[1] - c[2]), 2 * c[0] - c[1] - c[2]))
            dh = abs((hue(iris) - hue(sk) + 180) % 360 - 180)
            if dh < 20 and iris.mean() > 0.5 * sk.mean():
                # skin hue at more than half the skin's lightness: the annulus caught the eyelid (hooded eyes,
                # glasses frames, a downward gaze), not the iris
                method = 'iris samples look like eyelid skin: default brown used; check the photos'
                iris = DEFAULT_IRIS
        if iris.mean() > 0.2 and chroma < 0.2:
            # Light and colourless: real grey irises are rare; a veiling reflection (glasses) looks exactly like this.
            method = 'light grey iris measured (glasses glare likely): default brown used; check the photos'
            iris = DEFAULT_IRIS
    elif mono_lum:
        x, n_used, spread = robust(mono_lum)
        lum = float(x.mean())
        iris = DEFAULT_IRIS * lum / DEFAULT_IRIS.mean()
        method = 'monochrome photos only: default brown hue at the measured lightness'
    else:
        iris = DEFAULT_IRIS
        method = 'no usable eye: default brown'
    iris = np.asarray(iris, np.float64)
    if iris[0] > iris[1] and iris[2] > iris[1]:
        # warm but bluer than green reads pink; natural brown irises have G > B
        iris = np.array([iris[0], iris[1], 0.75 * iris[1]])
        method += '; pink tint pulled into the brown gamut'
    out = {'iris_rgb_linear': np.clip(iris, 0, 1).round(4).tolist(), 'method': method,
           'eyes_measured': len(irises) or len(mono_lum), 'eyes_used': n_used if spread else 0,
           'spread_factor': None if spread is None else round(spread, 3), 'photos': per_photo}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1)
    print(json.dumps({k: out[k] for k in ('iris_rgb_linear', 'method', 'eyes_measured', 'eyes_used', 'spread_factor')}))


if __name__ == '__main__':
    main()
