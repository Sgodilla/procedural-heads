"""compare: measure a render against reference photos with pretrained perception models (no 3D ground truth).

  venv_tools/bin/python -I harness/compare.py --refs a.jpg [b.jpg ...] --renders r1.png [r2.png ...] [--out res.json]

What it reports (photos and renders go through exactly the same models):
  identity   ArcFace R50 (InsightFace buffalo_l, SCRFD detection + 5-point alignment) cosine similarity of every
             render to every reference; ref_ref = similarity between the reference photos themselves (the
             ceiling a render can be expected to reach); ratio = best render similarity / ceiling.
  landmarks  MediaPipe Face Landmarker (478 points). For each render, the reference with the closest head yaw;
             after a similarity alignment on stable points, per-region offsets and shape ratios in % of the
             inter-ocular distance (render minus reference).
  masks      MediaPipe multiclass selfie segmentation (hair, body skin, face skin, clothes, other) after aligning
             person (or face) bounding boxes; IoU per class and for the silhouette.
  color      median CIELAB of face skin and hair (render vs the median over colour references; black-and-white or
             sepia references are skipped), delta E 76, delta_ab (chroma only, less sensitive to exposure) and
             delta_L. Lighting differs between a photo and a render, so read differences above about 10 as
             meaningful and small ones as noise.
Licences: buffalo_l models are for non-commercial research; MediaPipe models are Apache-2.0.

Pairs mode (env v2: the render is made from the reference photo's own estimated pose, so each pair is compared as is):
  venv_tools/bin/python -I harness/compare.py --pairs ref1.png=render1.png [ref2.png=render2.png ...]
per pair: landmark_error_pct_iod (MediaPipe's 468 face-mesh points after a similarity alignment on all of them: a
shape distance, lower is better), the named measures above, hair and silhouette mask overlap, and ArcFace cosine
(logged; not for the agent: it rewards exaggerated faces, notes/r1_results.md section 3).
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, 'assets', 'models')
ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655],
                        [70.7299, 92.2041]], dtype=np.float32)


def umeyama(src, dst):
    """Similarity transform (2x3) mapping src points onto dst (least squares)."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s0, d0 = src - mu_s, dst - mu_d
    cov = d0.T @ s0 / len(src)
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[1, 1] = -1
    R = U @ D @ Vt
    var = (s0 ** 2).sum() / len(src)
    scale = (S * np.diag(D)).sum() / var if var > 0 else 1.0
    t = mu_d - scale * R @ mu_s
    return np.hstack([scale * R, t[:, None]])


class FaceID:
    def __init__(self):
        d = os.path.join(MODELS, 'buffalo_l')
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.det = ort.InferenceSession(os.path.join(d, 'det_10g.onnx'), so, providers=['CPUExecutionProvider'])
        self.rec = ort.InferenceSession(os.path.join(d, 'w600k_r50.onnx'), so, providers=['CPUExecutionProvider'])
        self.det_in = self.det.get_inputs()[0].name
        self.det_out = [o.name for o in self.det.get_outputs()]
        self.rec_in = self.rec.get_inputs()[0].name

    def detect(self, img, size=640, thresh=0.5):
        h, w = img.shape[:2]
        scale = size / max(h, w)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        canvas = np.zeros((size, size, 3), np.uint8)
        canvas[:nh, :nw] = cv2.resize(img, (nw, nh))
        blob = cv2.dnn.blobFromImage(canvas, 1 / 128.0, (size, size), (127.5, 127.5, 127.5), swapRB=True)
        outs = self.det.run(self.det_out, {self.det_in: blob})
        outs = [o[0] if o.ndim == 3 else o for o in outs]
        boxes, scores, kpss = [], [], []
        for i, stride in enumerate((8, 16, 32)):
            sc, bb, kp = outs[i][:, 0], outs[i + 3] * stride, outs[i + 6] * stride
            fh, fw = size // stride, size // stride
            ctr = np.stack(np.mgrid[:fh, :fw][::-1], axis=-1).astype(np.float32).reshape(-1, 2) * stride
            ctr = np.repeat(ctr, 2, axis=0)
            keep = np.where(sc >= thresh)[0]
            if not len(keep):
                continue
            c = ctr[keep]
            b = np.stack([c[:, 0] - bb[keep, 0], c[:, 1] - bb[keep, 1], c[:, 0] + bb[keep, 2], c[:, 1] + bb[keep, 3]], 1)
            k = np.stack([c[:, 0:1] + kp[keep, 0::2], c[:, 1:2] + kp[keep, 1::2]], axis=-1)
            boxes.append(b); scores.append(sc[keep]); kpss.append(k)
        if not boxes:
            return []
        boxes, scores, kpss = np.concatenate(boxes) / scale, np.concatenate(scores), np.concatenate(kpss) / scale
        idx = cv2.dnn.NMSBoxes([[float(x1), float(y1), float(x2 - x1), float(y2 - y1)] for x1, y1, x2, y2 in boxes],
                               scores.tolist(), thresh, 0.4)
        idx = np.array(idx).reshape(-1)
        return [{'box': boxes[i].tolist(), 'score': float(scores[i]), 'kps': kpss[i]} for i in idx]

    def embed(self, img):
        faces = self.detect(img)
        if not faces:
            return None, None
        f = max(faces, key=lambda f: (f['box'][2] - f['box'][0]) * (f['box'][3] - f['box'][1]))
        M = umeyama(f['kps'], ARCFACE_DST)
        crop = cv2.warpAffine(img, M, (112, 112), borderValue=0)
        blob = cv2.dnn.blobFromImage(crop, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        e = self.rec.run(None, {self.rec_in: blob})[0][0]
        return e / np.linalg.norm(e), f


class MP:
    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self.mp, self.vision = mp, vision
        self.lmk = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=os.path.join(MODELS, 'mediapipe', 'face_landmarker.task')),
            running_mode=vision.RunningMode.IMAGE, num_faces=1, output_facial_transformation_matrixes=True))
        self.seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=os.path.join(MODELS, 'mediapipe',
                                                                   'selfie_multiclass_256x256.tflite')),
            running_mode=vision.RunningMode.IMAGE, output_category_mask=True))
        C = vision.FaceLandmarksConnections
        def idx(conns):
            return sorted({c.start for c in conns} | {c.end for c in conns})
        self.regions = {'face_oval': idx(C.FACE_LANDMARKS_FACE_OVAL), 'lips': idx(C.FACE_LANDMARKS_LIPS),
                        'left_eye': idx(C.FACE_LANDMARKS_LEFT_EYE), 'right_eye': idx(C.FACE_LANDMARKS_RIGHT_EYE),
                        'left_brow': idx(C.FACE_LANDMARKS_LEFT_EYEBROW),
                        'right_brow': idx(C.FACE_LANDMARKS_RIGHT_EYEBROW)}
        if hasattr(C, 'FACE_LANDMARKS_NOSE'):
            self.regions['nose'] = idx(C.FACE_LANDMARKS_NOSE)
        else:
            self.regions['nose'] = [1, 2, 4, 5, 6, 19, 45, 48, 64, 94, 97, 98, 115, 168, 195, 197, 220, 275, 278, 294,
                                    326, 327, 344, 440]

    def image(self, rgb):
        return self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))

    def landmarks(self, rgb):
        r = self.lmk.detect(self.image(rgb))
        if not r.face_landmarks:
            return None
        h, w = rgb.shape[:2]
        pts = np.array([[p.x * w, p.y * h] for p in r.face_landmarks[0]], np.float64)
        z = np.array([p.z * w for p in r.face_landmarks[0]], np.float64)
        yaw = None
        if r.facial_transformation_matrixes:
            R = np.array(r.facial_transformation_matrixes[0])[:3, :3]
            yaw = math.degrees(math.atan2(R[0, 2], R[2, 2]))
        return {'pts': pts, 'z': z, 'yaw': yaw}

    def segment(self, rgb):
        r = self.seg.segment(self.image(rgb))
        m = np.asarray(r.category_mask.numpy_view()).copy()
        return m.reshape(m.shape[0], m.shape[1]).astype(np.uint8)


CROP = 768  # side of the face-centred crop that landmarks, masks and colour are measured on


def face_crop(bgr, face):
    """Square crop centred on the detected face (3x the face box, shifted up for hair), resampled to CROP px, so
    photos and renders are measured at the same scale and MediaPipe sees a portrait-sized face."""
    x0, y0, x1, y1 = face['box']
    side = 3.0 * max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 - 0.15 * (y1 - y0)
    k = CROP / side
    img = bgr
    if k < 1:
        img = cv2.resize(bgr, (max(1, round(bgr.shape[1] * k)), max(1, round(bgr.shape[0] * k))),
                         interpolation=cv2.INTER_AREA)
        cx, cy, k2 = cx * k, cy * k, 1.0
    else:
        k2 = k
    M = np.float32([[k2, 0, CROP / 2 - k2 * cx], [0, k2, CROP / 2 - k2 * cy]])
    return cv2.warpAffine(img, M, (CROP, CROP), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=(128, 128, 128))


CLASSES = {1: 'hair', 2: 'body_skin', 3: 'face_skin', 4: 'clothes', 5: 'other'}
# Stable points for alignment: eye corners, nose bridge and tip, cheekbones.
STABLE = [33, 133, 362, 263, 168, 6, 197, 1, 234, 454]


def landmark_compare(ref, ren, regions):
    a, b = ref['pts'], ren['pts']
    iod = np.linalg.norm(a[33] - a[263])
    M = umeyama(b[STABLE], a[STABLE])
    b2 = (M[:, :2] @ b.T).T + M[:, 2]
    out = {'iod_px_ref': round(float(iod), 1), 'yaw_ref': ref['yaw'], 'yaw_render': ren['yaw'], 'offset_pct_iod': {},
           'shape_pct_iod': {}}
    for name, ids in regions.items():
        d = np.linalg.norm(b2[ids] - a[ids], axis=1).mean() / iod * 100
        out['offset_pct_iod'][name] = round(float(d), 1)

    def width(p, i, j):
        return np.linalg.norm(p[i] - p[j]) / iod * 100
    for name, (i, j) in {'face_width_cheeks': (234, 454), 'jaw_width': (172, 397), 'nose_width': (129, 358),
                         'mouth_width': (61, 291), 'face_height': (10, 152), 'nose_length': (168, 2),
                         'chin_to_mouth': (17, 152), 'brow_to_eye_left': (105, 159)}.items():
        out['shape_pct_iod'][name] = round(float(width(b2, i, j) - width(a, i, j)), 1)
    return out


def mask_compare(ref_m, ren_m, ref_lm=None, ren_lm=None, size=256):
    def crop(m, lm):
        if lm is not None:
            x0, y0 = lm['pts'].min(0)
            x1, y1 = lm['pts'].max(0)
            cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * 1.1
            x0, x1, y0, y1 = cx - half, cx + half, cy - half * 1.2, cy + half * 1.0
        else:
            ys, xs = np.nonzero(m)
            if not len(xs):
                return None
            x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        M = np.float32([[size / max(x1 - x0, 1), 0, -x0 * size / max(x1 - x0, 1)],
                        [0, size / max(y1 - y0, 1), -y0 * size / max(y1 - y0, 1)]])
        return cv2.warpAffine(m, M, (size, size), flags=cv2.INTER_NEAREST, borderValue=0)
    face_mode = ref_lm is not None and ren_lm is not None
    A = crop(ref_m, ref_lm if face_mode else None)
    B = crop(ren_m, ren_lm if face_mode else None)
    if A is None or B is None:
        return None
    out = {'aligned_on': 'face' if face_mode else 'person'}
    sil_a, sil_b = A > 0, B > 0
    out['silhouette_iou'] = round(float((sil_a & sil_b).sum() / max((sil_a | sil_b).sum(), 1)), 3)
    n = float(size * size)
    for k, name in CLASSES.items():
        ma, mb = A == k, B == k
        sa, sb = int(ma.sum()), int(mb.sum())
        if sa < 50 and sb < 50:
            continue
        e = {'ref_frac': round(sa / n, 3), 'render_frac': round(sb / n, 3)}
        if sa >= 50 and sb >= 50:
            e['iou'] = round(float((ma & mb).sum() / (ma | mb).sum()), 3)
        out[name] = e
    return out


def is_monochrome(bgr):
    """Black-and-white or single-toned (sepia) photo: chroma barely varies across the image."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    a, b = lab[..., 1] - 128, lab[..., 2] - 128
    if float(a.std()) < 3.0 and float(b.std()) < 3.0:
        return True
    sel = np.hypot(a, b) > 4
    if sel.mean() < 0.05:
        return True
    # Toned prints: chroma varies with brightness but the hue stays in a narrow band (colour photos: 40-50 deg).
    # A narrow band alone is not enough: a colour render of a face on a grey background also has one hue (skin, hair:
    # hue std 4-12 deg) but strong chroma (90th percentile 15-22; R1 references); toned prints stay below ~8.
    hue = np.degrees(np.arctan2(b[sel], a[sel]))
    return float(hue.std()) < 15.0 and float(np.percentile(np.hypot(a, b), 90)) < 12.0


def median_lab(bgr, mask, k):
    """Median CIELAB (L 0-100, a, b) of a class region, after eroding its edge; None if the region is small."""
    sel = (mask == k).astype(np.uint8)
    sel = cv2.erode(sel, np.ones((5, 5), np.uint8)) > 0
    if sel.sum() < 200:
        return None
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    v = np.median(lab[sel], axis=0)
    return [round(float(v[0] * 100 / 255), 1), round(float(v[1] - 128), 1), round(float(v[2] - 128), 1)]


_MODELS = {}


def load(paths):
    """Run the perception models once per image. Returns {path: analysis}."""
    if not _MODELS:
        _MODELS['fid'], _MODELS['mp'] = FaceID(), MP()
    fid, mp = _MODELS['fid'], _MODELS['mp']
    data = {}
    for p in paths:
        bgr = cv2.imread(p, cv2.IMREAD_COLOR)
        if bgr is None:
            raise SystemExit(f'cannot read {p}')
        h, w = bgr.shape[:2]
        if max(h, w) > 1600:
            s = 1600 / max(h, w)
            bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        emb, face = fid.embed(bgr)
        work = face_crop(bgr, face) if face is not None else bgr
        rgb = cv2.cvtColor(work, cv2.COLOR_BGR2RGB)
        data[p] = {'bgr': work, 'emb': emb, 'face': face, 'cropped': face is not None, 'lm': mp.landmarks(rgb),
                   'seg': mp.segment(rgb), 'mono': is_monochrome(bgr)}
    return data


def run(refs, renders):
    return measure(load(list(dict.fromkeys(refs + renders))), refs, renders)


def measure(data, refs, renders):
    mp = _MODELS['mp']
    res = {'faces_found': {os.path.basename(p): data[p]['emb'] is not None for p in dict.fromkeys(refs + renders)}}
    ident = {'pairs': []}
    for r in renders:
        for f in refs:
            if data[r]['emb'] is not None and data[f]['emb'] is not None:
                ident['pairs'].append([os.path.basename(f), os.path.basename(r),
                                       round(float(data[r]['emb'] @ data[f]['emb']), 3)])
    rr = [float(data[a]['emb'] @ data[b]['emb']) for i, a in enumerate(refs) for b in refs[i + 1:]
          if data[a]['emb'] is not None and data[b]['emb'] is not None]
    if rr:
        ident['ref_ref_mean'] = round(float(np.mean(rr)), 3)
    if ident['pairs']:
        best = {}
        for f, r, c in ident['pairs']:
            best[r] = max(best.get(r, -1), c)
        ident['best_per_render'] = best
        top = max(best.values())
        ident['best'] = round(top, 3)
        if rr:
            ident['ratio_to_ceiling'] = round(top / max(np.mean(rr), 1e-3), 3)
    res['identity'] = ident
    res['geometry'], res['masks'], res['color'] = {}, {}, {}
    mono = [f for f in refs if data[f]['mono']]
    color_refs = [f for f in refs if f not in mono]
    ref_lms = [(f, data[f]['lm']) for f in refs if data[f]['lm'] is not None]
    for r in renders:
        name = os.path.basename(r)
        lm = data[r]['lm']
        if lm is not None and ref_lms:
            if lm['yaw'] is not None and all(x[1]['yaw'] is not None for x in ref_lms):
                f, flm = min(ref_lms, key=lambda x: abs(x[1]['yaw'] - lm['yaw']))
            else:
                f, flm = ref_lms[0]
            g = landmark_compare(flm, lm, mp.regions)
            g['ref'] = os.path.basename(f)
            res['geometry'][name] = g
            mf = f
        else:
            mf = refs[0]
        ref_face = data[mf]['lm'] if (lm is not None and data[mf]['lm'] is not None) else None
        m = mask_compare(data[mf]['seg'], data[r]['seg'], ref_face, lm if ref_face is not None else None)
        if m:
            m['ref'] = os.path.basename(mf)
            res['masks'][name] = m
        c = {}
        for k, cname in ((3, 'face_skin'), (1, 'hair')):
            b = median_lab(data[r]['bgr'], data[r]['seg'], k)
            ref_vals = [v for v in (median_lab(data[f]['bgr'], data[f]['seg'], k) for f in color_refs) if v]
            if b and ref_vals:
                a = np.median(np.array(ref_vals), axis=0).round(1).tolist()
                c[cname] = {'ref_lab': a, 'render_lab': b,
                            'delta_e': round(float(np.linalg.norm(np.subtract(a, b))), 1),
                            'delta_ab': round(float(np.linalg.norm(np.subtract(a[1:], b[1:]))), 1),
                            'delta_L': round(float(b[0] - a[0]), 1)}
        if c:
            res['color'][name] = c
    res['color_refs'] = [os.path.basename(f) for f in color_refs]
    if mono:
        res['monochrome_refs_skipped_for_color'] = [os.path.basename(f) for f in mono]
    return res


MESH = 468   # MediaPipe face-mesh points (468-477 are the irises: gaze, not shape)
LM_VARIANT = os.environ.get('CHARGEN_LM_VARIANT', 'deep25')   # compare v3; 'all' = compare v2's mean over 468
NAMED = {'face_width_cheeks': 'cheekbone width', 'jaw_width': 'jaw width', 'nose_width': 'nose width',
         'mouth_width': 'mouth width', 'face_height': 'face height', 'nose_length': 'nose length',
         'chin_to_mouth': 'chin height', 'brow_to_eye_left': 'brow height'}


def pair_measure(data, ref, ren):
    """One reference photo against a render of the head from that photo's own pose."""
    a, b = data[ref], data[ren]
    out = {'ref': os.path.basename(ref), 'render': os.path.basename(ren)}
    if a['emb'] is not None and b['emb'] is not None:
        out['arcface_cos'] = round(float(a['emb'] @ b['emb']), 3)
    if a['lm'] is None or b['lm'] is None:
        out['error'] = 'no face landmarks in the ' + ('reference' if a['lm'] is None else 'render')
    else:
        g = landmark_compare(a['lm'], b['lm'], _MODELS['mp'].regions)
        P, Q = a['lm']['pts'][:MESH], b['lm']['pts'][:MESH]
        M = umeyama(Q, P)
        Q2 = (M[:, :2] @ Q.T).T + M[:, 2]
        iod = np.linalg.norm(P[33] - P[263])
        err_all = float(np.linalg.norm(Q2 - P, axis=1).mean() / iod * 100)
        z = a['lm'].get('z')
        if LM_VARIANT == 'deep25' and z is not None:
            # compare v3: leave out the quarter of the points that the reference's own depth estimate puts farthest
            # back (the hidden or grazing side, where the detector guesses), then align and average on the rest
            keep = z[:MESH] < np.quantile(z[:MESH], 0.75)
            M = umeyama(Q[keep], P[keep])
            Q2 = (M[:, :2] @ Q.T).T + M[:, 2]
            err = float(np.linalg.norm(Q2[keep] - P[keep], axis=1).mean() / iod * 100)
        else:
            err = err_all
        g['landmark_error_pct_iod'] = round(err, 2)
        g['landmark_error_all_pct_iod'] = round(err_all, 2)
        g['landmark_variant'] = LM_VARIANT if z is not None else 'all'
        out['geometry'] = g
    m = mask_compare(a['seg'], b['seg'], a['lm'], b['lm'] if a['lm'] is not None else None)
    if m:
        out['masks'] = m
    return out


def run_pairs(pairs):
    data = load(list(dict.fromkeys([p for pr in pairs for p in pr])))
    return {'pairs': [pair_measure(data, r, x) for r, x in pairs],
            'faces_found': {os.path.basename(p): data[p]['lm'] is not None for p in data}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--refs', nargs='+')
    ap.add_argument('--renders', nargs='+')
    ap.add_argument('--pairs', nargs='+', help='REF=RENDER: render made from the reference photo\'s estimated pose')
    ap.add_argument('--out')
    a = ap.parse_args()
    if a.pairs:
        res = run_pairs([tuple(x.split('=', 1)) for x in a.pairs])
    elif a.refs and a.renders:
        res = run(a.refs, a.renders)
    else:
        ap.error('give --pairs, or --refs and --renders')
    txt = json.dumps(res, indent=1)
    if a.out:
        with open(a.out, 'w') as f:
            f.write(txt)
    print(txt)


if __name__ == '__main__':
    sys.exit(main())
