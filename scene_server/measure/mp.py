"""The ONE MediaPipe wrapper of the measure functions (BUILD_PLAN s1.5): Face Landmarker (478 points, 52 blendshape
scores, the 4x4 facial transformation matrix), TTA9 and the selfie multiclass segmenter. CPU, IMAGE mode, one face.

Ported from design/primitives/e9_observe/e9_detect.py (Detector.detect, warp_detect, TTA9: same options, same warps,
same median) and harness/compare.py MP.segment / e3_hair/e3_obs.py (the category mask, resized NEAREST to the image).
Pose angles: e3_obs.pose_from_R (R0's formula). Models: assets/models/mediapipe (Apache 2.0), sha256-pinned.

  M = MediaPipe()
  d = M.detect_tta9(rgb)        # {'pts' (478, 2) px median of 9, 'pts_plain', 'z', 'bs', 'bs_names', 'mat', 'pose',
                                #  'n_found' (0-9), 'found', 'sd_px'} or None when the plain pass finds no face
  cm = M.segment(rgb)           # (H, W) uint8: 0 background, 1 hair, 2 body skin, 3 face skin, 4 clothes, 5 others
"""
import math

import numpy as np

from . import frozen

TTA9 = [(0, 0, 1.0, 0.0), (6, 0, 1.0, 0.0), (-6, 0, 1.0, 0.0), (0, 6, 1.0, 0.0), (0, -6, 1.0, 0.0),
        (0, 0, 0.94, 0.0), (0, 0, 1.06, 0.0), (0, 0, 1.0, 3.0), (0, 0, 1.0, -3.0)]
SEG_NAMES = ['background', 'hair', 'body_skin', 'face_skin', 'clothes', 'others']
FOUND_MIN = 7          # 'found': the plain pass finds the face and at least 7 of the 9 TTA passes do (defined here)


def pose_from_R(R):
    """(yaw, pitch, roll) in degrees from the facial matrix's rotation (e3_obs.pose_from_R, R0 stage A)."""
    yaw = math.degrees(math.atan2(R[0, 2], R[2, 2]))
    pitch = math.degrees(math.atan2(-R[1, 2], math.hypot(R[0, 2], R[2, 2])))
    roll = math.degrees(math.atan2(R[1, 0], R[1, 1]))
    return yaw, pitch, roll


class MediaPipe:
    def __init__(self, segmenter=True):
        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        cv2.setNumThreads(1)
        self.cv2, self.mp = cv2, mp
        self.lmk = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=frozen('face_landmarker')),
            running_mode=vision.RunningMode.IMAGE, num_faces=1, output_face_blendshapes=True,
            output_facial_transformation_matrixes=True))
        self.seg = None
        if segmenter:
            self.seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
                base_options=BaseOptions(model_asset_path=frozen('segmenter')),
                running_mode=vision.RunningMode.IMAGE, output_category_mask=True))
        C = vision.FaceLandmarksConnections

        def idx(conns):
            return sorted({c.start for c in conns} | {c.end for c in conns})
        self.regions = {'left_eye': idx(C.FACE_LANDMARKS_LEFT_EYE), 'right_eye': idx(C.FACE_LANDMARKS_RIGHT_EYE),
                        'left_brow': idx(C.FACE_LANDMARKS_LEFT_EYEBROW),
                        'right_brow': idx(C.FACE_LANDMARKS_RIGHT_EYEBROW), 'lips': idx(C.FACE_LANDMARKS_LIPS),
                        'face_oval': idx(C.FACE_LANDMARKS_FACE_OVAL)}

    def image(self, rgb):
        return self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))

    def detect(self, rgb):
        """One plain pass (e9_detect.Detector.detect). None when no face is found."""
        r = self.lmk.detect(self.image(rgb))
        if not r.face_landmarks:
            return None
        h, w = rgb.shape[:2]
        lm = r.face_landmarks[0]
        pts = np.array([[p.x * w, p.y * h] for p in lm], np.float64)
        z = np.array([p.z * w for p in lm], np.float64)
        bs = np.array([c.score for c in r.face_blendshapes[0]], np.float64) if r.face_blendshapes else None
        names = [c.category_name for c in r.face_blendshapes[0]] if r.face_blendshapes else None
        mat = np.array(r.facial_transformation_matrixes[0], np.float64) if r.facial_transformation_matrixes else None
        return {'pts': pts, 'z': z, 'bs': bs, 'bs_names': names, 'mat': mat}

    def warp_detect(self, rgb, dx, dy, s, rot):
        """e9_detect.warp_detect: detect on a similarity-warped copy, points mapped back through the inverse warp."""
        cv2 = self.cv2
        h, w = rgb.shape[:2]
        if dx == 0 and dy == 0 and s == 1.0 and rot == 0.0:
            return self.detect(rgb)
        A = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), rot, s)
        A[:, 2] += (dx, dy)
        img = cv2.warpAffine(rgb, A, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        r = self.detect(img)
        if r is None:
            return None
        Ai = cv2.invertAffineTransform(A)
        r['pts'] = r['pts'] @ Ai[:, :2].T + Ai[:, 2]
        return r

    def detect_tta9(self, rgb):
        """The plain pass + 8 warped passes; 'pts' = the per-point median of the passes that found a face (E9's
        'pts'), blendshapes / matrix / z from the plain pass. sd_px = the median over the 478 points of the RMS distance
        of the passes to the median point (pixels). None when the plain pass finds no face (E9's 'ok' rule)."""
        dets = [self.warp_detect(rgb, *t) for t in TTA9]
        d0 = dets[0]
        if d0 is None:
            return None
        good = np.stack([d['pts'] for d in dets if d is not None])
        med = np.median(good, 0)
        rms = np.sqrt(((good - med[None]) ** 2).sum(-1).mean(0))
        out = dict(d0)
        out.update(pts=med, pts_plain=d0['pts'], n_found=int(len(good)), found=bool(len(good) >= FOUND_MIN),
                   sd_px=round(float(np.median(rms)), 4))
        out['pose'] = [round(v, 2) for v in pose_from_R(d0['mat'][:3, :3])] if d0['mat'] is not None else None
        return out

    def segment(self, rgb):
        """Category mask at the image's size (NEAREST), as harness/compare.MP.segment + e3_obs.Observer.observe."""
        r = self.seg.segment(self.image(rgb))
        m = np.asarray(r.category_mask.numpy_view()).copy()
        m = m.reshape(m.shape[0], m.shape[1]).astype(np.uint8)
        H, W = rgb.shape[:2]
        if m.shape != (H, W):
            m = self.cv2.resize(m, (W, H), interpolation=self.cv2.INTER_NEAREST)
        return m


def shares(cm, box=None):
    """Segment class shares (S64 'segment'): fraction of each of the 6 classes in the image or in box (x0, y0, x1, y1)."""
    if box is not None:
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        cm = cm[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
    n = np.bincount(cm.ravel(), minlength=6)[:6].astype(np.float64)
    tot = max(float(n.sum()), 1.0)
    return {SEG_NAMES[i]: round(float(n[i] / tot), 4) for i in range(6)}
