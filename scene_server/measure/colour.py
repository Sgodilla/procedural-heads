"""skin_colour: per-region colour on MediaPipe's 478 points and the selfie segmenter's face-skin class, with ONE Lab
conversion (lab.py). The regions, their painting order and the skin reference are harness/face_regions.py's (REGIONS,
PRIORITY, SKIN_REF, HOLES, label_map), copied so the measure service does not import harness/ (compare.py beside it
loads onnxruntime). BUILD_PLAN s1.5: the MediaPipe path instead of measure_paths' FaceID crop; left and right merged.

  r = skin_colour(rgb_u8, pts, cm)
  r['skin']            the skin reference (forehead + both cheeks + nose, face-skin pixels): L, a, b (medians of the
                       per-pixel Lab), ita, lab_of_median_rgb (face_regions' form), n_px
  r['regions'][name]   the same per merged region (cheek, under_eye, lid, jaw, brow, forehead, nose, lips, ...)
  r['brow_thickness_pct_iod']   face_regions' brow measure (upper to lower brow rows, % of the eye-corner distance)
Pixels: 3x3-eroded region masks; skin-only regions keep the segmenter's class 3 (face skin) only. The skin reference
pools its four regions' pixels WITHOUT the per-region erosion, as face_regions.measure_image does (parity: exact).
"""
import numpy as np

from . import lab as LAB

LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
LIPS_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
EYE_R = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
EYE_L = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
REGIONS = {
    'lips': ('poly', LIPS_OUTER, False),
    'brow_R': ('poly', [70, 63, 105, 66, 107, 55, 65, 52, 53, 46], False),
    'brow_L': ('poly', [300, 293, 334, 296, 336, 285, 295, 282, 283, 276], False),
    'upper_lip': ('hull', [98, 327, 2, 97, 326, 164, 167, 393, 92, 322, 165, 391, 61, 291, 185, 40, 39, 37, 0, 267,
                           269, 270, 409], False),
    'chin': ('hull', [17, 84, 314, 181, 405, 18, 83, 313, 182, 406, 201, 421, 200, 199, 175, 208, 428, 171, 396,
                      152, 148, 377], False),
    'nose': ('hull', [168, 6, 197, 195, 5, 4, 1, 2, 98, 327, 64, 294, 48, 278, 45, 275, 220, 440], True),
    'lid_R': ('poly', [246, 161, 160, 159, 158, 157, 173, 189, 221, 222, 223, 224, 225, 113], True),
    'lid_L': ('poly', [466, 388, 387, 386, 385, 384, 398, 413, 441, 442, 443, 444, 445, 342], True),
    'under_eye_R': ('poly', [130, 25, 110, 24, 23, 22, 26, 112, 243, 245, 128, 121, 120, 119, 118, 117, 111, 143],
                    True),
    'under_eye_L': ('poly', [359, 255, 339, 254, 253, 252, 256, 341, 463, 465, 357, 350, 349, 348, 347, 346, 340,
                             372], True),
    'cheek_R': ('hull', [117, 118, 119, 101, 36, 205, 187, 123, 50, 116], True),
    'cheek_L': ('hull', [346, 347, 348, 330, 266, 425, 411, 352, 280, 345], True),
    'jaw_R': ('hull', [61, 205, 93, 132, 58, 172, 136, 150, 149, 176, 148], False),
    'jaw_L': ('hull', [291, 425, 323, 361, 288, 397, 365, 379, 378, 400, 377], False),
    'forehead': ('hull', [103, 67, 109, 10, 338, 297, 332, 108, 151, 337, 69, 299, 104, 333, 9, 70, 63, 105, 66, 107,
                          336, 296, 334, 293, 300], True),
}
PRIORITY = ['lips', 'brow_R', 'brow_L', 'upper_lip', 'chin', 'nose', 'lid_R', 'lid_L', 'under_eye_R',
            'under_eye_L', 'cheek_R', 'cheek_L', 'jaw_R', 'jaw_L', 'forehead']
SKIN_REF = ['forehead', 'cheek_R', 'cheek_L', 'nose']
HOLES = [EYE_R, EYE_L, LIPS_INNER]
MERGED = {'cheek': ('cheek_R', 'cheek_L'), 'under_eye': ('under_eye_R', 'under_eye_L'), 'lid': ('lid_R', 'lid_L'),
          'jaw': ('jaw_R', 'jaw_L'), 'brow': ('brow_R', 'brow_L'), 'forehead': ('forehead',), 'nose': ('nose',),
          'lips': ('lips',), 'upper_lip': ('upper_lip',), 'chin': ('chin',)}
FACE_SKIN = 3


def region_ring(name, pts):
    import cv2
    kind, ids, _ = REGIONS[name]
    P = np.asarray(pts, np.float64)[ids]
    if kind == 'hull':
        P = cv2.convexHull(P.astype(np.float32)).reshape(-1, 2).astype(np.float64)
    return P


def label_map(pts, shape):
    """(H, W) int16: index into PRIORITY, -1 for none (face_regions.label_map)."""
    import cv2
    H, W = shape
    lab = np.full((H, W), -1, np.int16)
    hole = np.zeros((H, W), np.uint8)
    for ring in HOLES:
        cv2.fillPoly(hole, [np.round(np.asarray(pts)[ring] * 8).astype(np.int32)], 1, shift=3)
    for i in reversed(range(len(PRIORITY))):
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.round(region_ring(PRIORITY[i], pts) * 8).astype(np.int32)], 1, shift=3)
        lab[m > 0] = i
    lab[hole > 0] = -1
    return lab


def region_masks(pts, cm, shape, keep=None, lab=None):
    """{region: bool mask}: 3x3-eroded region, skin-only regions AND face skin (cm == 3); keep (H, W) bool, optional,
    is ANDed in as well (e.g. a truth mask of bare skin). lab: label_map(pts, shape) when already computed."""
    import cv2
    lab = label_map(pts, shape) if lab is None else lab
    out = {}
    for i, name in enumerate(PRIORITY):
        sel = cv2.erode((lab == i).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        if REGIONS[name][2] and cm is not None:
            sel &= cm == FACE_SKIN
        if keep is not None:
            sel &= keep
        out[name] = sel
    return out


def skin_colour(rgb_u8=None, pts=None, cm=None, lin=None, keep=None, min_px=200):
    """Region colours of one image. rgb_u8 (H, W, 3) sRGB 8-bit RGB order, or lin (H, W, 3) linear RGB (e.g. a
    render's albedo pass); pts (478, 2) px; cm the category mask (None: no face-skin restriction)."""
    if lin is None:
        lin = LAB.u8_to_lin(rgb_u8)
    H, W = lin.shape[:2]
    lab = label_map(pts, (H, W))
    masks = region_masks(pts, cm, (H, W), keep, lab)
    out = {'regions': {}, 'n_region_px': {k: int(v.sum()) for k, v in masks.items()}}
    for name, parts in MERGED.items():
        sel = np.zeros((H, W), bool)
        for p in parts:
            sel |= masks[p]
        out['regions'][name] = LAB.stats(lin[sel], min_px=min_px)
    ref = np.isin(lab, [PRIORITY.index(r) for r in SKIN_REF])     # pooled, not eroded (face_regions.measure_image)
    if cm is not None:
        ref &= cm == FACE_SKIN
    if keep is not None:
        ref &= keep
    out['skin'] = LAB.stats(lin[ref], min_px=min_px)
    P = np.asarray(pts, np.float64)
    iod = float(np.linalg.norm(P[33] - P[263]))
    up_r, lo_r = [70, 63, 105, 66, 107], [46, 53, 52, 65, 55]
    up_l, lo_l = [300, 293, 334, 296, 336], [276, 283, 282, 295, 285]
    out['brow_thickness_pct_iod'] = {
        'R': round(float(np.linalg.norm(P[up_r] - P[lo_r], axis=1).mean() / iod * 100), 2),
        'L': round(float(np.linalg.norm(P[up_l] - P[lo_l], axis=1).mean() / iod * 100), 2)}
    out['iod_px'] = round(iod, 1)
    return out
