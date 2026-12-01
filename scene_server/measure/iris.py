"""iris_colour: the eye-colour class of one image with the frozen look_v1 model (assets/calib/look_v1.json, sha256-pinned).

REVIEW1 Q7 item 1: look_model.aggregate takes harness/look_features.Extractor dicts (27 features, OpenCV 8-bit Lab), not
eyes_from_photo.eye_samples output. features() below is Extractor.__call__ ported onto the measure wrapper (mp.py), with
its OWN Lab (OpenCV 8-bit, rescaled to L 0-100): the classifier was trained on it, so it is exempt from the one-Lab
rule. The port drops harness/compare.py (onnxruntime) and nothing else; e10_parity.py checks it against
the original Extractor on the same images.

Classes: look_v1 has 6 ICT-trained classes (look_model.EYES). MetaHuman's mh_look has 7 (mh_eyes.CATEGORIES). The
pre-registered map is PRESET_TO_CLASS; amber has no look_v1 class and is scored by AMBER_RULE.
"""
import numpy as np

from . import frozen_json

EYES = ['brown', 'dark brown', 'hazel', 'blue', 'green', 'grey']          # look_model.EYES (look_v1's order)
GROUPS = {'skin': 'skin_L50', 'sclera': 'sclera_L', 'iris': 'iris_L', 'hair': 'hair_L50'}
TARGETS = {'skin_tone': (0.0, 1.0), 'hair_melanin': (0.0, 1.0), 'hair_redness': (0.0, 1.0), 'hair_length': (0.0, 0.30)}
PRESET_TO_CLASS = {'dark_brown': 'dark brown', 'brown': 'brown', 'hazel': 'hazel', 'blue': 'blue', 'green': 'green',
                   'grey': 'grey', 'amber': None}
AMBER_RULE = ("amber (mh_eyes: melanin 0.95, all pheomelanin) has no look_v1 class: it is left out of the 6-class "
              "accuracy and reported on its own; a read of 'hazel' or 'brown' counts as adjacent-correct")
ADJACENT = {('brown', 'dark brown'), ('dark brown', 'brown'), ('brown', 'hazel'), ('hazel', 'brown'),
            ('blue', 'grey'), ('grey', 'blue'), ('green', 'hazel'), ('hazel', 'green')}
IRISES = ((468, (469, 470, 471, 472)), (473, (474, 475, 476, 477)))
PATCHES = {'cheek_r': 50, 'cheek_l': 280, 'forehead': 151, 'chin': 199}
FEATURES = ['yaw_abs', 'skin_L10', 'skin_L50', 'skin_L90', 'skin_a', 'skin_b', 'skin_lit_L', 'skin_lit_a', 'skin_lit_b',
            'skin_shade_L', 'sclera_L', 'sclera_a', 'sclera_b', 'sclera_L80', 'iris_L', 'iris_a', 'iris_b',
            'hair_L10', 'hair_L50', 'hair_L90', 'hair_a', 'hair_b', 'hair_below_chin', 'hair_above_forehead',
            'hair_width', 'hair_area', 'hair_present']


def _lab8(bgr):
    import cv2
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0
    return lab


def is_monochrome(bgr):
    """harness/compare.is_monochrome."""
    import cv2
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    a, b = lab[..., 1] - 128, lab[..., 2] - 128
    if float(a.std()) < 3.0 and float(b.std()) < 3.0:
        return True
    sel = np.hypot(a, b) > 4
    if sel.mean() < 0.05:
        return True
    hue = np.degrees(np.arctan2(b[sel], a[sel]))
    return float(hue.std()) < 15.0 and float(np.percentile(np.hypot(a, b), 90)) < 12.0


def _hull_mask(shape, pts):
    import cv2
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(np.round(pts).astype(np.int32)), 1)
    return m > 0


def _disk(shape, c, r):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return np.hypot(xx - c[0], yy - c[1]) / max(r, 1e-6)


def sclera_mask(M, shape, P):
    """(H, W) bool: the sclera pixels features() reads (each eye opening's hull minus its iris disk x 1.15), as one
    mask on points P: E10's exposure anchor for the skin reading (arm 3's primary reading in E10_job.json v3; features()
    is unchanged)."""
    eyes = [sorted(M.regions['right_eye']), sorted(M.regions['left_eye'])]
    openings = [_hull_mask(shape, P[e]) for e in eyes]
    out = np.zeros(shape[:2], bool)
    for c_i, rim in IRISES:
        c = P[c_i]
        r = float(np.mean([np.linalg.norm(P[j] - c) for j in rim]))
        op = next((o for o in openings if o[int(np.clip(round(c[1]), 0, o.shape[0] - 1)),
                                           int(np.clip(round(c[0]), 0, o.shape[1] - 1))]), None)
        if op is None or r < 2:
            continue
        out |= op & (_disk(shape, c, r) > 1.15)
    return out


def sclera_mask_eroded(M, shape, P, frac):
    """Arm 3's report-only variant (b) (E10_job.json v3): sclera_mask's pixels, each eye's part eroded by
    round(frac x that eye's iris radius) px with an elliptic kernel (0 px: not eroded). Returns (mask, [px per eye])."""
    import cv2
    eyes = [sorted(M.regions['right_eye']), sorted(M.regions['left_eye'])]
    openings = [_hull_mask(shape, P[e]) for e in eyes]
    out, used = np.zeros(shape[:2], bool), []
    for c_i, rim in IRISES:
        c = P[c_i]
        r = float(np.mean([np.linalg.norm(P[j] - c) for j in rim]))
        op = next((o for o in openings if o[int(np.clip(round(c[1]), 0, o.shape[0] - 1)),
                                           int(np.clip(round(c[0]), 0, o.shape[1] - 1))]), None)
        if op is None or r < 2:
            continue
        m = op & (_disk(shape, c, r) > 1.15)
        e = int(round(frac * r))
        if e > 0:
            m = cv2.erode(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e + 1, 2 * e + 1))) > 0
        out |= m
        used.append(e)
    return out, used


def sclera_mask_truth(shape, P, eyeballs):
    """Arm 3's report-only variant (a) (E10_job.json v3): the pixels whose first recorded surface is an eyeball mesh,
    outside every iris disk x 1.15. eyeballs: {name: (H, W) bool} from the object-index pass (objindex.eyeballs). An
    eyeball counts only when a MediaPipe iris with radius >= 2 px has eyeball pixels inside its disk (the eyeball with
    the most such pixels is that iris's): its iris can then be cut out. Returns (mask, [eyeball names used])."""
    excl = np.zeros(shape[:2], bool)
    claimed = []
    for c_i, rim in IRISES:
        c = P[c_i]
        r = float(np.mean([np.linalg.norm(P[j] - c) for j in rim]))
        if r < 2:
            continue
        dd = _disk(shape, c, r)
        excl |= dd <= 1.15
        n = {k: int((m & (dd <= 1.0)).sum()) for k, m in eyeballs.items()}
        k = max(n, key=n.get, default=None)
        if k is not None and n[k] > 0 and k not in claimed:
            claimed.append(k)
    out = np.zeros(shape[:2], bool)
    for k in claimed:
        out |= eyeballs[k]
    return out & ~excl, claimed


def features(M, bgr):
    """look_features.Extractor.__call__ on an image array (BGR 8-bit); M an mp.MediaPipe. Returns the feature dict."""
    import cv2
    import math
    s = 1024 / max(bgr.shape[:2])
    if s < 1:
        bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    d = M.detect(rgb)
    if d is None:
        return {'error': 'no face found'}
    P = d['pts']
    yaw = math.degrees(math.atan2(d['mat'][0, 2], d['mat'][2, 2])) if d['mat'] is not None else None
    seg = M.segment(rgb)
    lab = _lab8(bgr)
    iod = float(np.linalg.norm(P[33] - P[263]))
    f = {'yaw_abs': abs(yaw) if yaw is not None else 0.0, 'iod_px': round(iod, 1)}
    mono = is_monochrome(bgr)
    f['mono'] = bool(mono)
    skin = cv2.erode((seg == 3).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if skin.sum() > 200:
        v = lab[skin]
        f.update(skin_L10=np.percentile(v[:, 0], 10), skin_L50=np.median(v[:, 0]), skin_L90=np.percentile(v[:, 0], 90),
                 skin_a=np.median(v[:, 1]), skin_b=np.median(v[:, 2]))
        pv = []
        for _name, i in PATCHES.items():
            m = (_disk(lab.shape, P[i], 0.18 * iod) < 1) & skin
            if m.sum() > 30:
                pv.append(np.median(lab[m], axis=0))
        if pv:
            pv = np.array(pv)
            lit, shade = pv[pv[:, 0].argmax()], pv[pv[:, 0].argmin()]
            f.update(skin_lit_L=lit[0], skin_lit_a=lit[1], skin_lit_b=lit[2], skin_shade_L=shade[0])
    eyes = [sorted(M.regions['right_eye']), sorted(M.regions['left_eye'])]
    scl, iri = [], []
    openings = [_hull_mask(lab.shape, P[e]) for e in eyes]
    for c_i, rim in IRISES:
        c = P[c_i]
        r = float(np.mean([np.linalg.norm(P[j] - c) for j in rim]))
        op = next((o for o in openings if o[int(np.clip(round(c[1]), 0, o.shape[0] - 1)),
                                           int(np.clip(round(c[0]), 0, o.shape[1] - 1))]), None)
        if op is None or r < 2:
            continue
        dd = _disk(lab.shape, c, r)
        sm = op & (dd > 1.15)
        im = op & (dd > 0.35) & (dd < 0.95)
        if sm.sum() > 15:
            scl.append(lab[sm])
        if im.sum() > 15:
            v = lab[im]
            iri.append(v[v[:, 0] <= np.percentile(v[:, 0], 90)])
    if scl:
        v = np.concatenate(scl)
        f.update(sclera_L=np.median(v[:, 0]), sclera_a=np.median(v[:, 1]), sclera_b=np.median(v[:, 2]),
                 sclera_L80=np.percentile(v[:, 0], 80))
    if iri:
        v = np.concatenate(iri)
        f.update(iris_L=np.median(v[:, 0]), iris_a=np.median(v[:, 1]), iris_b=np.median(v[:, 2]), iris_px=int(len(v)))
    hair = seg == 1
    face_h = float(np.linalg.norm(P[10] - P[152]))
    face_w = float(np.linalg.norm(P[234] - P[454]))
    oval = _hull_mask(lab.shape, P[M.regions['face_oval']])
    f['hair_present'] = float(hair.sum() > 0.02 * oval.sum())
    he = cv2.erode(hair.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if he.sum() > 200:
        v = lab[he]
        f.update(hair_L10=np.percentile(v[:, 0], 10), hair_L50=np.median(v[:, 0]), hair_L90=np.percentile(v[:, 0], 90),
                 hair_a=np.median(v[:, 1]), hair_b=np.median(v[:, 2]))
    if hair.sum() > 50:
        ys, xs = np.nonzero(hair)
        f.update(hair_below_chin=(ys.max() - P[152][1]) / face_h, hair_above_forehead=(P[10][1] - ys.min()) / face_h,
                 hair_width=(np.percentile(xs, 99) - np.percentile(xs, 1)) / face_w,
                 hair_area=float(hair.sum()) / max(float(oval.sum()), 1.0))
    else:
        f.update(hair_below_chin=0.0, hair_above_forehead=0.0, hair_width=0.0, hair_area=0.0)
    if mono:
        for k in list(f):
            if k.endswith(('_a', '_b')) or k.startswith(('iris_', 'hair_L', 'skin_L', 'skin_lit', 'skin_shade', 'sclera_')):
                f.pop(k, None)
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating, int, np.integer)) and not isinstance(v, bool)
                else v) for k, v in f.items()}


# ---- look_model (pure numpy), unchanged formulas
def _design(rows, feats, mean, std):
    n, d = len(rows), len(feats)
    Z = np.zeros((n, d))
    miss = np.zeros((n, len(GROUPS) + 1))
    for r, f in enumerate(rows):
        for i, k in enumerate(feats):
            v = f.get(k)
            Z[r, i] = 0.0 if v is None or not np.isfinite(v) else (float(v) - mean[i]) / std[i]
        for g, (_name, key) in enumerate(GROUPS.items()):
            miss[r, g] = float(f.get(key) is None)
        miss[r, -1] = float(bool(f.get('mono')))
    iu = np.triu_indices(d)
    Q = (Z[:, :, None] * Z[:, None, :])[:, iu[0], iu[1]]
    return np.concatenate([Z, Q, miss], 1)


def _softmax(S):
    S = S - S.max(1, keepdims=True)
    E = np.exp(S)
    return E / E.sum(1, keepdims=True)


def classify(rows, model=None):
    """look_model.aggregate over one task's images (feature dicts) -> {'eyes', 'eyes_p', 'n_photos', ...}."""
    model = model or frozen_json('look_v1')
    rows = [f for f in rows if not f.get('error')]
    if not rows:
        return {'error': 'no face found in any reference'}
    X = _design(rows, model['features'], np.array(model['mean']), np.array(model['std']))
    per = {}
    for t, (lo, hi) in TARGETS.items():
        m = model['ridge'][t]
        per[t] = np.clip(X @ np.array(m['w']) + m['b'], lo, hi)
    Lg = model['logistic']
    per['eyes_p'] = _softmax(X @ np.array(Lg['W']) + np.array(Lg['b']))
    agg = model.get('aggregate')
    if agg:
        Ls = np.array([f.get('skin_lit_L') if f.get('skin_lit_L') is not None else 0.0 for f in rows], np.float64)
        w = agg['w_floor'] + (1 - agg['w_floor']) / (1 + np.exp(-(Ls - agg['w_mid']) / agg['w_scale']))
    else:
        w = np.ones(len(rows))
    w = w / w.sum()
    res = {t: float(w @ per[t]) for t in TARGETS}
    p = (w[:, None] * per['eyes_p']).sum(0)
    res['eyes'] = EYES[int(p.argmax())]
    res['eyes_p'] = {e: round(float(x), 3) for e, x in zip(EYES, p)}
    res['confidence'] = round(float(p.max()), 3)
    res['n_photos'] = len(rows)
    if not any(not f.get('mono') for f in rows):
        res['note'] = 'black-and-white references: colour estimates are guesses'
    return res


def score(preset, read):
    """E10 scoring of one read against the look's iris preset: 'correct', 'adjacent', 'wrong' or 'amber' (left out)."""
    want = PRESET_TO_CLASS.get(preset)
    if want is None:
        return 'amber'
    if read == want:
        return 'correct'
    return 'adjacent' if (want, read) in ADJACENT else 'wrong'
