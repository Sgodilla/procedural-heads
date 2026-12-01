"""Measured rules: hair style, hair and brow colour, iris darkness, from the front photo only.
Run with chargen/venv_tools python.

  rules.py table HAIRTABLE_DIR            -> HAIRTABLE_DIR/table.json (silhouette measures of every style render)
  rules.py photo PHOTO.npz TABLE.json OUT.json

Hair style: the photo's hair silhouette measures (scene_server/measure/hair.measure: hair width at temple and ear rows,
crown height, hair below the chin, hair area; all in face units) against the same measures of every library style
rendered on the library mean head; nearest style in a fixed-weight distance. Colour: harness/hair_lut.invert on the
photo's hair / face-skin ratio (no exposure needed), the hair colour taken from its darkest 10% of pixels (the
pigmented strands). Grey share: the share of hair pixels that are both 3x lighter than those and nearly colourless.
Iris: iris / sclera luminance ratio mapped to iris melanin.
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.expandvars('${CHARGEN_REPO}'))
sys.path.insert(0, os.path.expandvars('${CHARGEN_REPO}/harness'))
from scene_server.measure import mp as MP  # noqa: E402
from scene_server.measure import hair as MH  # noqa: E402
import hair_lut  # noqa: E402
import eyes_from_photo as EF  # noqa: E402

KEYS = (('r_temple', 1.0), ('r_ear', 1.0), ('crown_h', 1.0), ('below_chin', 0.5), ('hair_area', 0.5),
        ('forehead', 4.0), ('coh6', 1.0))


def coherence(rgb, pts, seg, sig=6.0):
    """Hair texture: median orientation coherence of the structure tensor over the hair class, at a fixed scale in
    face units (300 px temple-to-temple). Straight hair has parallel strands (~0.85+); coils/curls are isotropic
    (~0.2-0.45). The same code measures the photo and the style renders."""
    u = float(np.linalg.norm(pts[MH.TEMPLE[0]] - pts[MH.TEMPLE[1]]))
    s = 300.0 / max(u, 1.0)
    g = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32), None, fx=s, fy=s,
                   interpolation=cv2.INTER_AREA)
    m = cv2.resize((seg == 1).astype(np.uint8), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
    m = cv2.erode(m, np.ones((9, 9), np.uint8)) > 0
    if m.sum() < 50:
        return None
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    J11, J22, J12 = (cv2.GaussianBlur(a, (0, 0), sig) for a in (gx * gx, gy * gy, gx * gy))
    c = np.sqrt((J11 - J22) ** 2 + 4 * J12 ** 2) / np.maximum(J11 + J22, 1e-3)
    return round(float(np.median(c[m])), 4)


def forehead(pts, seg):
    """Visible forehead skin above the brows in the central columns, in face units (temple-to-temple width):
    (brow line y - topmost face-skin y) / u. Low when hair (a fringe) covers the forehead."""
    u = float(np.linalg.norm(pts[MH.TEMPLE[0]] - pts[MH.TEMPLE[1]]))
    xm = float(np.mean(pts[list(MH.MID), 0]))
    yb = float(np.mean(pts[list(MH.BROW), 1]))
    x0, x1 = int(round(xm - 0.2 * u)), int(round(xm + 0.2 * u)) + 1
    sub = seg[:int(round(yb)), max(0, x0):x1] == 3
    if not sub.any():
        return 0.0
    rows = np.where(sub.mean(1) > 0.5)[0]
    top = float(rows.min()) if len(rows) else float(np.where(sub.any(1))[0].min())
    return round((yb - top) / max(u, 1.0), 4)


def lin(rgb8):
    return hair_lut.srgb_to_lin(rgb8 / 255.0)


def table(d):
    M = MP.MediaPipe(segmenter=True)
    rows = {}
    for f in sorted(os.listdir(d)):
        if not (f.startswith('hair_') and f.endswith('.png')):
            continue
        rgb = cv2.cvtColor(cv2.imread(os.path.join(d, f)), cv2.COLOR_BGR2RGB)
        det = M.detect(rgb)
        if det is None:
            rows[f[5:-4]] = {'error': 'no face'}
            continue
        cm = M.segment(rgb)
        r = MH.measure(det['pts'], cm, cv2)
        r['forehead'] = forehead(det['pts'], cm)
        r['coh6'] = coherence(rgb, det['pts'], cm)
        rows[f[5:-4]] = {k: r.get(k) for k, _ in KEYS}
    json.dump(rows, open(os.path.join(d, 'table.json'), 'w'), indent=1)
    print(json.dumps(rows, indent=1))


REL = ('r_temple', 'r_ear', 'crown_h')      # measured relative to the bald head (hair thickness, not skull size)


def bald_measures(fit_dir, view, pts, shape):
    """The same silhouette measures of the fitted bald head projected with the photo's fitted camera."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from texture import head_tris
    fit = json.load(open(os.path.join(fit_dir, 'fit.json')))['views'][view]
    c = fit['cam']
    R, t, f = np.array(c['R']), np.array(c['t']), float(c['f'])
    V = np.load(os.path.join(fit_dir, f'posed_{view}.npy')).astype(np.float64)[:24049] - np.array(fit['center'])
    Xc = V @ R.T + t
    uv = np.stack([f * Xc[:, 0] / Xc[:, 2] + shape[1] * 0.5, f * Xc[:, 1] / Xc[:, 2] + shape[0] * 0.5], 1)
    tris, _ = head_tris()
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [p for p in np.round(uv[tris] * 4).astype(np.int32)], 3, shift=2)
    return MH.measure(pts, m, cv2)


def choose_style(meas, tab, bald=None):
    best = []
    none = tab.get('none') or {}
    for s, r in tab.items():
        if s == 'none' or 'error' in r or any(r.get(k) is None for k, _ in KEYS):
            continue
        d = 0.0
        for k, w in KEYS:
            if meas.get(k) is None:
                continue
            a, b = float(meas[k]), float(r[k])
            if bald is not None and k in REL and bald.get(k) is not None and none.get(k) is not None:
                a, b = a - float(bald[k]), b - float(none[k])
            d += w * (a - b) ** 2
        best.append((d, s))
    best.sort()
    return best


def photo(ph_npz, tab_json, out, fit_dir=None):
    z = np.load(ph_npz, allow_pickle=False)
    meta = json.loads(str(z['meta']))
    pts, seg = z['pts'].astype(np.float64), z['seg']
    rgb = cv2.cvtColor(cv2.imread(meta['path']), cv2.COLOR_BGR2RGB)
    meta['hair']['forehead'] = forehead(pts, seg)
    rgb0 = cv2.cvtColor(cv2.imread(meta['path']), cv2.COLOR_BGR2RGB)
    meta['hair']['coh6'] = coherence(rgb0, pts, seg)
    res = {'hair_measures': {k: meta['hair'].get(k) for k, _ in KEYS}}
    # hair style
    tab = json.load(open(tab_json))
    bald = None
    if fit_dir:
        bm = bald_measures(fit_dir, 'front', pts, seg.shape)
        bald = {k: bm.get(k) for k in REL}
        res['bald_measures'] = bald
    ranked = choose_style(meta['hair'], tab, bald)
    res['hair_ranked'] = [(s, round(d, 4)) for d, s in ranked[:6]]
    hair_area = float(meta['hair'].get('hair_area') or 0.0)
    res['hair_style'] = ranked[0][1] if hair_area > 0.03 else None      # no visible hair: bald
    # colours
    k = np.ones((5, 5), np.uint8)
    hair_m = cv2.erode((seg == 1).astype(np.uint8), k) > 0
    skin_m = cv2.erode((seg == 3).astype(np.uint8), k) > 0
    L = lin(rgb.astype(np.float64))
    if hair_m.sum() > 200:
        hp = L[hair_m]
        skin_med = np.median(L[skin_m], 0)
        lum = hp @ np.array([0.2126, 0.7152, 0.0722])
        # pigment from the darkest 10% of hair pixels (the least mixed): in salt-and-pepper hair the median mixes
        # dark and white strands and reads as a light (blond) melanin; white strands are counted separately below
        dark = lum < np.percentile(lum, 10)
        inv = hair_lut.invert(np.median(hp[dark], 0), skin_med)
        chroma = (hp.max(1) - hp.min(1)) / np.maximum(hp.max(1), 1e-4)
        grey = (lum > 3.0 * np.median(lum[dark])) & (chroma < 0.35)
        res['hair_colour'] = {'melanin': float(inv['melanin']), 'redness': float(inv['redness']),
                              'grey_frac': round(float(grey.mean()), 3), 'lut_error': inv['log_error']}
    # brows: pixels inside the MediaPipe brow polygons that are darker than the surrounding skin
    bm = np.zeros(seg.shape, np.uint8)
    for poly in ([70, 63, 105, 66, 107, 55, 65, 52, 53, 46], [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]):
        cv2.fillPoly(bm, [np.round(pts[poly]).astype(np.int32)], 1)
    bp = L[bm > 0]
    if len(bp) > 50:
        lum = bp @ np.array([0.2126, 0.7152, 0.0722])
        dark = bp[lum < np.percentile(lum, 35)]
        inv = hair_lut.invert(np.median(dark, 0), np.median(L[skin_m], 0))
        res['brow_colour'] = {'melanin': float(inv['melanin']), 'redness': float(inv['redness'])}
    # iris darkness
    ratios = []
    for side, eye in EF.EYES.items():
        s, _, _ = EF.eye_samples(L, pts, eye)
        if s['iris'] is not None and s['sclera'] is not None and s['sclera_px'] >= 12:
            lu = lambda c: float(np.asarray(c) @ np.array([0.2126, 0.7152, 0.0722]))  # noqa: E731
            ratios.append(lu(s['iris']) / max(lu(s['sclera']), 1e-4))
    if ratios:
        r = float(np.median(ratios))
        # log-linear: ratio 0.06 -> melanin 4.5 (near black-brown), 0.25 -> 1.9 (api default), 0.6 -> 0.4 (light)
        x = np.log(np.clip(r, 0.03, 0.9))
        mel = float(np.interp(x, np.log([0.06, 0.25, 0.6]), [4.5, 1.9, 0.4]))
        res['iris'] = {'iris_to_sclera': round(r, 3), 'melanin': round(mel, 2)}
    json.dump(res, open(out, 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    if sys.argv[1] == 'table':
        table(sys.argv[2])
    else:
        photo(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5] if len(sys.argv) > 5 else None)
