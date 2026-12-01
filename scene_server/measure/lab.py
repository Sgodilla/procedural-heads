"""The ONE Lab conversion of the new measure code (BUILD_PLAN s1.5): harness/face_regions.py lin_to_lab (linear sRGB
primaries -> XYZ -> CIELAB, D65 white 0.9505 / 1.0 / 1.089), vectorised; sRGB decoding; ITA; CIEDE2000.

The frozen classifiers (assets/calib/look_v1.json, light_v1.json) were trained on OpenCV's 8-bit Lab and keep it
(REVIEW1 Q7 item 3): iris.py computes their features with their own conversion and nothing else does.
"""
import math

import numpy as np

M_RGB2XYZ = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
WHITE = np.array([0.9505, 1.0, 1.089])
Y_W = M_RGB2XYZ[1]                # relative luminance of linear sRGB (Rec. 709 weights)


def luminance(lin):
    """(..., 3) linear RGB -> (...) relative luminance Y."""
    return np.asarray(lin, np.float64) @ Y_W


def trimmed_select(v, lo, hi):
    """Bool selection of the values whose rank (stable sort, ascending) lies in [floor(n lo / 100), ceil(n hi / 100)):
    the pixels a rank-trimmed mean between percentiles lo and hi uses (at least one value when n >= 1)."""
    v = np.asarray(v, np.float64).ravel()
    n = len(v)
    sel = np.zeros(n, bool)
    if n == 0:
        return sel
    k0 = min(int(np.floor(n * lo / 100.0)), n - 1)
    k1 = min(max(int(np.ceil(n * hi / 100.0)), k0 + 1), n)
    sel[np.argsort(v, kind='stable')[k0:k1]] = True
    return sel


def srgb_to_lin(x):
    x = np.asarray(x, np.float64)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def u8_to_lin(rgb_u8):
    """8-bit sRGB (H, W, 3) RGB order -> linear float64."""
    return srgb_to_lin(np.asarray(rgb_u8, np.float64) / 255.0)


def lin_to_lab_px(rgb):
    """(..., 3) linear RGB -> (..., 3) CIELAB, face_regions.lin_to_lab's formula without its rounding."""
    rgb = np.clip(np.asarray(rgb, np.float64), 0, None)
    xyz = rgb @ M_RGB2XYZ.T / WHITE
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def lin_to_lab(rgb):
    """One colour (3,) linear RGB -> [L, a, b] floats (unrounded)."""
    return [float(v) for v in lin_to_lab_px(np.asarray(rgb, np.float64)[None])[0]]


def ita(L, b, b_min=0.5):
    """Individual typology angle in degrees, atan((L - 50) / b); None when b <= b_min (rf/fidelity.lab_stats' rule)."""
    if L is None or b is None or not b > b_min:
        return None
    return math.degrees(math.atan((L - 50.0) / b))


def stats(lin_px, min_px=200):
    """Pixels (N, 3) linear RGB -> medians of the per-pixel L, a, b and their ITA, plus the Lab of the median linear
    colour and its ITA (face_regions' form: E10's raw skin reading) and that median linear colour (E10 v3 anchors it on
    the sclera). None when fewer than min_px pixels."""
    lin_px = np.asarray(lin_px, np.float64).reshape(-1, 3)
    if len(lin_px) < min_px:
        return None
    lab = lin_to_lab_px(lin_px)
    L, a, b = (float(np.median(lab[:, k])) for k in range(3))
    med = lin_to_lab(np.median(lin_px, 0))
    t, tm = ita(L, b), ita(med[0], med[2])
    return {'L': round(L, 3), 'a': round(a, 3), 'b': round(b, 3), 'ita': None if t is None else round(t, 3),
            'lab_of_median_rgb': [round(v, 3) for v in med], 'ita_of_median_rgb': None if tm is None else round(tm, 3),
            'median_rgb': [round(float(v), 6) for v in np.median(lin_px, 0)], 'n_px': int(len(lin_px))}


def de2000(l1, l2):
    """CIEDE2000 between two (L, a, b) (Sharma, Wu and Dalal 2005); v3/dataengine/look_oracle.de2000."""
    L1, a1, b1 = l1
    L2, a2, b2 = l2
    C1, C2 = math.hypot(a1, b1), math.hypot(a2, b2)
    Cb = (C1 + C2) / 2
    G = 0.5 * (1 - math.sqrt(Cb ** 7 / (Cb ** 7 + 25 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = math.hypot(a1p, b1), math.hypot(a2p, b2)
    h1p = math.degrees(math.atan2(b1, a1p)) % 360
    h2p = math.degrees(math.atan2(b2, a2p)) % 360
    dLp, dCp = L2 - L1, C2p - C1p
    dh = h2p - h1p
    if C1p * C2p == 0:
        dh = 0
    elif dh > 180:
        dh -= 360
    elif dh < -180:
        dh += 360
    dHp = 2 * math.sqrt(C1p * C2p) * math.sin(math.radians(dh / 2))
    Lbp, Cbp = (L1 + L2) / 2, (C1p + C2p) / 2
    hs = h1p + h2p
    if C1p * C2p == 0:
        hbp = hs
    elif abs(h1p - h2p) <= 180:
        hbp = hs / 2
    else:
        hbp = (hs + 360) / 2 if hs < 360 else (hs - 360) / 2
    T = (1 - 0.17 * math.cos(math.radians(hbp - 30)) + 0.24 * math.cos(math.radians(2 * hbp))
         + 0.32 * math.cos(math.radians(3 * hbp + 6)) - 0.20 * math.cos(math.radians(4 * hbp - 63)))
    dth = 30 * math.exp(-((hbp - 275) / 25) ** 2)
    Rc = 2 * math.sqrt(Cbp ** 7 / (Cbp ** 7 + 25 ** 7))
    Sl = 1 + 0.015 * (Lbp - 50) ** 2 / math.sqrt(20 + (Lbp - 50) ** 2)
    Sc, Sh = 1 + 0.045 * Cbp, 1 + 0.015 * Cbp * T
    Rt = -math.sin(math.radians(2 * dth)) * Rc
    return math.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2 + Rt * (dCp / Sc) * (dHp / Sh))
