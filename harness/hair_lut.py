"""Hair colour calibration: Principled Hair BSDF (melanin, redness) -> measured hair colour on renders.

Measures each render of out/hair_lut (made by scratch h_hair_lut.py: the same head and groom, one material per
render, studio light) with the photo pipeline: SCRFD face, face-centred crop, MediaPipe hair and face-skin
classes, median linear RGB of each. Stores hair / skin ratios, so a photo's own hair / skin ratio picks the
material without knowing the photo's exposure. Writes assets/hair_lut.json.

  venv_tools/bin/python -I harness/hair_lut.py [--grid out/hair_lut/grid.json]
  hair_lut.invert(hair_lin, skin_lin, skin_render_lin)   # -> melanin, redness
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
LUT = os.path.join(ROOT, 'assets', 'hair_lut.json')


def srgb_to_lin(c):
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def class_medians(bgr, fid, mp):
    """Median linear RGB of the hair and face-skin classes on the face-centred crop (eroded edges)."""
    faces = fid.detect(bgr)
    if not faces:
        return None
    face = max(faces, key=lambda f: (f['box'][2] - f['box'][0]) * (f['box'][3] - f['box'][1]))
    crop = compare.face_crop(bgr, face)
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    seg = mp.segment(rgb)
    out = {}
    for name, k in (('hair', 1), ('skin', 3)):
        m = cv2.erode((seg == k).astype(np.uint8), np.ones((5, 5), np.uint8))
        if m.sum() < 300:
            out[name] = None
            continue
        out[name] = np.median(srgb_to_lin(rgb[m > 0] / 255.0), axis=0)
    out['monochrome'] = bool(compare.is_monochrome(crop))
    return out


def invert(hair_lin, skin_lin, lut=None):
    """Material whose rendered hair / skin ratio is closest (log space) to the photo's hair / skin ratio.
    The renders' skin is the calibration head's; the ratio transfers because both are measured the same way."""
    lut = lut or json.load(open(LUT))
    target = np.log(np.maximum(np.asarray(hair_lin), 1e-4) / np.maximum(np.asarray(skin_lin), 1e-4))
    best = None
    for e in lut['entries']:
        d = np.log(np.maximum(np.array(e['hair_over_skin']), 1e-4)) - target
        # lightness matters, but so does hue: weight the mean and the channel differences equally
        err = float(d.mean() ** 2 + ((d - d.mean()) ** 2).sum())
        if best is None or err < best[0]:
            best = (err, e)
    return {'melanin': best[1]['melanin'], 'redness': best[1]['redness'], 'log_error': round(best[0], 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--grid', default=os.path.join(ROOT, 'out', 'hair_lut', 'grid.json'))
    a = ap.parse_args()
    fid, mp = compare.FaceID(), compare.MP()
    entries = []
    for g in json.load(open(a.grid)):
        m = class_medians(cv2.imread(g['path']), fid, mp)
        if not m or m['hair'] is None or m['skin'] is None:
            print('skip', g['path'])
            continue
        entries.append({'melanin': g['melanin'], 'redness': g['redness'], 'hair_lin': m['hair'].round(4).tolist(),
                        'skin_lin': m['skin'].round(4).tolist(),
                        'hair_over_skin': (m['hair'] / np.maximum(m['skin'], 1e-4)).round(4).tolist()})
    json.dump({'light': 'studio', 'entries': entries}, open(LUT, 'w'), indent=1)
    for e in entries:
        print('mel %.2f red %.2f  hair %s  hair/skin %s' % (e['melanin'], e['redness'], e['hair_lin'], e['hair_over_skin']))


if __name__ == '__main__':
    main()
