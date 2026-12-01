"""ArcFace cosine of renders vs two photos of the person (harness/compare.FaceID), run with the tools venv's python:
  score.py --front <portrait the fit used> --unseen <photo the fit never saw> render1.png [render2.png ...]
prints each render's cosine vs both photos, and the two photos' cosine with each other. No photo ships here.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.expandvars('${CHARGEN_REPO}/harness'))
from compare import FaceID  # noqa: E402


def main(paths, REF):
    """FaceID.embed expects BGR (cv2.imread); the 'rgb' columns feed RGB arrays instead (a channel swap some callers
    make by loading with PIL) and are printed only so numbers from such a recheck can be compared."""
    fid = FaceID()
    out = {}
    for mode in ('bgr', 'rgb'):
        rd = (lambda p: cv2.imread(p)) if mode == 'bgr' else (lambda p: cv2.imread(p)[..., ::-1].copy())
        E = {k: fid.embed(rd(p))[0] for k, p in REF.items()}
        out[f'ref_ref_{mode}'] = round(float(E['front'] @ E['q34']), 4)
        for p in paths:
            e, f = fid.embed(rd(p))
            r = out.setdefault(p, {})
            if e is not None:
                r[f'front_{mode}'] = round(float(e @ E['front']), 4)
                r[f'q34_{mode}'] = round(float(e @ E['q34']), 4)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--front', required=True, help='the portrait the fit was made from')
    ap.add_argument('--unseen', required=True, help='a photo of the same person that the fit never saw')
    ap.add_argument('renders', nargs='+')
    a = ap.parse_args()
    main(a.renders, {'front': a.front, 'q34': a.unseen})
