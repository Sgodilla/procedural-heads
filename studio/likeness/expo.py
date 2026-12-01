"""Exposure match: EV that makes the render's median face-skin luminance equal the photo's (linear light).
  expo.py PHOTO RENDER  -> prints {"ev": ...}"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.expandvars('${CHARGEN_REPO}'))
from scene_server.measure import mp as MP  # noqa: E402


def skin_lum(M, path):
    rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    seg = M.segment(rgb)
    m = cv2.erode((seg == 3).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    x = rgb[m].astype(np.float64) / 255.0
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    return float(np.median(lin @ np.array([0.2126, 0.7152, 0.0722])))


if __name__ == '__main__':
    M = MP.MediaPipe(segmenter=True)
    a, b = skin_lum(M, sys.argv[1]), skin_lum(M, sys.argv[2])
    print(json.dumps({'photo_lum': round(a, 4), 'render_lum': round(b, 4), 'ev': round(float(np.log2(a / b)), 3)}))
