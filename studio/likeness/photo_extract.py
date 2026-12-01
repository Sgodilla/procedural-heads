"""MediaPipe landmarks (478, TTA9), blendshapes, pose and the selfie segmentation of one photo; hair extent measures.
Run with chargen/venv_tools python:  photo_extract.py PHOTO OUT.npz
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.expandvars('${CHARGEN_REPO}'))
from scene_server.measure import mp as MP  # noqa: E402
from scene_server.measure import hair as MH  # noqa: E402


def main(photo, out):
    rgb = cv2.cvtColor(cv2.imread(photo, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    M = MP.MediaPipe(segmenter=True)
    d = M.detect_tta9(rgb)
    if d is None or not d['found']:
        raise SystemExit(f'no face found in {photo}')
    cm = M.segment(rgb)
    try:
        hair = MH.measure(d['pts_plain'], cm, cv2)
    except Exception as e:  # noqa: BLE001
        hair = {'error': str(e)[:200]}
    meta = {'path': photo, 'W': rgb.shape[1], 'H': rgb.shape[0], 'pose': d['pose'], 'sd_px': d['sd_px'],
            'bs': {k: round(float(v), 4) for k, v in zip(d['bs_names'], d['bs'])},
            'hair': {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in hair.items()}}
    np.savez_compressed(out, pts=d['pts'].astype(np.float32), z=d['z'].astype(np.float32), seg=cm,
                        mat=d['mat'], meta=json.dumps(meta, default=str))
    print(json.dumps(meta, indent=1, default=str)[:3000])


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
