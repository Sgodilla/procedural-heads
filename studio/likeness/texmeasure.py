"""Regional colour readout of an albedo map (DiffuseUV) on the fitted neutral head. Run with venv_tools python.

  texmeasure.py FIT_DIR ALBEDO.png [BASE.png]

Each region = texels within 1.5 cm (on the neutral head) of a MediaPipe landmark's mesh point. Prints the median
sRGB R/G ratio and median luminance (sRGB 0-255) per region. Subject's left = MediaPipe 'left' indices.
"""
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from texture import head_tris, NHEAD, UVCACHE  # noqa: E402

REGIONS = {'forehead_up': [10, 151], 'forehead_mid': [9, 108, 337], 'cheek_L': [425, 280], 'cheek_R': [205, 50],
           'jaw_L': [397, 365, 288], 'jaw_R': [172, 136, 58], 'chin': [152, 175], 'under_eye_L': [347, 346],
           'under_eye_R': [118, 117], 'outer_eye_L': [446, 359], 'outer_eye_R': [226, 130], 'nose': [4, 5]}


def load_pos(fit_dir, T=2048):
    tris, _ = head_tris()
    z = np.load(os.path.join(UVCACHE, f'uvraster_{T}.npz'))
    tid, bary = z['tid'], z['bary']
    filled = tid >= 0
    Vn = np.load(os.path.join(fit_dir, 'neutral.npy')).astype(np.float64)[:NHEAD]
    pos = np.einsum('kj,kjd->kd', bary[filled].astype(np.float64), Vn[tris[tid[filled]]])
    cor = np.load(os.path.join(HERE, 'data', 'mh_mp_corresp.npz'))
    L = (cor['bary'][:, :, None] * Vn[cor['tri_verts']]).sum(1)
    return filled, pos, L


def measure(filled, pos, L, img):
    px = img[filled].astype(np.float64)
    out = {}
    for name, idx in REGIONS.items():
        d = np.min(np.linalg.norm(pos[:, None, :] - L[idx][None], axis=2), axis=1)
        m = d < 1.5
        p = px[m]
        out[name] = {'r_g': round(float(np.median(p[:, 0] / np.maximum(p[:, 1], 1))), 3),
                     'lum': round(float(np.median(p @ [0.2126, 0.7152, 0.0722])), 1)}
    return out


if __name__ == '__main__':
    filled, pos, L = load_pos(sys.argv[1])
    res = {}
    for p in sys.argv[2:]:
        img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        if img.shape[0] != 2048:
            img = cv2.resize(img, (2048, 2048), interpolation=cv2.INTER_AREA)
        res[p] = measure(filled, pos, L, img)
    names = list(REGIONS)
    print('region'.ljust(14) + ''.join(os.path.basename(os.path.dirname(p))[:10].rjust(18) for p in res))
    for n in names:
        print(n.ljust(14) + ''.join(f"{res[p][n]['r_g']:>9.3f}{res[p][n]['lum']:>9.1f}" for p in res))
