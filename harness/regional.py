"""Named regional shape controls for the ICT head: smooth, local displacement fields an agent can set by name.

Each control is linear in its value (1 unit = the step in the table, a few millimetres or a few per cent at the
centre of the region, fading to zero at its edge), so a fit can solve for them alongside the 100 identity modes, and
an agent can nudge them one at a time after looking at a render. Regions are placed from MediaPipe landmark vertices
on the neutral template (assets/ict/mp478_calibrated.json), so they depend on the topology only.
Pure numpy: runs in Blender (headtools.apply_regional) and in the fitting tools.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL = os.path.join(ROOT, 'assets', 'ict', 'ict_model.npz')
MP478 = os.path.join(ROOT, 'assets', 'ict', 'mp478_calibrated.json')
N_HEAD = 14062
MM = 0.001

# name: (centre landmarks (list of lists = one bump per list, mirrored pairs), radii mm (x, y, z), kind, amount)
# kind 'scale_x': widen about the region's own midline by `amount` (fraction) per unit
#      'move': translate by `amount` mm (x, y, z) per unit; for paired bumps x is mirrored (outward = +)
CONTROLS = {
    'nose_width':       ([[1, 64, 294, 2, 98, 327]], (20, 16, 16), 'scale_x', 0.10),
    'nose_tip_down':    ([[1, 4]], (14, 14, 12), 'move', (0, -0.6, -1.5)),
    'nose_projection':  ([[1, 4]], (16, 14, 14), 'move', (0, -2.0, 0)),
    'nose_bridge':      ([[6, 197]], (10, 12, 16), 'move', (0, -1.5, 0)),
    'mouth_width':      ([[61, 291, 0, 17]], (34, 18, 18), 'scale_x', 0.08),
    'upper_lip_full':   ([[0, 37, 267]], (22, 10, 7), 'move', (0, -1.0, 0.7)),
    'lower_lip_full':   ([[17, 84, 314]], (22, 10, 7), 'move', (0, -1.0, -0.7)),
    'jaw_width':        ([[172], [397]], (26, 30, 30), 'move', (2.0, 0, 0)),
    'chin_length':      ([[152, 175, 199]], (30, 26, 22), 'move', (0, 0, -2.0)),
    'chin_projection':  ([[152, 175, 199]], (28, 26, 22), 'move', (0, -2.0, 0)),
    'chin_width':       ([[152, 175, 199]], (30, 24, 24), 'scale_x', 0.12),
    'cheekbone_width':  ([[234], [454]], (18, 26, 24), 'move', (2.0, 0, 0)),
    'cheek_fullness':   ([[50], [280]], (22, 20, 22), 'move', (0.6, -1.5, 0)),
    'brow_ridge':       ([[105, 66], [334, 296]], (24, 14, 11), 'move', (0, -1.5, 0)),
    'brow_height':      ([[105, 66, 70], [334, 296, 300]], (22, 14, 9), 'move', (0, 0, 1.5)),
    'forehead_slope':   ([[10, 151]], (55, 30, 32), 'move', (0, 2.0, 0)),
    'midface_length':   (None, None, 'midface', 2.0),
}
NAMES = list(CONTROLS)

_cache = {}


def _base():
    if 'N' not in _cache:
        z = np.load(MODEL, allow_pickle=False)
        _cache['N'] = z['neutral'][:N_HEAD].astype(np.float64)
        _cache['idx'] = json.load(open(MP478))['mp478']
    return _cache['N'], _cache['idx']


def _bump(P, c, r):
    q = ((P - c) / (np.array(r) * MM)) ** 2
    return np.clip(1 - q.sum(1), 0, 1) ** 2


def basis(name, P=None):
    """Displacement (N_HEAD, 3) in metres for one unit of the control, evaluated on the neutral template."""
    N, idx = _base()
    P = N if P is None else P
    lms, rad, kind, amt = CONTROLS[name]
    D = np.zeros_like(P)
    if kind == 'midface':
        # lower the face below the eyes: 0 at eye level, full `amt` mm from the mouth down, fading out on the neck
        z_eye = N[[idx[33], idx[263]], 2].mean()
        z_mouth = N[[idx[61], idx[291]], 2].mean()
        z_chin = N[idx[152], 2]
        t = np.clip((z_eye - P[:, 2]) / (z_eye - z_mouth), 0, 1)
        t *= np.clip(1 - (z_chin - 0.03 - P[:, 2]) / 0.03, 0, 1)         # fade out 3-6 cm below the chin
        front = np.clip((N[idx[234], 1] + 0.02 - P[:, 1]) / 0.03, 0, 1)   # front of the face only
        side = np.clip(1 - (np.abs(P[:, 0]) - 0.05) / 0.02, 0, 1)
        D[:, 2] = -amt * MM * t * front * side
        return D
    for group in lms:
        c = N[[idx[i] for i in group]].mean(0)
        w = _bump(P, c, rad)
        if kind == 'scale_x':
            D[:, 0] += w * (P[:, 0] - c[0]) * amt
        else:
            v = np.array(amt, np.float64) * MM
            if len(lms) > 1:
                v = v.copy()
                v[0] = abs(v[0]) * np.sign(c[0])
            D += w[:, None] * v[None, :]
    return D


def displacement(values):
    """Sum of the controls for {name: value}."""
    N, _ = _base()
    D = np.zeros_like(N)
    for k, v in (values or {}).items():
        if v:
            D += float(v) * basis(k)
    return D


def all_bases():
    if 'B' not in _cache:
        _cache['B'] = np.stack([basis(k) for k in NAMES])
    return _cache['B']
