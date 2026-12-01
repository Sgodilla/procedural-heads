"""GATE C photo check, the outline variant: face_fit's own steps offline on the build photo (the reader's points,
mouth left out, no rest), with and without the calibrated oval points (op weight), -> face.set_shape weights JSON.
Evaluation only.  <measure python> -I -B obama_fit.py TREE PHOTO FITM CALIB_V1 CALIB_V3 OP OUT_DIR"""
import json, os, sys
TREE, PHOTO, FITM, C1, C3, OP, OUT = sys.argv[1:8]
sys.path.insert(0, TREE)
import numpy as np
from PIL import Image
import scene_server.measure as M
from scene_server.measure import mp as MP, photo_fit as PF
assets = os.environ.get('CHARGEN_MEASURE_ASSETS')
if assets:
    for name in ('face_landmarker', 'segmenter'):
        old, sha = M.FROZEN[name]
        M.FROZEN[name] = (os.path.join(assets, 'models', 'mediapipe', os.path.basename(old)), sha)
rgb = np.asarray(Image.open(PHOTO).convert('RGB'))
d = MP.MediaPipe(segmenter=False).detect_tta9(rgb)
H, W = rgb.shape[:2]
ph = [{'pts': np.asarray(d['pts'], np.float64), 'W': W, 'H': H, 'yaw0': -float(d['pose'][0]), 'rest': False,
       'exclude': ('mouth',)}]
FM = PF.FitModel(FITM)
out = {}
for name, cal, kw in (('no_outline', C1, {}), ('oval_points', C3, {'outline': True, 'oval_points': float(OP)})):
    f = PF.fit_photos(FM, ph, calib=PF.Calibration(cal), **kw)
    w = FM.weights(f.z)
    json.dump(w, open(os.path.join(OUT, f'weights_{name}.json'), 'w'))
    out[name] = {'controls': FM.controls(f.z), 'res': f.residuals(f.views[0])[0]}
print(json.dumps(out, indent=1))
