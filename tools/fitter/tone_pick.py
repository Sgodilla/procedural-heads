"""The exposure-robust tone pick (tone_study.py's 'sclera' rule): log(Y_cheek / Y_sclera) of a photo against
renders of the same head in each tone class (the render whose ratio is nearest). Evaluation only.
    <measure python> -I -B tone_pick.py TREE PHOTO TONE=RENDER [TONE=RENDER ...]"""
import json, math, os, sys
TREE, PHOTO = sys.argv[1:3]
RENDERS = [a.split('=', 1) for a in sys.argv[3:]]
sys.path.insert(0, TREE)
import numpy as np
from PIL import Image
import scene_server.measure as M
from scene_server.measure import mp as MP, colour as CO, colour_body as CB, lab as LAB
assets = os.environ.get('CHARGEN_MEASURE_ASSETS')
if assets:
    for name in ('face_landmarker', 'segmenter'):
        old, sha = M.FROZEN[name]
        M.FROZEN[name] = (os.path.join(assets, 'models', 'mediapipe', os.path.basename(old)), sha)
m = MP.MediaPipe(segmenter=True)


def ratio(path):
    rgb = np.asarray(Image.open(path).convert('RGB'))
    d = m.detect_tta9(rgb)
    pts = np.asarray(d['pts'], np.float64)
    lin = LAB.u8_to_lin(rgb)
    ch = CO.skin_colour(lin=lin, pts=pts, cm=m.segment(rgb), min_px=200)['regions']['cheek']
    sc = LAB.stats(lin[CB.sclera_mask(pts, rgb.shape[:2])], min_px=60)
    return {'L': round(ch['L'], 2), 'sclera_px': None if sc is None else sc['n_px'],
            'ratio': None if sc is None else round(math.log(float(LAB.luminance(np.asarray(ch['median_rgb'])))
                                                            / float(LAB.luminance(np.asarray(sc['median_rgb'])))), 4)}


p = ratio(PHOTO)
out = {'photo': p, 'renders': {t: ratio(r) for t, r in RENDERS}}
ok = {t: v for t, v in out['renders'].items() if v['ratio'] is not None}
out['pick'] = min(ok, key=lambda t: abs(ok[t]['ratio'] - p['ratio'])) if ok and p['ratio'] is not None else None
print(json.dumps(out, indent=1))
