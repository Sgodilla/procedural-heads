"""train1 Round A: the side the key light is read on, for pictures on disk, with the tree's OWN light measure
(scene_server/measure/light.py reading(): the same code path cg.measure.light runs, read-only import). CPU only.
  <measure python> -I -B light_side.py TREE OUT.json PICTURE [PICTURE ...]
OUT.json: {path: {"key_side": "left|front|right"|null, "key_az_deg": x|null, "refused": text|null}}"""
import hashlib, json, os, sys
TREE, OUT, PICS = sys.argv[1], sys.argv[2], sys.argv[3:]
sys.path.insert(0, os.path.join(TREE, 'scene_server'))
import numpy as np
import cv2
import measure as M
from measure import mp as MP, light as L

assets = os.environ.get('CHARGEN_MEASURE_ASSETS')
if assets:                                         # a worktree has no assets of its own: the main tree's (as the build agent's cache_lm.py)
    for name in list(M.FROZEN):
        old, sha = M.FROZEN[name]
        new = os.path.join(assets, 'models', 'mediapipe', os.path.basename(old))
        if os.path.exists(new):
            M.FROZEN[name] = (new, sha)


class Refused(Exception):
    pass


class Img:
    def __init__(self, path):
        self.id, self._data = os.path.basename(path), open(path, 'rb').read()
        self.sha256 = hashlib.sha256(self._data).hexdigest()


class Ctx:
    def __init__(self):
        self.mp, self.c = MP.MediaPipe(), {}

    def rgb(self, img):
        if ('rgb', img.sha256) not in self.c:
            arr = cv2.imdecode(np.frombuffer(img._data, np.uint8), cv2.IMREAD_COLOR)
            self.c[('rgb', img.sha256)] = np.ascontiguousarray(arr[:, :, ::-1])
        return self.c[('rgb', img.sha256)]

    def det(self, img):
        if ('det', img.sha256) not in self.c:
            self.c[('det', img.sha256)] = self.mp.detect_tta9(self.rgb(img))
        return self.c[('det', img.sha256)]

    def seg(self, img):
        if ('seg', img.sha256) not in self.c:
            self.c[('seg', img.sha256)] = self.mp.segment(self.rgb(img))
        return self.c[('seg', img.sha256)]

    def refuse(self, text):
        raise Refused(text)


ctx, out = Ctx(), {}
for p in PICS:
    try:
        az, _el, _ratio, r2, side = L.reading(ctx, Img(p))
        out[p] = {'key_side': side, 'key_az_deg': None if az is None else round(float(az), 1), 'fit_r2': round(float(r2), 3), 'refused': None}
    except Refused as e:
        out[p] = {'key_side': None, 'key_az_deg': None, 'refused': str(e)[:200]}
    except Exception as e:                          # noqa: BLE001  a picture that cannot be read is a result, not a crash
        out[p] = {'key_side': None, 'key_az_deg': None, 'refused': f'not readable: {type(e).__name__}'}
json.dump(out, open(OUT, 'w'), indent=1)
print(json.dumps({os.path.basename(os.path.dirname(k)) + '/' + os.path.basename(k): (v['key_side'], v['key_az_deg'], (v['refused'] or '')[:60]) for k, v in out.items()}))
