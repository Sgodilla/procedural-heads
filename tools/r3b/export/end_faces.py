"""Round A export check "a face is found in the end picture": the last picture of every full build of the given job
folders, read with the measure service's own MediaPipe wrapper (the detector the pose measure uses). Laptop only.
    <measure python> -I -B end_faces.py TREE OUT.json JOB [JOB ...]       JOB holds <run>/records.jsonl and images
Writes {image sha256: true | false}; prints counts only. A picture is "found" when the detector's median read over
its 9 passes says so (detect_tta9's own 'found'). No picture leaves the laptop; nothing is a label."""
import glob, json, os, sys
TREE, OUT, JOBS = sys.argv[1], sys.argv[2], sys.argv[3:]
sys.path.insert(0, TREE)
import numpy as np                                             # noqa: E402
from PIL import Image                                          # noqa: E402
import scene_server.measure as M                               # noqa: E402
from scene_server.measure import mp as MP                      # noqa: E402
assets = os.environ.get('CHARGEN_MEASURE_ASSETS')
if assets:                                                     # a worktree holds no assets: the main tree's (paths only)
    for name in ('face_landmarker', 'segmenter'):
        old, sha = M.FROZEN[name]
        M.FROZEN[name] = (os.path.join(assets, 'models', 'mediapipe', os.path.basename(old)), sha)
det = MP.MediaPipe(segmenter=False)
out = json.load(open(OUT)) if os.path.exists(OUT) else {}
n = 0
for job in JOBS:
    for p in sorted(glob.glob(os.path.join(job, '*', 'records.jsonl'))):
        for ln in open(p):
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r['task']['kind'] != 'full':
                continue
            last = None
            for t in r['turns']:
                for c in t.get('calls') or []:
                    for im in (c.get('result') or {}).get('images') or []:
                        last = im['sha256']
            if last is None or last in out:
                continue
            rgb = np.asarray(Image.open(os.path.join(os.path.dirname(p), 'images', last + '.jpg')).convert('RGB'))
            d = det.detect_tta9(rgb)
            out[last] = bool(d is not None and d.get('found'))
            n += 1
with open(OUT + '.tmp', 'w') as f:
    json.dump(out, f, sort_keys=True)
os.replace(OUT + '.tmp', OUT)
print('end pictures read now', n, 'in file', len(out), 'with a face', sum(out.values()), 'without', len(out) - sum(out.values()))
