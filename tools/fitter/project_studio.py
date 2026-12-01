"""GATE C control: the classical studio fitter's head (a full 33,845-vertex neutral mesh) as face.set_shape weights,
by build_shape_map.py's own projection (rigid alignment to the start head without scale, the start head's weight
Jacobian, ridge least squares, seen points weighted 4). Prints the alignment's scale ratio (not applied) and how far the
weights' head is from the studio mesh (mm, all vertices and the seen face). Evaluation only; output stays on D:.
    <measure python> -I -B project_studio.py TREE STUDIO_NEUTRAL.npy OUT_WEIGHTS.json"""
import json, os, sys
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
TREE, NEU, OUT = sys.argv[1:4]
OTHERS = sys.argv[4:]          # other weights files: their head's distance from the studio mesh
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import build_shape_map as BS
BS.np = np
sys.path.insert(0, os.path.join(TREE, 'tools', 'rl0'))
import rl0_lib as RL
M = RL.FaceModel(TREE, BS.START, {})
fa = M.fa
lf = fa.face_of(M.pref)
W0, t0, B, model = fa.library_weights(lf), lf.t_place, fa.ws.B, fa.model
n = B.shape[1]
rest = lambda z: model.rest(W0 + (B @ z).reshape(W0.shape)) + model.Dtr @ t0
r0 = rest(np.zeros(n))
J = np.empty((r0.size, n))
for k in range(n):
    e = np.zeros(n); e[k] = BS.STEP
    J[:, k] = ((rest(e) - rest(-e)) / (2 * BS.STEP)).ravel()
sets, _r, _n = M.point_sets()
w = np.ones(len(r0)); w[sets['seen']] = BS.SEEN_WEIGHT
sw = np.repeat(np.sqrt(w), 3)
JW = J * sw[:, None]
Ai = np.linalg.inv(JW.T @ JW + BS.RIDGE * np.eye(n))
S = np.load(NEU).astype(np.float64)
assert S.shape == r0.shape, (S.shape, r0.shape)
R, a, b = BS.rotation(S, r0)
SA = (S - a) @ R.T + b
scale = float(np.sqrt(((r0 - r0.mean(0)) ** 2).sum() / ((SA - SA.mean(0)) ** 2).sum()))
z = Ai @ (JW.T @ ((SA - r0).ravel() * sw))
got = rest(z)
d = np.linalg.norm(got - SA, axis=1) * 10.0
d0 = np.linalg.norm(r0 - SA, axis=1) * 10.0
json.dump([round(float(x), 4) + 0.0 for x in z], open(OUT, 'w'))
print('studio head -> weights | size ratio start/studio', round(scale, 4), '| mm from the studio mesh, median all / seen:',
      'start', round(float(np.median(d0)), 3), round(float(np.median(d0[sets['seen']])), 3), '| weights head',
      round(float(np.median(d)), 3), round(float(np.median(d[sets['seen']])), 3), '| |z|max', round(float(np.abs(z).max()), 3))
for f in OTHERS:
    g = rest(np.asarray(json.load(open(f)), np.float64))
    dd = np.linalg.norm(g - SA, axis=1) * 10.0
    print(os.path.basename(os.path.dirname(f)) + '/' + os.path.basename(f), 'mm from the studio mesh, median all / seen:',
          round(float(np.median(dd)), 3), round(float(np.median(dd[sets['seen']])), 3))
