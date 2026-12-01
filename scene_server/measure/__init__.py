"""chargen scene server: the single-image measure functions (BUILD_PLAN s1.5, M2 seed; REVIEW1 Q7). WP3, 12 Nov 2026.

Modules (CPU, venv_tools: mediapipe 1.2.2, OpenCV, numpy; no onnxruntime, no insightface, no harness.compare):
  mp        ONE MediaPipe wrapper: 478 points, blendshapes, the facial matrix, TTA9, the selfie multiclass segmenter
  lab       ONE Lab conversion for new code (harness/face_regions.lin_to_lab, D65), ITA, CIEDE2000
  shape     image -> the 13 observed features (10 named + 3 iris) in mm, and compare_shape's estimate (abs / pair)
  colour    per-region skin colour on MediaPipe regions and the face-skin class (one Lab conversion)
  iris      look_v1's 27 image features (its own OpenCV 8-bit Lab: frozen classifier, exempt) + the 6-class eye model
  hair      E3's hair-silhouette measures (r_temple, r_ear, crown_h, scalp, below_chin, hair_area) + head-top shares
  objindex  MetaHuman Blender object -> class map, and the render's truth masks from Cycles' object-index pass

Frozen data are sha256-pinned (FROZEN) and read through frozen(); a changed file raises FrozenDataError. The face-ID
models (buffalo_l, InsightFace) are non-commercial and are never loaded here: block_face_id() makes any import of
onnxruntime / insightface in a measure process fail, and assert_no_face_id() checks sys.modules.
"""
import hashlib
import importlib.abc
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
MODELS = os.path.join(ROOT, 'assets', 'models', 'mediapipe')
DATA = os.path.join(HERE, 'data')

FROZEN = {
    'face_landmarker': (os.path.join(MODELS, 'face_landmarker.task'),
                        '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff'),
    'segmenter': (os.path.join(MODELS, 'selfie_multiclass_256x256.tflite'),
                  'c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0'),
    'look_v1': (os.path.join(ROOT, 'assets', 'calib', 'look_v1.json'),
                'a829514dff3d42d2fbf4bafccd2bf6dd81b2fca8335d384aeed93dd179e8c3a2'),
    # written by shape.freeze() from e9_summary.json q3c + v2_checks/front_measures.json + named_pts.json (statistics
    # and MediaPipe indices only: no MetaHuman mesh, map or state)
    'shape_calibration': (os.path.join(DATA, 'shape_calibration_v1.json'), None),
}
DENY_MODULES = ('onnxruntime', 'insightface')


class FrozenDataError(RuntimeError):
    pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


_PINS = {}


def _pin(name):
    path, sha = FROZEN[name]
    if sha is None:                 # the calibration's pin lives next to it (written by shape.freeze)
        pin = path + '.sha256'
        if not os.path.exists(pin):
            raise FrozenDataError(f'{name}: no pin file {pin} (run shape.freeze)')
        sha = open(pin).read().split()[0]
    return path, sha


def frozen(name):
    """The path of frozen file `name` after its sha256 check (once per process)."""
    path, sha = _pin(name)
    if name not in _PINS:
        if not os.path.exists(path):
            raise FrozenDataError(f'{name}: missing {path}')
        got = sha256_file(path)
        if got != sha:
            raise FrozenDataError(f'{name}: sha256 {got[:12]} is not the pinned {sha[:12]} ({path})')
        _PINS[name] = got
    return path


def frozen_json(name):
    with open(frozen(name)) as f:
        return json.load(f)


class _Deny(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in DENY_MODULES:
            raise ImportError(f'{fullname}: face-ID runtimes are not allowed in a measure process (S41)')
        return None


def block_face_id():
    """Refuse any later import of onnxruntime / insightface in this process (S41; REVIEW1 Q7 item 8)."""
    assert_no_face_id()
    if not any(isinstance(f, _Deny) for f in sys.meta_path):
        sys.meta_path.insert(0, _Deny())


def assert_no_face_id():
    bad = [m for m in sys.modules if m.split('.')[0] in DENY_MODULES]
    if bad:
        raise RuntimeError(f'face-ID modules already imported: {sorted(bad)[:4]} (S41)')
