"""GATE C's photo check, the score (the fitter round): ArcFace cosine (harness/compare.FaceID, images read
with cv2.imread: BGR) of the library-skin renders against the build photo and the unseen test photo. In the test photo
(other people in frame) the face used is the detected face most similar to the build photo's. Evaluation only.

    <venv_tools python> -I -B photo_score.py HARNESS_DIR BUILD_PHOTO TEST_PHOTO RENDER [RENDER ...]
"""
import json
import os
import sys

HARNESS, BUILD, TEST = sys.argv[1:4]
RENDERS = sys.argv[4:]


def main():
    sys.path.insert(0, HARNESS)
    import cv2
    import numpy as np
    from compare import ARCFACE_DST, FaceID, umeyama
    fid = FaceID()

    def emb_face(img, f):
        M = umeyama(f['kps'], ARCFACE_DST)
        crop = cv2.warpAffine(img, M, (112, 112), borderValue=0)
        blob = cv2.dnn.blobFromImage(crop, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        e = fid.rec.run(None, {fid.rec_in: blob})[0][0]
        return e / np.linalg.norm(e)

    b, _ = fid.embed(cv2.imread(BUILD))
    timg = cv2.imread(TEST)
    faces = fid.detect(timg)
    te = [emb_face(timg, f) for f in faces]
    k = int(np.argmax([float(e @ b) for e in te]))
    t = te[k]
    out = {'build_vs_test': round(float(b @ t), 3), 'test_faces_found': len(faces), 'test_face_used': k}
    for r in RENDERS:
        e, _f = fid.embed(cv2.imread(r))
        name = os.path.basename(r)
        out[name] = None if e is None else {'vs_build': round(float(e @ b), 3), 'vs_test': round(float(e @ t), 3)}
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
