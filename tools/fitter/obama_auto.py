"""face_fit's own expression read on one upload photo (evaluation only, never training data): the real
tool path as the Try page runs it (ref1 = ref2 = the same upload), through a generator-mode server on the R3a start
and the real measure service, called twice:
  auto    f = cg.measure.face_fit(images=[ref1, ref2])                       (the tool decides rest and the mouth)
  night   f = cg.measure.face_fit(images=[ref1, ref2], rest=[ref1, ref2])   (the fv1 night model's call)
each followed by face.set_shape. Writes OUT_DIR/{auto,night}.json (reply text, weights) and a character file per
call made from BASE_CHAR.py (a build's character file: its face.set_shape weights replaced, everything else kept).
Authority python (the authority venv), no Blender.
    <python> -I -B obama_auto.py TREE PHOTO BASE_CHAR.py OUT_DIR
"""
import hashlib
import json
import os
import re
import sys

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
TREE, PHOTO, BASE, OUT = sys.argv[1:5]
START = '/data/chargen_data/agent_tmp/r3b/b/stage_ra_dev/pool/pool_mean_state.json'


def main():
    for p in (os.path.join(TREE, 'scene_server'), TREE):
        sys.path.insert(0, p)
    from PIL import Image
    import backend as B
    import server as S
    import runner.r3a_faces as F
    os.makedirs(OUT, exist_ok=True)
    W, H = Image.open(PHOTO).size
    sha = hashlib.sha256(open(START, 'rb').read()).hexdigest()
    fa = F.authority_class()({F.POOL_MEAN_FACE: {'path': START, 'sha256': sha}}, screening=True)
    refs = [{'image_id': r, 'view': 'upload', 'size': [W, H], 'file': PHOTO} for r in ('ref1', 'ref2')]
    base = open(BASE).read()
    shape_line = re.compile(r'^cg\.face\.set_shape\(weights=\[[^\]]*\]\)$', re.M)
    assert len(shape_line.findall(base)) == 1, 'the base character file needs exactly one face.set_shape line'
    for name, args in (('auto', {'images': ['ref1', 'ref2']}),
                       ('night', {'images': ['ref1', 'ref2'], 'rest': ['ref1', 'ref2'], 'exclude': []})):
        b = B.BlenderBackend(worker=None, face=fa, built=('face',), mode='generator', refs=refs,
                             template={'kind': 'topo', 'face': F.POOL_MEAN_FACE, 'library': F.LIBRARY_NAME,
                                       'id': f'topo:{F.POOL_MEAN_FACE}'})
        s = S.Server(b, budget=24)
        b.bind(s)
        b.load_face(F.POOL_MEAN_FACE, F.LIBRARY_NAME, sha256=sha)
        tok = s.attach('obama')
        s.begin('cell', client=tok)
        fit = s.handle('measure.face_fit', args, client=tok)
        if 'error' in fit:
            raise SystemExit(f'{name}: {fit["error"][:400]} {s.internal_errors}')
        w = fit['ok']['value']['shape']['weights']
        r = s.handle('face.set_shape', {'weights': w}, client=tok)
        s.end('error' not in r)
        out = {'call': args, 'text': fit['ok'].get('text', ''), 'weights': w,
               'photos': {k: {kk: vv for kk, vv in v.items() if kk not in ('ov_photo', 'ov_fit')}
                          for k, v in fit['ok']['value'].items() if k.startswith('photo')}}
        json.dump(out, open(os.path.join(OUT, f'{name}.json'), 'w'), indent=1)
        line = 'cg.face.set_shape(weights=[' + ', '.join(str(round(float(x), 4)) for x in w) + '])'
        open(os.path.join(OUT, f'character_{name}.py'), 'w').write(shape_line.sub(lambda m: line, base))
        print(f'== {name}\n{out["text"]}\n', flush=True)
        s.close()
        b.close()


if __name__ == '__main__':
    main()
