"""GATE A, part 2 (the fitter round): expressions on top of a fitted full shape. For each person given: one
generator session on the MetaHuman template (Round A's dev stage: the pooled-mean start, skin and eyes built, the
expression basis on), the episode's start rows (studio rig, grey world: no HDRI), the person's own skin and eyes rows
(target.json), then face.set_shape(weights) and four front renders: at rest, expr.set smile_teeth 0.9, expr.blink 1.0
and expr.set surprise 0.9. Also the start head at rest and smiling, for comparison. Laptop GPU under the Blender lock
(the caller holds it), tier P2. MetaHuman renders: D: only, never git or a page.

    <python> -I -B expr_renders.py TREE WEIGHTS.json OUT_DIR [GPU|CPU]     WEIGHTS.json: {person_id: [405 weights], ...}
"""
import hashlib
import json
import os
import sys
import time

TREE, WEIGHTS, OUT = sys.argv[1:4]
DEVICE = sys.argv[4] if len(sys.argv) > 4 else 'GPU'      # CPU when the GPU guard (5,000 MB free) blocks
STAGE = '/data/chargen_data/agent_tmp/r3b/b/stage_ra_dev'
START = f'{STAGE}/pool/pool_mean_state.json'
CHAR = f'{STAGE}/template/mh01'
EXPRS = (('rest', []), ('smile', [('expr.set', {'name': 'smile_teeth', 'intensity': 0.9})]),
         ('blink', [('expr.blink', {'amount': 1.0})]), ('surprise', [('expr.set', {'name': 'surprise', 'intensity': 0.9})]))


def target_of(pid):
    import glob
    p = glob.glob(f'{STAGE}/blocks/*/{pid}/target.json')
    if not p:
        p = glob.glob(f'/data/chargen_data/agent_tmp/r3b/b/stage_ra_eval/blocks/*/{pid}/target.json')
    return json.load(open(p[0]))


def main():
    sys.path.insert(0, os.path.join(TREE, 'runner'))
    import r3a_render as R
    weights = json.load(open(WEIGHTS))
    sha = hashlib.sha256(open(START, 'rb').read()).hexdigest()
    os.makedirs(OUT, exist_ok=True)
    s = R.Session({R._imports()[2].POOL_MEAN_FACE: {'path': START, 'sha256': sha}}, 'fitter-expr', device=DEVICE,
                  threads=6, template=f'mh:{CHAR}', expr=True)
    F = s.F
    try:
        s.load_face(F.POOL_MEAN_FACE, sha)
        start = R.pool_start_rows({'skin': [], 'ref': 'front'}, s.built)
        s.cell('start', [(r['name'], r['args']) for r in start])
        people = [('start', None)] + list(weights.items())
        for pid, w in people:
            t0 = time.time()
            if pid != 'start':
                s.cell(f'{pid} character', R.character_calls(target_of(pid)))
            if w is not None:
                s.cell(f'{pid} shape', [('face.set_shape', {'weights': w})])
            for name, calls in EXPRS if pid != 'start' else EXPRS[:2]:
                s.cell(f'{pid} {name}', [('expr.reset', {})] + calls)
                img = s.render(f'{pid} {name} render', 'P2')
                R.keep_image(img, os.path.join(OUT, f'{pid}_{name}.png'))
            s.cell(f'{pid} reset', [('expr.reset', {})])
            print(pid, 'rendered', round(time.time() - t0, 1), 's', flush=True)
    finally:
        s.close()
    print('done', flush=True)


if __name__ == '__main__':
    main()
