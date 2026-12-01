"""Likeness pipeline v1: one front photo -> fitted MetaHuman head + photo-painted albedo + rule-chosen hair/colours.

  pipeline.py --front PHOTO --out DIR            (any python; it shells out to the two venvs)

Steps (every value is measured from the photo or fixed by a rule; nothing is tuned per person):
  1. photo_extract.py  MediaPipe TTA9 landmarks, segmentation, pose          -> DIR/lk/front.npz
  2. fit.py            PCA(K=200) MetaHuman shape + camera + expression       -> DIR/lk/fit/{fit.json, neutral.npy, ...}
  3. texture.py        photo skin projected through the fitted camera,
                       visibility/grazing/starvation weights, SH9 de-light,
                       blended into a library base skin chosen by photo L*    -> DIR/lk/fit/tex/albedo.png
  4. rules.py          hair style (silhouette nearest neighbour), hair/brow
                       colour (hair LUT), grey share, iris melanin            -> DIR/lk/rules.json
Writes DIR/likeness.json (summary) and DIR/fitted_neutral.npy (the neutral head, DNA cm).
"""
import argparse
import json
import os
import shutil
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY_TOOLS = os.path.expanduser('~/venvs/chargen-tools/bin/python3')
PY_TORCH = os.path.expanduser('~/venvs/chargen-model/bin/python')
HAIR_TABLE = os.path.join(HERE, 'data', 'hair_table.json')
FIT_ARGS = ['--K', '200', '--sigma', '0.02', '--expr-prior', '10']
VERSION = 'likeness-v1'


def _run(cmd, log, env=None):
    r = subprocess.run(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                       env=dict(os.environ, **env) if env else None)
    with open(log, 'a') as f:
        f.write('$ ' + ' '.join(cmd) + '\n' + r.stdout + '\n')
    if r.returncode != 0:
        raise RuntimeError(f'{next(os.path.basename(c) for c in cmd if c.endswith(".py"))} failed: ' + r.stdout[-400:])
    return r.stdout


def run(front, out, status=None):
    st = status or (lambda step, pct, msg: None)
    lk = os.path.join(out, 'lk')
    os.makedirs(lk, exist_ok=True)
    log = os.path.join(lk, 'pipeline.log')
    t0 = time.time()
    st('extract', 15, 'Landmarks, segmentation and pose from the photo...')
    npz = os.path.join(lk, 'front.npz')
    _run([PY_TOOLS, os.path.join(HERE, 'photo_extract.py'), front, npz], log)
    st('fit', 35, 'Fitting the MetaHuman shape, camera and expression...')
    fit_dir = os.path.join(lk, 'fit')
    fit_cmd = [PY_TORCH, os.path.join(HERE, 'fit.py'), '--front', npz, '--out', fit_dir] + FIT_ARGS
    if os.environ.get('LK_FIT_DEVICE') == 'cpu':
        _run(fit_cmd, log, env={'CUDA_VISIBLE_DEVICES': ''})        # CPU torch: slower, needs no GPU lock
    else:
        _run([os.path.join(HERE, 'gpu_guard.sh')] + fit_cmd, log)    # GPU: laptop lock + free-memory guard
    st('texture', 65, 'Painting the skin from the photo...')
    tex = os.path.join(fit_dir, 'tex')
    _run([PY_TOOLS, os.path.join(HERE, 'texture.py'), '--fit', fit_dir, '--photo', npz, '--out', tex], log)
    st('rules', 85, 'Choosing hair, hair colour and iris from the photo...')
    rules_p = os.path.join(lk, 'rules.json')
    _run([PY_TOOLS, os.path.join(HERE, 'rules.py'), 'photo', npz, HAIR_TABLE, rules_p, fit_dir], log)
    shutil.copyfile(os.path.join(fit_dir, 'neutral.npy'), os.path.join(out, 'fitted_neutral.npy'))
    fitj = json.load(open(os.path.join(fit_dir, 'fit.json')))
    texj = json.load(open(os.path.join(tex, 'texture.json')))
    rules = json.load(open(rules_p))
    fv = fitj['views']['front']
    summary = {
        'version': VERSION,
        'seconds': round(time.time() - t0, 1),
        'median_px_err': fv.get('median_px'),
        'median_pct_iod': round(100.0 * fv['median_px'] / fv['iod_px'], 2) if fv.get('iod_px') else None,
        'expression_front': fv.get('expr'),
        'skin': {'tone': texj.get('tone'), 'folder': texj.get('folder'), 'index': texj.get('index', 0),
                 'skin_Lstar': texj.get('skin_Lstar')},
        'hair': {'style': rules.get('hair_style'), **(rules.get('hair_colour') or {})},
        'brows': rules.get('brow_colour'),
        'iris': rules.get('iris'),
        'hair_ranked': rules.get('hair_ranked'),
        'files': {'albedo': os.path.join(tex, 'albedo.png'), 'coverage': os.path.join(tex, 'coverage.png'),
                  'neutral': os.path.join(out, 'fitted_neutral.npy'), 'overlay': os.path.join(fit_dir, 'overlay_front.jpg')},
    }
    json.dump(summary, open(os.path.join(out, 'likeness.json'), 'w'), indent=1)
    return summary


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--front', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    print(json.dumps(run(a.front, a.out, lambda s, p, m: print(f'[{p:3d}%] {s}: {m}', flush=True)), indent=1))
