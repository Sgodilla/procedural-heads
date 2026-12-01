"""The studio's upload job: one front photo -> the likeness-v1 head (likeness/pipeline.py: PCA shape fit, photo skin,
rule-chosen hair), with status.json progress for the page.

    general_fitter.py --front PHOTO --out JOB_DIR [--three-quarter PHOTO]

The three-quarter photo is accepted and not used (likeness-v1 reads the front photo only). An earlier DNA-slider fitter
was a second method here; it is not part of the public repository.
"""
import argparse
import json
import os
import sys
import time


def write_status(out_dir, step, pct, message, extra=None):
    st = {'step': step, 'pct': pct, 'message': message, 'ts': round(time.time(), 2)}
    if extra:
        st.update(extra)
    p = os.path.join(out_dir, 'status.json')
    with open(p + '.tmp', 'w') as f:
        json.dump(st, f, indent=1)
    os.replace(p + '.tmp', p)


def run_likeness(front, out_dir):
    """likeness-v1 (chargen_studio/likeness/pipeline.py): PCA shape fit + photo-painted skin + rule-chosen hair."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'likeness'))
    import pipeline as LK
    steps = {'extract': 'extract', 'fit': 'stage1', 'texture': 'stage2', 'rules': 'stage3'}
    summ = LK.run(front, out_dir, lambda st, pct, msg: write_status(out_dir, steps.get(st, st), pct, msg))
    try:
        from PIL import Image
        Image.open(summ['files']['overlay']).save(os.path.join(out_dir, 'overlay_front.png'))
    except Exception:  # noqa: BLE001
        pass
    tone_folder = (summ.get('skin') or {}).get('folder') or 's2'
    hair = summ.get('hair') or {}
    return {
        'method': summ['version'],
        'median_px_err': round(float(summ['median_px_err']), 2),
        'auto_tone': tone_folder,
        'skin_L': (summ.get('skin') or {}).get('skin_Lstar'),
        'albedo_url': f'/api/job/{os.path.basename(os.path.normpath(out_dir))}/albedo',
        'hair_style': hair.get('style') or 'none',
        'hair_colour': {k: hair.get(k) for k in ('melanin', 'redness', 'grey_frac')},
        'brow_colour': summ.get('brows'),
        'iris': summ.get('iris'),
        'expression_front': summ.get('expression_front'),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--front', required=True)
    ap.add_argument('--three-quarter', default='', help='accepted, not used by likeness-v1')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    try:
        write_status(a.out, 'extract', 10, 'Extracting 478 landmarks, ears & hairline segmentation...')
        res = run_likeness(a.front, a.out)
        res['seconds'] = round(time.time() - t0, 1)
        write_status(a.out, 'done', 100, f'3D MetaHuman ready in {res["seconds"]}s (median {res["median_px_err"]} px)!', res)
    except Exception as e:
        write_status(a.out, 'error', 0, f'{type(e).__name__}: {str(e)[:300]}')
        raise


if __name__ == '__main__':
    main()
