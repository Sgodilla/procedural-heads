"""B of the fitter round: the contact sheet of the varied-face draw. One generator session on the
MetaHuman template (Round A's dev stage: the pooled-mean start, its start rows: studio rig, grey world, no HDRI, the
start skin and eyes for everyone, so only the shape differs), then for each drawn person face.set_shape(weights) and
a front and a three-quarter (left34) render at rest, tier P1 (512 px; enough for the sheet's tiles); the renders are
tiled into contact_sheet.png (each person: front then three-quarter, cropped to the head, 4 people per row). Laptop under the Blender
lock (the caller holds it). MetaHuman renders: D: only, never git or a page.

    <python> -I -B sheet_renders.py TREE DRAW.json OUT_DIR [GPU|CPU] [N]
"""
import hashlib
import json
import os
import sys
import time

TREE, DRAW, OUT = sys.argv[1:4]
DEVICE = sys.argv[4] if len(sys.argv) > 4 else 'GPU'
N = int(sys.argv[5]) if len(sys.argv) > 5 else 48
STAGE = '/data/chargen_data/agent_tmp/r3b/b/stage_ra_dev'
START = f'{STAGE}/pool/pool_mean_state.json'
CHAR = f'{STAGE}/template/mh01'
COLS, TILE, VIEWS, TIER = 8, 224, ('front', 'left34'), 'P1'


def main():
    sys.path.insert(0, os.path.join(TREE, 'runner'))
    import r3a_render as R
    people = [p for p in json.load(open(DRAW))['people'] if not p.get('failed')][:N]
    sha = hashlib.sha256(open(START, 'rb').read()).hexdigest()
    os.makedirs(OUT, exist_ok=True)
    s = R.Session({R._imports()[2].POOL_MEAN_FACE: {'path': START, 'sha256': sha}}, 'fitter-sheet', device=DEVICE,
                  threads=6, template=f'mh:{CHAR}')
    try:
        s.load_face(s.F.POOL_MEAN_FACE, sha)
        s.cell('start', [(r['name'], r['args']) for r in R.pool_start_rows({'skin': [], 'ref': 'front'}, s.built)])
        for p in people:
            if all(os.path.isfile(os.path.join(OUT, f'{p["person_id"]}_{v}.png')) for v in VIEWS):
                continue
            t0 = time.time()
            s.cell(f'{p["person_id"]} shape', [('face.set_shape', {'weights': p['weights']})])
            r = s.cell(f'{p["person_id"]} render', [('render', {'views': list(VIEWS), 'tier': TIER})])[0]
            ims = r['ok']
            assert len(ims) == len(VIEWS), r
            for v, im in zip(VIEWS, ims):
                R.keep_image(s.server.images[im['image_id']], os.path.join(OUT, f'{p["person_id"]}_{v}.png'))
            print(p['person_id'], p['kind'], round(time.time() - t0, 1), 's', flush=True)
    finally:
        s.close()
    sheet(people)
    print('done', flush=True)


def sheet(people):
    from PIL import Image, ImageDraw
    tiles = [(k, p, v) for k, p in enumerate(people) for v in VIEWS]
    rows = -(-len(tiles) // COLS)
    out = Image.new('RGB', (COLS * TILE, rows * TILE), (40, 40, 40))
    d = ImageDraw.Draw(out)
    for j, (k, p, v) in enumerate(tiles):
        im = Image.open(os.path.join(OUT, f'{p["person_id"]}_{v}.png')).convert('RGB')
        w, h = im.size
        im = im.crop((int(0.2 * w), int(0.1 * h), int(0.8 * w), int(0.1 * h + 0.6 * w))).resize((TILE, TILE))
        x, y = (j % COLS) * TILE, (j // COLS) * TILE
        out.paste(im, (x, y))
        if v == VIEWS[0]:
            d.text((x + 4, y + 4), f'{k + 1} {p["kind"]}', fill=(255, 255, 0))
    out.save(os.path.join(OUT, 'contact_sheet.png'))


if __name__ == '__main__':
    main()
