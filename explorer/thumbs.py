"""The explorer's offline thumbnailer: small JPEG copies of the pictures the gallery shows, so a page of 300 tiles
loads kilobytes, not megabytes. Pillow and the standard library; no Blender, no GPU. The server starts it by itself
when its config names a Python with Pillow (thumb_python); by hand:

    cd <repo root> && nice -n 15 <venv python> -I -B explorer/thumbs.py --config explorer/explorer.json
    ... explorer/thumbs.py --jobs -        # a JSON list [{src, dst, w}] on stdin (what the server sends)

A job may also carry 'check': the path of a small JSON file to write next to the copy, with a colour test of the
face region ({"teal_px", "face_px"}: how many pixels of the face are green or teal, a colour skin does not have and
a sign of a rendering fault). The server asks for it on the front scene photo only.

Each small copy goes to <cache_root>/thumbs/ under a name made from the source's path, size and time, so a changed
picture gets a new copy. Written to a temporary name and renamed; an existing file is kept. The copies are
MetaHuman-derived like their sources: the cache stays on the local disk, never in git.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
QUALITY = 86


# The face in a front scene photo, as shares of the frame (the run frames every front photo the same way: the face
# fills 36 % of the frame height). An ellipse from forehead to chin, the two eyes left out (an iris may be green).
FACE = (0.5, 0.31, 0.115, 0.15)                    # centre x, centre y, radius x, radius y
EYES = ((0.455, 0.305), (0.545, 0.305))
EYE_R = (0.034, 0.02)
TEAL_HUE = (75, 200)                               # degrees: green to teal
TEAL_MIN_S, TEAL_MIN_V = 0.28, 0.2


def colour_check(im):
    """{'teal_px', 'face_px'} of an RGB picture: the pixels of the face region whose hue is green or teal."""
    from PIL import Image, ImageChops, ImageDraw
    w, h = im.size
    cx, cy, rx, ry = FACE
    box = (round((cx - rx) * w), round((cy - ry) * h), round((cx + rx) * w), round((cy + ry) * h))
    crop = im.crop(box).convert('HSV')
    mask = Image.new('L', crop.size, 0)
    d = ImageDraw.Draw(mask)
    d.ellipse((0, 0, crop.size[0] - 1, crop.size[1] - 1), fill=255)
    for ex, ey in EYES:
        d.ellipse(((ex - EYE_R[0]) * w - box[0], (ey - EYE_R[1]) * h - box[1],
                   (ex + EYE_R[0]) * w - box[0], (ey + EYE_R[1]) * h - box[1]), fill=0)
    hue, sat, val = crop.split()
    lo, hi = TEAL_HUE[0] * 255 / 360, TEAL_HUE[1] * 255 / 360
    hit = ImageChops.multiply(hue.point(lambda v: 255 if lo <= v <= hi else 0),
                              sat.point(lambda v: 255 if v > TEAL_MIN_S * 255 else 0))
    hit = ImageChops.multiply(hit, val.point(lambda v: 255 if v > TEAL_MIN_V * 255 else 0))
    hit = ImageChops.multiply(hit, mask)
    return {'teal_px': hit.histogram()[255], 'face_px': mask.histogram()[255]}


def make(job):
    """Write one small copy (and the colour test, when the job asks for one). -> True when something was written."""
    from PIL import Image
    src, dst, w = job['src'], job['dst'], int(job['w'])
    check = job.get('check')
    need_copy, need_check = not os.path.exists(dst), bool(check) and not os.path.exists(check)
    if not need_copy and not need_check:
        return False
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with Image.open(src) as im:
        im = im.convert('RGB')
        if need_check:
            tmp = f'{check}.tmp{os.getpid()}'
            with open(tmp, 'w') as f:
                json.dump(dict(colour_check(im), schema='explorer_colour_check/1'), f)
            os.replace(tmp, check)
        if not need_copy:
            return True
        if im.width > w:
            im = im.resize((w, max(1, round(im.height * w / im.width))), Image.LANCZOS)
        tmp = f'{dst}.tmp{os.getpid()}'
        im.save(tmp, 'JPEG', quality=QUALITY, optimize=True)
    os.replace(tmp, dst)
    return True


def run(jobs):
    done = failed = 0
    for j in jobs:
        try:
            done += bool(make(j))
        except (OSError, ValueError, KeyError) as e:
            failed += 1
            print(f'thumbs: one picture not copied: {type(e).__name__}', file=sys.stderr)
    print(f'thumbs: {len(jobs)} asked, {done} written, {failed} failed', flush=True)
    return 1 if failed else 0


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--config', default=None)
    g.add_argument('--jobs', default=None, help="'-' reads a JSON list of {src, dst, w} from stdin")
    a = ap.parse_args(argv)
    try:
        os.nice(max(0, 15 - os.nice(0)))
    except OSError:
        pass
    if a.jobs is not None:
        jobs = json.load(sys.stdin if a.jobs == '-' else open(a.jobs))
    else:
        if ROOT not in sys.path:
            sys.path.insert(0, ROOT)
        from explorer import data
        jobs = data.Store(data.load_config(a.config or os.path.join(HERE, 'explorer.json'))).thumb_jobs()
    return run([j for j in jobs if isinstance(j, dict)])


if __name__ == '__main__':
    sys.exit(main())
