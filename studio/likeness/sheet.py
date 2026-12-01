"""Side-by-side sheet: sheet.py OUT.png TILE_H img1[:label] img2[:label] ..."""
import sys
from PIL import Image, ImageDraw

out, th = sys.argv[1], int(sys.argv[2])
ims = []
for a in sys.argv[3:]:
    p, _, lab = a.partition('::')
    im = Image.open(p).convert('RGB')
    w = int(im.width * th / im.height)
    ims.append((im.resize((w, th), Image.LANCZOS), lab))
W = sum(i.width for i, _ in ims) + 8 * (len(ims) + 1)
S = Image.new('RGB', (W, th + 36), (20, 20, 24))
d = ImageDraw.Draw(S)
x = 8
for im, lab in ims:
    S.paste(im, (x, 30))
    d.text((x + 4, 8), lab, fill=(235, 235, 235))
    x += im.width + 8
S.save(out)
