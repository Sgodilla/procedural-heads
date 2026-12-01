"""measure.face_fit's overlay images (the fitter round, the authority side, PIL + pngstrip).

For each fitted photo the service returns the drawn landmarks twice: where the reader found them on the photo
(ov_photo) and where the fitted head puts them (ov_fit), in the photo's pixels. The server takes those two lists out of
the reply and draws, on a copy of the photo cropped to the face: the photo's points (small cyan dots), the fitted points
(green dots) and an arrow from each fitted point to its photo point, drawn ARROW_GAIN times its length (red) so a
residual of 1 % of the eye distance is visible. The image is written stripped (pngstrip.write_rgb + publish, no text
chunks) and gets an image id v<n> the model can show. Nothing else of the photo or the fit is drawn.
"""
import io

ARROW_GAIN = 4.0
OUT_MAX = 512                 # px, the longer side of the overlay
MARGIN = 0.35                 # of the point box, around the face


def draw(photo_png, ov_photo, ov_fit):
    """(PNG bytes, [w, h]) of the overlay of one photo. photo_png: the photo's bytes; points [[x, y], ...] px."""
    from PIL import Image, ImageDraw
    import pngstrip
    im = Image.open(io.BytesIO(photo_png)).convert('RGB')
    pts = list(ov_photo) + list(ov_fit)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    m = MARGIN * max(x1 - x0, y1 - y0, 1.0)
    box = (max(0, int(x0 - m)), max(0, int(y0 - m)), min(im.width, int(x1 + m) + 1), min(im.height, int(y1 + m) + 1))
    im = im.crop(box)
    s = OUT_MAX / max(im.width, im.height)
    im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.BILINEAR)
    d = ImageDraw.Draw(im)

    def at(p):
        return ((p[0] - box[0]) * s, (p[1] - box[1]) * s)

    for a, b in zip(ov_fit, ov_photo):
        fa, pb = at(a), at(b)
        tip = (fa[0] + ARROW_GAIN * (pb[0] - fa[0]), fa[1] + ARROW_GAIN * (pb[1] - fa[1]))
        d.line([fa, tip], fill=(230, 40, 40), width=1)
    for p in ov_photo:
        x, y = at(p)
        d.ellipse([x - 1.5, y - 1.5, x + 1.5, y + 1.5], fill=(40, 220, 230))
    for p in ov_fit:
        x, y = at(p)
        d.ellipse([x - 1.5, y - 1.5, x + 1.5, y + 1.5], fill=(40, 230, 60))
    return pngstrip.write_rgb(im.width, im.height, im.tobytes()), [im.width, im.height]
