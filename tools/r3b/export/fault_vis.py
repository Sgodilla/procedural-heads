"""R3b: is a planted fault visible? The wrong cell's picture against the fix cell's picture (both as the model sees
them, the exported jpg): the picture is cut into a grid, each cell's mean absolute RGB difference (0-255) is taken,
and the score is the mean of the most different cells.
  a shot fault (framing, view, light) changes the whole picture: 16 x 16 grid, the 8 most different cells, at least 25
  any other fault (hair, eyes, skin, a face part) may be small: 32 x 32 grid, the 4 most different cells (an iris
  pair fills about that much), at least 15
Two renders of the same scene score 0.3-1.5 and 0.7-3.5 on the two scales (22 Nov test builds)."""
import numpy as np
from PIL import Image
RULES = {'shot': (16, 8, 25.0)}
RULE = (32, 4, 15.0)


def score(wrong_path, fix_path, grid, top):
    a = Image.open(wrong_path).convert('RGB')
    b = Image.open(fix_path).convert('RGB')
    if b.size != a.size:
        b = b.resize(a.size, Image.BILINEAR)
    d = np.abs(np.asarray(a, np.float32) - np.asarray(b, np.float32)).mean(2)
    h, w = d.shape
    gh, gw = h // grid, w // grid
    cells = d[:gh * grid, :gw * grid].reshape(grid, gh, grid, gw).mean((1, 3)).ravel()
    return float(np.sort(cells)[-top:].mean())


def visible(stage, wrong_path, fix_path):
    """(visible, score) of a planted fault of a stage."""
    grid, top, least = RULES.get(stage, RULE)
    s = score(wrong_path, fix_path, grid, top)
    return s >= least, round(s, 1)
