"""measure.hair (oracle fit.4 and fit.5): the hair's texture read from one photo, and for tight hair its
length, as one word the model copies into find(kind="hair_style", query=...): 'tight-crop' (curly or coily, cut close
to the scalp: fade_4c, twa_4c), 'tight-longer' (curly or coily, longer), 'loose' (straight or wavy) or 'none' (no scalp
hair seen); beside it 'length': 'close crop', 'longer', 'not read' (loose hair) or 'none'. The design: two
texture groups plus none; then (after the fv2 Obama build grew short_4a, a ~5 cm round afro, on a close
crop) a close-crop read for tight hair only. The model picks the style by looking from the listing of its word.
Loose hair's length and every colour are not read (on synthetic people the 4-group length read was barely better than
a constant guess, and it read the real portrait's short hair as tied back).

The signals are tools/fitter/hair_study.py's, computed the same way on the same detections (the plain pass's points
and matrix, the segmenter's mask with its "others" (hat) class counted as hair: dark coily hair often reads as hat):
  silhouette  measure.hair.measure (frozen E3 code): r_temple, r_ear, crown_h, scalp, below_chin, hair_area, the
              bottom censoring flag; measure.hair.top_shares' hair share; the visible forehead height
  texture     the structure tensor's orientation coherence over the eroded hair class at a fixed face scale (300 px
              temple to temple) and five smoothing scales; the high-pass contrast of log luminance at two scales; the
              local orientation's consistency at three scales
A softmax regression over the five style groups (none, straight, wavy, curly, coily), fitted on TRAIN people's
MetaHuman renders (tools/fitter/hair_read_eval.py), gives the texture: the class of the largest summed probability.
On dev+eval people: 95.4 % of 347 photos, 95.2 % of 147 main photos (ref1); the Obama portrait reads tight
(p 0.995). Where it reads tight, a second regression (close crop against longer, tools/fitter/hair_len_study.py, on the
same signals plus the photo's pitch, face height and crown censoring; TRAIN people with tight hair) gives the length:
dev+eval 97.6 % of 170 photos, 98.6 % of 70 main photos; the Obama portrait reads close crop (p 0.91). A photo turned
past the file's yaw limit (45 deg) or without a face is refused, never guessed.

Files (MetaHuman-derived; D: on the laptop, a rented machine only by upload, never git): $CHARGEN_FITTER_DIR (default
the laptop's /data/chargen_data/agent_tmp/fitter/model) holds hair_read_v1.json and hair_len_v1.json, each pinned by
its sha256 here (PIN, PIN_LEN).
"""
import hashlib
import json
import os

import numpy as np

from . import hair as MH
from . import registry, rules
from .mp import pose_from_R

NAME = 'measure.hair'
DIR_DEFAULT = '/data/chargen_data/agent_tmp/fitter/model'
PIN = ('hair_read_v1.json', '963d5ffd32e08890')       # (name, sha256 prefix: the first 16 hex of the full sha256)
PIN_LEN = ('hair_len_v1.json', '8d544aa19defc161')    # fit.5: the tight-hair length read
READS = ('none', 'loose', 'tight')
LEN_WORDS = {'close': ('tight-crop', 'close crop'), 'longer': ('tight-longer', 'longer')}   # class -> (texture, length)
GROUP_READ = {'none': 'none', 'straight': 'loose', 'wavy': 'loose', 'curly': 'tight', 'coily': 'tight'}
TEX_SIGMAS = (1.5, 3.0, 6.0, 12.0, 24.0)
HP_SIGMAS = (1.5, 4.0)
ORI_SIGMAS = (10.0, 20.0, 40.0)
TEXT_NO_FACE = 'hair: no face was found in {iid}; read the hair on a photo that shows the face'
TEXT_TURNED = 'hair: {iid} is turned too far (yaw about {yaw:.0f} deg; at most {lim:.0f}): read another photo'
TEXT_SMALL = 'hair: the face in {iid} is too small to read the hair'
_CACHE = {}


def _path(name=None):
    return os.path.join(os.environ.get('CHARGEN_FITTER_DIR') or DIR_DEFAULT, name or PIN[0])


def _load(pin, classes, what):
    try:
        with open(_path(pin[0]), 'rb') as f:
            b = f.read()
    except OSError:
        tool = 'tools/fitter/hair_len_study.py' if pin[0] == PIN_LEN[0] else 'tools/fitter/hair_read_eval.py'
        raise rules.Defect('a missing input', f'{pin[0]}: not built. It is made from renders of MetaHuman heads, so it '
                           f'is not in this repository: run {tool} with your own MetaHuman access and put the file in '
                           f'$CHARGEN_FITTER_DIR (see docs/FITTER.md)') from None
    if len(pin[1]) < 16 or not hashlib.sha256(b).hexdigest().startswith(pin[1]):
        raise rules.Defect('a missing input', f'{pin[0]}: not the pinned {what} file')
    c = json.loads(b.decode('utf-8'))
    c['mu'], c['sd'], c['W'] = (np.asarray(c[k], np.float64) for k in ('mu', 'sd', 'W'))
    if c['W'].shape != (len(c['keys']) + 1, len(c['classes'])) or tuple(c['classes']) != tuple(classes):
        raise rules.Defect('a missing input', f'{pin[0]}: malformed')
    return c


def assets():
    """The texture read's constants, loaded once and checked against the pin (refused unless the file hashes to it)."""
    if 'c' not in _CACHE:
        _CACHE['c'] = _load(PIN, GROUP_READ, 'hair read')
    return _CACHE['c']


def assets_len():
    """fit.5: the tight-hair length read's constants (classes close, longer), loaded once, pinned as assets()."""
    if 'len' not in _CACHE:
        _CACHE['len'] = _load(PIN_LEN, LEN_WORDS, 'hair length')
    return _CACHE['len']


def texture(rgb, P, cm, cv2, u_ref=300.0):
    """hair_study.texture: coherence, high-pass contrast and orientation consistency over the eroded hair class."""
    u = float(np.linalg.norm(P[MH.TEMPLE[0]] - P[MH.TEMPLE[1]]))
    s = u_ref / max(u, 1.0)
    g = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32), None, fx=s, fy=s,
                   interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    m = cv2.resize((cm == 1).astype(np.uint8), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
    m = cv2.erode(m, np.ones((9, 9), np.uint8)) > 0
    out = {}
    if m.sum() < 50:
        return out
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    for sig in TEX_SIGMAS:
        J11, J22, J12 = (cv2.GaussianBlur(a, (0, 0), sig) for a in (gx * gx, gy * gy, gx * gy))
        c = np.sqrt((J11 - J22) ** 2 + 4 * J12 ** 2) / np.maximum(J11 + J22, 1e-3)
        out[f'coh{sig:g}'] = round(float(np.median(c[m])), 4)
    lg = np.log(g + 4.0)
    for sig in HP_SIGMAS:
        hp = lg - cv2.GaussianBlur(lg, (0, 0), sig)
        out[f'hp{sig:g}'] = round(float(np.median(np.abs(hp[m]))), 5)
    J11, J22, J12 = (cv2.GaussianBlur(a, (0, 0), 6.0) for a in (gx * gx, gy * gy, gx * gy))
    th = 0.5 * np.arctan2(2 * J12, J11 - J22)
    z = np.exp(2j * th)
    for big in ORI_SIGMAS:
        zs = cv2.GaussianBlur(z.real.astype(np.float32), (0, 0), big) + 1j * cv2.GaussianBlur(
            z.imag.astype(np.float32), (0, 0), big)
        out[f'ori{big:g}'] = round(float(np.median(np.abs(zs)[m])), 4)
    return out


def forehead(P, cm):
    """hair_study.forehead: the visible forehead height above the brow line, in face units."""
    u = float(np.linalg.norm(P[MH.TEMPLE[0]] - P[MH.TEMPLE[1]]))
    xm = float(np.mean(P[list(MH.MID), 0]))
    yb = float(np.mean(P[list(MH.BROW), 1]))
    x0, x1 = int(round(xm - 0.2 * u)), int(round(xm + 0.2 * u)) + 1
    sub = cm[:max(int(round(yb)), 0), max(0, x0):x1] == 3
    if not sub.any():
        return 0.0
    rows = np.where(sub.mean(1) > 0.5)[0]
    top = float(rows.min()) if len(rows) else float(np.where(sub.any(1))[0].min())
    return round((yb - top) / max(u, 1.0), 4)


def signals(rgb, P, cm, cv2):
    """{key: value or None} of one photo (hair_rule2.fvec with the hat class merged: the merged mask's silhouette when
    it is ok, else the segmenter's own). None: the silhouette is not ok (the read refuses)."""
    sil = MH.measure(P, cm, cv2)
    if sil.get('status') != 'ok':
        return None
    use_cm = cm
    if (cm == 5).any():
        cm2 = cm.copy()
        cm2[cm2 == 5] = 1
        sil2 = MH.measure(P, cm2, cv2)
        if sil2.get('status') == 'ok':
            sil, use_cm = sil2, cm2
    d = {k: sil.get(k) for k in ('r_temple', 'r_ear', 'crown_h', 'scalp', 'below_chin', 'hair_area')}
    d = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}
    d.update(texture(rgb, P, use_cm, cv2))
    d['forehead'] = forehead(P, use_cm)
    d['top_hair'] = MH.top_shares(P, use_cm).get('hair')
    d['cens_bottom'] = 1.0 if sil.get('cens_bottom') else 0.0
    d['brow_chin_u'] = sil.get('brow_chin_u')                       # fit.5: the length read's face height
    d['cens_crown'] = 1.0 if sil.get('cens_crown') else 0.0
    return d


def probabilities(c, d):
    """{group: p} of the five style groups for one photo's signals (a missing signal: the TRAIN mean)."""
    x = np.array([np.nan if d.get(k) is None else float(d[k]) for k in c['keys']], np.float64)
    z = (x - c['mu']) / c['sd']
    z = np.where(np.isfinite(z), z, 0.0)
    a = np.append(z, 1.0) @ c['W']
    p = np.exp(a - a.max())
    p /= p.sum()
    return {g: float(v) for g, v in zip(c['classes'], p)}


def read(p):
    """The texture class: the class (READS) of the largest summed probability."""
    s = {r: sum(v for g, v in p.items() if GROUP_READ[g] == r) for r in READS}
    return max(READS, key=lambda r: s[r]), s


def length(c, d):
    """fit.5: (the length class of tight hair, 'close' or 'longer', p close) from one photo's signals (d with 'pitch')."""
    x = np.array([np.nan if d.get(k) is None else float(d[k]) for k in c['keys']], np.float64)
    z = (x - c['mu']) / c['sd']
    z = np.where(np.isfinite(z), z, 0.0)
    a = np.append(z, 1.0) @ c['W']
    p = np.exp(a - a.max())
    p /= p.sum()
    return ('close' if p[0] >= 0.5 else 'longer'), float(p[0])


@registry.body(NAME)
def hair(ctx, image):
    c, cl = assets(), assets_len()
    det = ctx.det(image)
    if det is None or det.get('mat') is None:
        ctx.refuse(TEXT_NO_FACE.format(iid=image.id))
    pose = pose_from_R(np.asarray(det['mat'], np.float64)[:3, :3])
    yaw = abs(pose[0])
    if yaw > float(c['yaw_max_deg']):
        ctx.refuse(TEXT_TURNED.format(iid=image.id, yaw=yaw, lim=float(c['yaw_max_deg'])))
    import cv2
    P = np.asarray(det.get('pts_plain', det['pts']), np.float64)
    d = signals(ctx.rgb(image), P, ctx.seg(image), cv2)
    if d is None:
        ctx.refuse(TEXT_SMALL.format(iid=image.id))
    word, s = read(probabilities(c, d))
    log = {'p': {k: round(v, 4) for k, v in s.items()}, 'yaw_deg': round(yaw, 2)}
    if word == 'tight':
        d['pitch'] = round(float(pose[1]), 2)                      # as hair_study.py's mp_pose
        k, pc = length(cl, d)
        log['p_close'] = round(pc, 4)
        texture, size = LEN_WORDS[k]
    else:
        texture, size = word, ('not read' if word == 'loose' else 'none')
    ctx.log('hair_read', log)
    return {'texture': texture, 'length': size}
