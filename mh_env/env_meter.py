"""The physics of the ENVIRONMENT axis in plain numpy (no bpy): light geometry and irradiance, the numbers of an HDRI
(its stats and its 256 x 128 luminance map) and the INCIDENT exposure meter. chargen mh_env, fix1 (2026-11-11, after
review 1: /data/chargen_data/env_2026-11-11/review1/REVIEW1.md).

Exposure is a WORLD setting, not an agent action. The meter (camera_exposure mode 'incident', the default everywhere):
  E    irradiance on a flat card at the face that faces the camera:
         ws * sum over the HDRI map of L * max(0, n . d) * dOmega    (the map's directions turned by the HDRI's
                                                                      rotation; ws = strength / mean luminance, the
                                                                      world strength env_prims sets)
       + sum over the practical lights of irradiance_at(...) * max(0, n . u)   (u = from the face toward the light)
       A plain grey world of luminance L gives pi * L.
  EV   log2(G / (0.18 E / pi)) + eps. An 18 % grey card renders at G = FACE_TARGET * 0.18 / 0.20 = 0.1314, so a face
       of albedo 0.20 lands where the old face-priority meter put every face (0.146), and a darker face renders darker
       by its albedo ratio.
  eps  ~ N(0, 0.3) EV clipped to +-0.7: photographic variety, drawn by env_draw from the shot's own stream and stored
       in the call's arguments; never a function of the character.
No render and no noise: the same EV on any device, independent of skin, hair and makeup. A recorded EV is what replay
uses; nothing re-meters. Checked against the grey-card render (tests/test_env_blender.py 'incident_matches_greycard',
the reviewer's t3: within 0.36 EV over 19 cases) and for skin tone ('incident_keeps_skin_tone', the reviewer's t2).

Conventions (as mhc_spec.light): azimuth 0 = in front of the face (the head looks down -Y), + = toward +X (the subject's
left), elevation + = up. An HDRI turned by +t moves every direction in it to azimuth + t.
"""
import hashlib
import math
import os
import re

import numpy as np

LUM = np.array([0.2126, 0.7152, 0.0722])          # Rec. 709 luminance (Blender's scene linear)
FACE_TARGET = 0.146          # mh_run.Stage / mhc_tools t_stage_meter: the median linear face luminance of the old meter
ALBEDO_REF = 0.20            # the face albedo that lands at FACE_TARGET under the incident meter
GREY = 0.18
G = FACE_TARGET * GREY / ALBEDO_REF                # 0.1314: where an 18 % grey card renders
EPS_SIGMA_EV, EPS_CLIP_EV = 0.3, 0.7
MAP_W, MAP_H = 256, 128
STATS_VERSION = 'v3'         # v3: keyed by the file's content hash (md5), with the 256 x 128 map beside it
SUN_SHARE_KEY = 'top0.1pct_share'


# ------------------------------------------------------------------------------------------------ directions
def unit(az_deg, el_deg):
    a, e = math.radians(float(az_deg)), math.radians(float(el_deg))
    return np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)])


def az_el_of(v):
    v = np.asarray(v, np.float64)
    n = float(np.linalg.norm(v)) or 1.0
    x, y, z = (v / n).tolist()
    return round(math.degrees(math.atan2(x, -y)), 2), round(math.degrees(math.asin(max(-1.0, min(1.0, z)))), 2)


def rot_z(deg):
    """The rotation that moves azimuth a to a + deg (counter-clockwise seen from above)."""
    t = math.radians(float(deg))
    return np.array([[math.cos(t), -math.sin(t), 0.0], [math.sin(t), math.cos(t), 0.0], [0.0, 0.0, 1.0]])


def equirect_dirs(w, h):
    """Unit directions (h, w, 3) of an equirectangular image's pixel centres in Blender's mapping (rows bottom to top,
    as Image.pixels): the image centre looks down +X and u grows clockwise seen from above; elevation = pi (v - 0.5);
    and each pixel's solid-angle weight cos(latitude). Checked against renders (tests/test_env_blender.py 'rotation';
    the reviewer's synthetic one-spot HDRI lands at the frame centre within 0.46 deg)."""
    a = 2.0 * math.pi * ((np.arange(w) + 0.5) / w - 0.5)
    el = math.pi * ((np.arange(h) + 0.5) / h - 0.5)
    ce, se = np.cos(el)[:, None], np.sin(el)[:, None]
    x = np.cos(a)[None, :] * ce
    y = -np.sin(a)[None, :] * ce
    z = np.broadcast_to(se, (h, w))
    return np.stack([x, y, z], -1), np.broadcast_to(ce, (h, w))


def block_solid_angles(w, h):
    """Exact solid angle (h, w) of each cell of a w x h equirectangular grid (rows bottom to top)."""
    lat = math.pi * (np.arange(h + 1) / h - 0.5)
    band = np.diff(np.sin(lat))                                   # sin(lat_hi) - sin(lat_lo), per row
    return np.broadcast_to((2.0 * math.pi / w) * band[:, None], (h, w)).copy()


# ------------------------------------------------------------------------------------------------ light geometry
def light_area_m2(shape, size_m, size_y_m=None):
    """Emitting area of a Blender area light: SQUARE size^2, RECTANGLE size x size_y, DISK pi/4 size^2, ELLIPSE
    pi/4 size x size_y (size = the diameter). 0 for a point light (shape None). The draw (power from a ratio) and the
    primitive (irradiance at the target) both use this (item 10: the draw used size^2 for disks)."""
    if shape is None:
        return 0.0
    s = float(size_m)
    sy = float(size_y_m) if size_y_m is not None else s
    if shape == 'SQUARE':
        return s * s
    if shape == 'RECTANGLE':
        return s * sy
    if shape == 'DISK':
        return math.pi / 4.0 * s * s
    if shape == 'ELLIPSE':
        return math.pi / 4.0 * s * sy
    raise KeyError(f'area light shape {shape!r}')


def irradiance_at(light, power_w, dist_m, area_m2=0.0):
    """On-axis irradiance at dist_m from a Blender light of power_w (Blender's units).
      POINT  P / (4 pi d^2).
      AREA   (Lambertian, one-sided, aimed at the target) of area A: P / (pi (d^2 + A / pi)), the disc formula with
             the area's equivalent radius (P / (pi d^2) for a small source).
    Measured against a rendered card (t1_prims_check 'power'): disk 1.000, screen 0.988-1.000, window
    0.974-0.996 at 0.5-4 m. NEAR-FIELD ERROR of a point lamp (documented, not corrected): Blender 5.2 renders a point
    light of radius r (shadow_soft_size = size / 2, soft falloff on by default) as P / (4 pi (d^2 + r^2)) on axis -- a
    0.3 m lamp read 0.917 / 0.978 / 0.994 / 0.9985 of P / (4 pi d^2) at 0.5 / 1 / 2 / 4 m, which is d^2 / (d^2 + r^2)
    to 3 decimals (derived from those four points). Lamps are drawn at 0.8-2.0 m with r = 0.10-0.225 m, so a lamp
    renders 0.2-7 % dimmer than its drawn ratio (worst: the largest lamp at 0.8 m). The window's 2.6 % at 1 m is the
    disc formula standing in for a rectangle: the exact point-to-rectangle form factor gives the measured value to
    0.1 % (derived, fix1; tests/test_env_blender.py 'card_irradiance' prints both)."""
    d2 = float(dist_m) ** 2
    if light == 'AREA':
        return float(power_w) / (math.pi * (d2 + float(area_m2) / math.pi))
    return float(power_w) / (4.0 * math.pi * d2)


def light_irradiance(light, power_w, dist_m, area_m2, az_deg, el_deg, normal):
    """irradiance_at x max(0, cos) on a card of unit normal `normal` at the light's target (the point-source
    approximation of the card's tilt)."""
    c = float(unit(az_deg, el_deg) @ np.asarray(normal, np.float64))
    return irradiance_at(light, power_w, dist_m, area_m2) * max(0.0, c)


# ------------------------------------------------------------------------------------------------ the HDRI's numbers
def lum_of(rgb):
    return np.maximum(np.asarray(rgb, np.float64) @ LUM, 0.0)


def _edges(n, m):
    return (np.arange(m + 1) * n) // m


def hdri_map_from_rgb(rgb, w=MAP_W, h=MAP_H):
    """The (h, w) luminance map of an equirectangular image rgb (H, W, 3, rows bottom to top, as Blender's pixels):
    each cell is the solid-angle-weighted mean luminance of its block of pixels (so sum(map * block_solid_angles)
    equals the image's integral to the weights' discretisation)."""
    H, W = rgb.shape[:2]
    lum = lum_of(rgb[..., :3])
    wt = np.cos(math.pi * ((np.arange(H) + 0.5) / H - 0.5))[:, None]     # (H, 1): equirect_dirs' weight, per row
    ys, xs = _edges(H, h), _edges(W, w)
    num = np.add.reduceat(np.add.reduceat(lum * wt, ys[:-1], axis=0), xs[:-1], axis=1)
    den = np.add.reduceat(np.add.reduceat(np.broadcast_to(wt, (H, W)), ys[:-1], axis=0), xs[:-1], axis=1)
    return num / np.maximum(den, 1e-300)


def stats_from_rgb(rgb):
    """The numbers of one HDRI at rotation 0 (the v2 maths, unchanged): cosine-weighted mean luminance and colour, the
    dominant light direction (the luminance-weighted mean direction, the first spherical-harmonic band) and its
    strength (|L1| / mean: 0 uniform, 1 a single point), the brightest pixel's direction and the share of the
    luminance in the brightest 0.1 % of the sphere (the sun share). fix2: the sums over equirect_dirs are taken row by
    row (the directions are separable in azimuth and elevation), so no (H, W, 3) direction array is built; the same
    numbers as before to float64 rounding (tests/test_env_pure.py 'stats_separable_same_numbers')."""
    H, W = rgb.shape[:2]
    rgb = np.asarray(rgb)[..., :3]
    lum = lum_of(rgb)
    a = 2.0 * math.pi * ((np.arange(W) + 0.5) / W - 0.5)                 # equirect_dirs' azimuth and elevation
    el = math.pi * ((np.arange(H) + 0.5) / H - 0.5)
    ce, se = np.cos(el), np.sin(el)
    lw = lum * ce[:, None]
    wsum = float(ce.sum()) * W
    mean = float(lw.sum() / wsum)
    l1 = np.array([float(ce @ (lw @ np.cos(a))), -float(ce @ (lw @ np.sin(a))), float(se @ lw.sum(1))]) / wsum
    i = int(np.argmax(lum))
    r, c = divmod(i, W)
    peak = np.array([math.cos(a[c]) * ce[r], -math.sin(a[c]) * ce[r], se[r]])
    flat = lw.ravel()
    k = max(1, flat.size // 1000)
    top = np.partition(flat, flat.size - k)[-k:]
    mean_rgb = (ce @ rgb.sum(1, dtype=np.float64)) / wsum
    return {'size': [int(W), int(H)], 'mean_lum': round(mean, 6),
            'mean_rgb': [round(float(x), 6) for x in mean_rgb],
            'dominant_az_deg': az_el_of(l1)[0], 'dominant_el_deg': az_el_of(l1)[1],
            'dominance': round(float(np.linalg.norm(l1)) / max(mean, 1e-9), 4),
            'peak_az_deg': az_el_of(peak)[0], 'peak_el_deg': az_el_of(peak)[1], 'peak_lum': round(float(lum.ravel()[i]), 3),
            SUN_SHARE_KEY: round(float(top.sum() / max(flat.sum(), 1e-12)), 4)}


def stats_from_rgb_v2(rgb):
    """The v2 implementation (one (H, W, 3) direction array), kept as the reference the separable sums are checked
    against."""
    H, W = rgb.shape[:2]
    rgb = np.asarray(rgb[..., :3], np.float64)
    lum = lum_of(rgb)
    dirs, wt = equirect_dirs(W, H)
    lw = lum * wt
    mean = float(lw.sum() / wt.sum())
    l1 = (lw[..., None] * dirs).sum((0, 1)) / wt.sum()
    i = int(np.argmax(lum))
    peak = dirs.reshape(-1, 3)[i]
    flat = lw.ravel()
    k = max(1, flat.size // 1000)
    top = np.partition(flat, flat.size - k)[-k:]
    return {'size': [int(W), int(H)], 'mean_lum': round(mean, 6),
            'mean_rgb': [round(float(x), 6) for x in (rgb * wt[..., None]).sum((0, 1)) / wt.sum()],
            'dominant_az_deg': az_el_of(l1)[0], 'dominant_el_deg': az_el_of(l1)[1],
            'dominance': round(float(np.linalg.norm(l1)) / max(mean, 1e-9), 4),
            'peak_az_deg': az_el_of(peak)[0], 'peak_el_deg': az_el_of(peak)[1], 'peak_lum': round(float(lum.ravel()[i]), 3),
            SUN_SHARE_KEY: round(float(top.sum() / max(flat.sum(), 1e-12)), 4)}


def hdri_id_of_file(name):
    m = re.match(r'(.+)_(\d+)k\.(hdr|exr)$', os.path.basename(name))
    return m.group(1) if m else os.path.splitext(os.path.basename(name))[0]


_MD5 = {}


def file_md5(path):
    """The file's md5 (Poly Haven's API lists the same hash per file): the content key of the stats cache and the map
    cache, and what a record pins. Cached per (path, size, mtime) in the process. 1 MB reads: a 4 MB read from /data
    (WSL drvfs) once failed with ENOMEM under memory pressure (fix1 mutation run M4)."""
    st = os.stat(path)
    k = (os.path.abspath(path), st.st_size, st.st_mtime_ns)
    if k not in _MD5:
        h = hashlib.md5()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                h.update(chunk)
        _MD5[k] = h.hexdigest()
    return _MD5[k]


def stats_key(md5):
    """The stats cache key: version and content hash (item 5: v2 keyed by file name and size)."""
    return f'{STATS_VERSION}|md5:{md5}'


def map_path(map_dir, md5, w=MAP_W, h=MAP_H):
    return os.path.join(map_dir, f'{md5}_{w}x{h}.npy')


def stats_by_id(stats_json):
    """{hdri id: stats} from a stats file's dict, current version only. Two versions of one id's file (two md5s)
    are both kept under 'versions' and the id maps to None: the caller must pin the md5 (ambiguous)."""
    out, seen = {}, {}
    for k, s in (stats_json or {}).items():
        if not k.startswith(STATS_VERSION + '|'):
            continue
        hid = s.get('hdri_id') or hdri_id_of_file(s.get('file', ''))
        seen.setdefault(hid, {})[s.get('md5')] = s
    for hid, by in seen.items():
        out[hid] = next(iter(by.values())) if len(by) == 1 else None
    return out


# ------------------------------------------------------------------------------------------------ the incident meter
def world_irradiance(lum_map, world_strength, rotation_deg, normal):
    """Irradiance on a card of unit normal `normal` from an equirectangular luminance map (h, w; rows bottom to top)
    rendered at world_strength and turned by rotation_deg."""
    m = np.asarray(lum_map, np.float64)
    h, w = m.shape
    dirs, _wt = equirect_dirs(w, h)
    d = dirs @ rot_z(rotation_deg).T
    cos = np.clip(d @ np.asarray(normal, np.float64), 0.0, None)
    return float(world_strength) * float((m * block_solid_angles(w, h) * cos).sum())


def uniform_world_irradiance(luminance):
    """A plain world of radiance L lights a card from its whole front hemisphere: pi * L."""
    return math.pi * float(luminance)


def incident_ev(E, eps_ev=0.0):
    """EV that renders an 18 % grey card under irradiance E at G, plus eps."""
    return math.log2(G / (GREY * max(float(E), 1e-12) / math.pi)) + float(eps_ev)


def draw_eps(rng):
    """eps ~ N(0, EPS_SIGMA_EV) clipped to +-EPS_CLIP_EV, from the shot's own stream (one rng.gauss call)."""
    return round(max(-EPS_CLIP_EV, min(EPS_CLIP_EV, rng.gauss(0.0, EPS_SIGMA_EV))), 4)
