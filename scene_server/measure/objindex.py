"""The MetaHuman object -> class map for Cycles' object-index pass, and the truth masks a render's passes give
(REVIEW1 Q7 item 7: photoreal/photostyle._mask_class reads ICT object names, so every MetaHuman object fell into
'other'). Pure Python + numpy; the Blender side (setting pass_index, the garment AOV) is in design/primitives/e10.

Objects of an mh_character scene (mh_head import of the DNA meshes; mh_hair2 / mh_hair / mh_beard strands):
  hair     MHHair_scalp, MHHair_fly, MHHair_baby, MHHair_part     (mh_groom.OBJ*; mh_run.OBJ_OF)
  brows    MHHair_brows                                            (mh_brows.OBJ)
  beard    MHBeard                                                 (mh_beard.OBJ)
  lashes   *eyelashes* (the DNA's eyelashes mesh) and any *lash* strands
  eyes     *eyeLeft*, *eyeRight*, *eyeshell*, *eyeEdge*, *cartilage* (the caruncle piece), *cornea*
  mouth    *teeth*, *saliva*
  skin     *head* (head_lod0_mesh: face, scalp, neck, bust) and *body*
  other    anything else that renders (classified, never silently background)
The garment is not an object: mh_garment paints it into the head's skin material (mh_top.py, node 'mhgt_coverage').
The renderer writes that coverage to a value AOV named 'garment'; garment = skin pixels with coverage >= 0.5.

Pass indices: every class renders as its CLASS_ID except 'eyes', whose objects each take their own EYE_PART_ID (16-22)
so that the eyeball meshes can be told apart from the occlusion shell, the tear line, the caruncle and a cornea
(E10_job.json v3, arm 3's report-only variant (a)). class_map folds 16-22 back into 'eyes' (6), so every class truth
is the same as with one index per class; renders made before this change (eyes = 6) read the same through class_map.
The index pass records, per pixel, the first surface whose alpha is at least the view layer's pass_alpha_threshold
(Cycles' default 0.5; alpha = 1 - mean transparent colour), at the pixel's first sample (integer values only).
"""
import numpy as np

CLASS_ID = {'background': 0, 'skin': 1, 'hair': 2, 'brows': 3, 'lashes': 4, 'beard': 5, 'eyes': 6, 'mouth': 7,
            'other': 8}
CLASS_OF_ID = {v: k for k, v in CLASS_ID.items()}
GARMENT = 9                       # derived class (skin pixel under the garment AOV), never a pass_index
EYE_PART_ID = {'eyeLeft': 16, 'eyeRight': 17, 'eyeshell': 18, 'eyeEdge': 19, 'cartilage': 20, 'cornea': 21,
               'eye_other': 22}
EYEBALLS = ('eyeLeft', 'eyeRight')          # the DNA's eyeball meshes (one surface each: sclera, iris, cornea bulge)
EYE_PART_RULES = [('eyeLeft', 'eyeleft'), ('eyeRight', 'eyeright'), ('eyeshell', 'eyeshell'), ('eyeEdge', 'eyeedge'),
                  ('cartilage', 'cartilage'), ('cornea', 'cornea')]       # first match wins; else 'eye_other'
RULES = [                         # first match wins; lower-case substring / prefix tests
    ('brows', lambda n: n == 'mhhair_brows' or n.startswith('mhhair_brows')),
    ('hair', lambda n: n.startswith('mhhair_')),
    ('beard', lambda n: n.startswith('mhbeard')),
    ('lashes', lambda n: 'eyelash' in n or 'lash' in n),
    ('eyes', lambda n: any(k in n for k in ('eyeleft', 'eyeright', 'eyeshell', 'eyeedge', 'cartilage', 'cornea',
                                            'eye_l', 'eye_r'))),
    ('mouth', lambda n: 'teeth' in n or 'saliva' in n),
    ('skin', lambda n: 'head' in n or 'body' in n),
]
SEG = {'background': 0, 'hair': 1, 'body_skin': 2, 'face_skin': 3, 'clothes': 4, 'others': 5}


def classify(name, obj_type='MESH'):
    """Class name of one Blender object (lights, cameras and empties: None = not rendered)."""
    if obj_type in ('LIGHT', 'CAMERA', 'EMPTY', 'ARMATURE', 'LATTICE', 'SPEAKER', 'LIGHT_PROBE'):
        return None
    n = str(name).lower()
    for cls, test in RULES:
        if test(n):
            return cls
    return 'other'


def eye_part(name):
    """The EYE_PART_ID key of an object of class 'eyes'."""
    n = str(name).lower()
    return next((p for p, k in EYE_PART_RULES if k in n), 'eye_other')


def table(objects):
    """[(name, type)] -> {name: (class, pass_index)} for the objects that render ('eyes' objects: their part's id)."""
    out = {}
    for name, typ in objects:
        c = classify(name, typ)
        if c is not None:
            out[name] = (c, EYE_PART_ID[eye_part(name)] if c == 'eyes' else CLASS_ID[c])
    return out


def index_ids(index):
    return np.rint(np.asarray(index, np.float64)).astype(np.int16)


def eyeballs(index):
    """{'eyeLeft' | 'eyeRight': (H, W) bool}: the pixels whose first recorded surface is that eyeball mesh."""
    c = index_ids(index)
    return {p: c == EYE_PART_ID[p] for p in EYEBALLS}


def class_map(index, garment=None, garment_min=0.5):
    """(H, W) int class ids from the object-index pass (float, rounded; eye parts folded into 'eyes'), with garment
    (H, W) coverage turning skin pixels into GARMENT."""
    c = index_ids(index)
    c[np.isin(c, list(EYE_PART_ID.values()))] = CLASS_ID['eyes']
    c[(c < 0) | (c > max(CLASS_ID.values()))] = CLASS_ID['other']
    if garment is not None:
        c[(c == CLASS_ID['skin']) & (np.asarray(garment) >= garment_min)] = GARMENT
    return c


def to_segmenter_classes(cmap, beard_as='face_skin'):
    """Class ids -> the selfie segmenter's categories (truth for hair extent and segment shares): hair objects -> hair;
    skin, brows, lashes, eyes, mouth (and the beard, by default) -> face skin; garment -> clothes; other -> others.
    The head mesh's neck is face skin here (the segmenter calls it body skin; e3_obs counts both as skin)."""
    out = np.zeros(cmap.shape, np.uint8)
    out[cmap == CLASS_ID['hair']] = SEG['hair']
    for k in ('skin', 'brows', 'lashes', 'eyes', 'mouth'):
        out[cmap == CLASS_ID[k]] = SEG['face_skin']
    out[cmap == CLASS_ID['beard']] = SEG[beard_as]
    out[cmap == GARMENT] = SEG['clothes']
    out[cmap == CLASS_ID['other']] = SEG['others']
    return out


def close_hair(seg, px):
    """Morphological closing of the hair class (px radius): strand-level index pixels -> a silhouette comparable with
    the segmenter's blob. Pre-registered radius for E10: 0.01 u (u = face width at the temple row), at least 1 px."""
    import cv2
    r = max(1, int(round(px)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    h = cv2.morphologyEx((seg == SEG['hair']).astype(np.uint8), cv2.MORPH_CLOSE, k) > 0
    out = seg.copy()
    out[h & (seg != SEG['clothes'])] = SEG['hair']
    return out


def resize_nearest(a, shape):
    """A pass resized to an output image's (H, W) (postfx scales the whole frame; no crop)."""
    import cv2
    H, W = shape[:2]
    if a.shape[:2] == (H, W):
        return a
    return cv2.resize(a, (W, H), interpolation=cv2.INTER_NEAREST)


def self_test():
    names = [('MHHair_scalp', 'CURVES'), ('MHHair_fly', 'CURVES'), ('MHHair_baby', 'CURVES'), ('MHHair_part', 'CURVES'),
             ('MHHair_brows', 'CURVES'), ('MHBeard', 'CURVES'), ('head_lod0_mesh', 'MESH'),
             ('eyelashes_lod0_mesh', 'MESH'), ('eyeLeft_lod0_mesh', 'MESH'), ('eyeRight_lod0_mesh', 'MESH'),
             ('eyeshell_lod0_mesh', 'MESH'), ('eyeEdge_lod0_mesh', 'MESH'), ('cartilage_lod0_mesh', 'MESH'),
             ('teeth_lod0_mesh', 'MESH'), ('saliva_lod0_mesh', 'MESH'), ('__mh_env_light_key', 'LIGHT'),
             ('Camera', 'CAMERA'), ('mystery_prop', 'MESH')]
    want = ['hair'] * 4 + ['brows', 'beard', 'skin', 'lashes'] + ['eyes'] * 5 + ['mouth', 'mouth', None, None, 'other']
    got = [classify(n, t) for n, t in names]
    assert got == want, list(zip(names, got, want))
    tab = table(names)
    pi = {n: tab[n][1] for n in ('eyeLeft_lod0_mesh', 'eyeRight_lod0_mesh', 'eyeshell_lod0_mesh', 'eyeEdge_lod0_mesh',
                                 'cartilage_lod0_mesh', 'head_lod0_mesh', 'eyelashes_lod0_mesh')}
    assert list(pi.values()) == [16, 17, 18, 19, 20, 1, 4], pi
    assert eye_part('head_cornea_L') == 'cornea' and eye_part('eye_l_mesh') == 'eye_other'
    idx = np.array([[0, 1, 2], [3, 1, 8]], np.float32)
    g = np.array([[0, 0.9, 0], [0, 0.1, 0]], np.float32)
    cm = class_map(idx, g)
    assert cm.tolist() == [[0, GARMENT, 2], [3, 1, 8]], cm
    seg = to_segmenter_classes(cm)
    assert seg.tolist() == [[0, 4, 1], [3, 3, 5]], seg
    e = np.array([[16, 17, 18], [19, 6, 30]], np.float32)
    assert class_map(e).tolist() == [[6, 6, 6], [6, 6, 8]], class_map(e)
    eb = eyeballs(e)
    assert eb['eyeLeft'].tolist() == [[True, False, False], [False, False, False]]
    assert eb['eyeRight'].sum() == 1
    return True
