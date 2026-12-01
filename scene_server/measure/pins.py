"""WP3's frozen measure files, pinned by sha256. Standard library only.

The ten files under scene_server/measure/ at commit 5b13647 (E10's frozen code) are imported read-only and never
edited. A needed change is a reviewed fork of one function in a NEW file. problems() lists every file that is missing
or differs from its pin; the measure service refuses to start on any problem, and the authority's self-test lists them
(fail closed). The data files the frozen code reads through its own FROZEN table (two MediaPipe models and look_v1)
keep their frozen sha256 constants: model_problems() checks that the table still holds them, also after the service
points their paths at another asset root (service.py --assets).

  problems(root=None)       [] or ['<relpath>: missing' | '<relpath>: sha256 <12 hex> is not the pinned <12 hex>']
  model_problems(frozen)    the same for measure.FROZEN's three pinned data files (sha constants, not file contents)
  asset_problems(frozen)    each pinned data file exists at its path and hashes to its pin
"""
import hashlib
import os

FROZEN_COMMIT = '5b13647'
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))           # the repository root (scene_server/measure/ -> ../..)

# relative path (from the repository root) -> sha256 of the file at 5b13647 (git show 5b13647:<path> | sha256sum)
FROZEN_FILES = {
    'scene_server/measure/__init__.py': '62bdb522375849a7b816168b0dd232d6c44557f52f0c9d605d8d1b597e81fb36',
    'scene_server/measure/colour.py': '9b64fc0147accda8bccd3443f0417ff0a70ab1d32f363235e2b74fceedbd1212',
    'scene_server/measure/data/shape_calibration_v1.json':
        'b4847ae95f3591353852686c56b73ad6ab8ff2f21a8efe6e685c0c8122527b9f',
    'scene_server/measure/data/shape_calibration_v1.json.sha256':
        'ca73584c7b332d2cd6a96562a2c272d6d8be32265b06deb01b395a453d8c7c03',
    'scene_server/measure/hair.py': '50583832563953b99fe1fe1f16bc6f48639c676841d939b51db6bc3e9170a2a2',
    'scene_server/measure/iris.py': '5fd5174d6849ef74b5033e39f8608d840d1f21132ad5d23c5352828b8d56a31b',
    'scene_server/measure/lab.py': '8f09e91a63f8cda92d932873e43a89c6ab736311a6a1eb958db2e033ccb5eb9c',
    'scene_server/measure/mp.py': 'd5fbac0e3f9637b6175b8b462484688ee23617aba76b8ae25926ec3e913a2da0',
    'scene_server/measure/objindex.py': 'b7e6832e778600357cd270097deefb876fa8191a3312c25fe234badee0238f9b',
    'scene_server/measure/shape.py': 'a3b66f6346fb1d18b5380f493d19b77478eb44055b8b843e5f6f1cd92bf17333',
}

# measure.FROZEN's sha256 constants for the data files the frozen code loads by path (assets/, not in git)
FROZEN_MODELS = {
    'face_landmarker': ('face_landmarker.task', '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff'),
    'segmenter': ('selfie_multiclass_256x256.tflite',
                  'c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0'),
    'look_v1': ('look_v1.json', 'a829514dff3d42d2fbf4bafccd2bf6dd81b2fca8335d384aeed93dd179e8c3a2'),
}
# the frozen table's fourth entry: its pin is the .sha256 file next to it, which FROZEN_FILES pins
FROZEN_SELF_PINNED = ('shape_calibration',)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def problems(root=None):
    """Every frozen file that is missing, not a regular file, or not byte-equal to its pin. [] means intact."""
    root = ROOT if root is None else root
    out = []
    for rel, want in sorted(FROZEN_FILES.items()):
        p = os.path.join(root, rel)
        if os.path.islink(p) or not os.path.isfile(p):
            out.append(f'{rel}: missing (or not a regular file)')
            continue
        try:
            got = sha256_file(p)
        except OSError as e:
            out.append(f'{rel}: unreadable ({type(e).__name__})')
            continue
        if got != want:
            out.append(f'{rel}: sha256 {got[:12]} is not the pinned {want[:12]}')
    return out


def model_problems(frozen):
    """measure.FROZEN (name -> (path, sha)) must hold exactly the pinned sha256 constants for the three data files,
    and the self-pinned calibration with sha None (its pin file is in FROZEN_FILES)."""
    out = []
    names = set(FROZEN_MODELS) | set(FROZEN_SELF_PINNED)
    if set(frozen) != names:
        out.append(f'measure.FROZEN names {sorted(frozen)} are not the pinned {sorted(names)}')
    for name, (base, want) in sorted(FROZEN_MODELS.items()):
        ent = frozen.get(name)
        if not (isinstance(ent, tuple) and len(ent) == 2):
            out.append(f'measure.FROZEN[{name!r}]: missing or malformed')
            continue
        path, sha = ent
        if sha != want:
            out.append(f'measure.FROZEN[{name!r}]: sha256 {str(sha)[:12]} is not the pinned {want[:12]}')
        if not isinstance(path, str) or os.path.basename(path) != base:
            out.append(f'measure.FROZEN[{name!r}]: file name {os.path.basename(str(path))!r} is not {base!r}')
    for name in FROZEN_SELF_PINNED:
        ent = frozen.get(name)
        if not (isinstance(ent, tuple) and len(ent) == 2 and ent[1] is None):
            out.append(f'measure.FROZEN[{name!r}]: not the self-pinned entry of 5b13647')
    return out


def asset_problems(frozen):
    """Each of the three pinned data files exists at measure.FROZEN's path and hashes to its pinned sha256."""
    out = model_problems(frozen)
    for name, (base, want) in sorted(FROZEN_MODELS.items()):
        ent = frozen.get(name)
        if not (isinstance(ent, tuple) and len(ent) == 2 and isinstance(ent[0], str)):
            continue
        p = ent[0]
        if not os.path.isfile(p):
            out.append(f'{name}: missing data file {base}')
            continue
        try:
            got = sha256_file(p)
        except OSError as e:
            out.append(f'{name}: unreadable data file {base} ({type(e).__name__})')
            continue
        if got != want:
            out.append(f'{name}: {base} sha256 {got[:12]} is not the pinned {want[:12]}')
    return out
