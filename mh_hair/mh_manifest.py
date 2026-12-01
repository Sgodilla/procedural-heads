"""Local manifests for exported MetaHuman characters. chargen mh_hair, 2026-11-10.

The trial's manifest (mh_trial/ue/mh_generate.py, 'mh_manifest_v1') holds absolute paths of the box that exported the
character (/home/user/mh_out/<id>/...). relocate() rewrites them for a copy of that folder somewhere else (the laptop's
D: drive, or a work folder on the box), keeps only files that exist there, and points head_dna at the DCC export's
head.dna (the same bytes as dna/<id>_Head.dna; checked by sha256 on mh01).

  mfst = mh_manifest.load('/data/chargen_data/metahuman/mh01')        # folder that holds manifest.json and dcc/
"""
import json
import os

SRC_ROOT = '/home/user/mh_out'


def relocate(mfst, root):
    """Manifest dict with every path moved under `root` (the character folder). Missing files are dropped and listed
    in mfst['relocate']['dropped']."""
    cid = mfst.get('id') or os.path.basename(os.path.normpath(root))
    src = f'{SRC_ROOT}/{cid}/'
    root = os.path.abspath(root)
    dropped = []

    def mv(p):
        if not isinstance(p, str):
            return None
        q = os.path.join(root, p[len(src):]) if p.startswith(src) else p
        if os.path.exists(q):
            return q
        dropped.append(p)
        return None

    out = dict(mfst)
    maps = {}
    for k, v in (mfst.get('maps') or {}).items():
        q = mv(v.get('path'))
        if q:
            maps[k] = dict(v, path=q)
    out['maps'] = maps
    out['all_images'] = [q for q in (mv(p) for p in mfst.get('all_images', [])) if q]
    dcc = os.path.join(root, 'dcc', cid)
    hd = os.path.join(dcc, 'head.dna')
    out['head_dna'] = hd if os.path.exists(hd) else mv(mfst.get('head_dna'))
    bd = os.path.join(dcc, 'body.dna')
    out['body_dna'] = bd if os.path.exists(bd) else None
    out['head_fbx'] = mv(mfst.get('head_fbx')) if mfst.get('head_fbx') else None
    out['relocate'] = {'root': root, 'dropped': dropped}
    return out


def load(root):
    """The relocated manifest of the character folder `root`."""
    with open(os.path.join(root, 'manifest.json')) as f:
        mfst = json.load(f)
    if mfst.get('version') != 'mh_manifest_v1':
        raise RuntimeError(f"{root}: not a trial manifest (version {mfst.get('version')!r})")
    return relocate(mfst, root)
