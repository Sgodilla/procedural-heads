"""Q14 rule (a) check for the lash root pairs (PREREG P16 draft 2, section 5 L-g). chargen P16; numpy only, no Blender.

  python3 -I scene_server/tests/p16_rule_a_check.py --out <json> [--dev <rest.npz> ...]

mh01 (the reference head; /data/chargen_data/metahuman/work/mh01/head_dump.npz) fixes the convention and gives the lash
topology and UV (the same for every MetaHuman head). Each --dev file is a dev-pair rest: an npz with float arrays 'head'
(24049, 3) and 'eyelashes' (2144, 3) in the import frame. Only numbers are written (no MetaHuman array leaves D:).
Exit 0 = rule (a) passes on every given face, 4 = it fails (rule (c) then applies), 2 = setup error.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402

from scene_server.hairlib import lashroots as LR  # noqa: E402

MH01 = '/data/chargen_data/metahuman/work/mh01/head_dump.npz'
LASH = 'eyelashes_lod0_mesh'
HEAD = 'head_lod0_mesh'
COUNTS = {HEAD: 24049, LASH: 2144}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--dev', nargs='*', default=[])
    a = ap.parse_args()
    try:
        z = np.load(MH01)
        lash_V, head_V = z[f'{LASH}__V'].astype(np.float64), z[f'{HEAD}__V'].astype(np.float64)
        if len(lash_V) != COUNTS[LASH] or len(head_V) != COUNTS[HEAD]:
            raise ValueError('mh01 vertex counts differ from the MetaHuman LOD0 counts')
        vi, ls, lt, uv = (z[f'{LASH}__{k}'] for k in ('vi', 'ls', 'lt', 'uv_DiffuseUV'))
        faces = [('mh01', lash_V, head_V)]
        for p in a.dev:
            d = np.load(p)
            h, l_ = d['head'].astype(np.float64), d['eyelashes'].astype(np.float64)
            if len(h) != COUNTS[HEAD] or len(l_) != COUNTS[LASH]:
                raise ValueError(f'{p}: vertex counts differ')
            faces.append((os.path.basename(p), l_, h))
    except (OSError, KeyError, ValueError) as e:
        print(f'setup error: {type(e).__name__}: {e}')
        return 2
    n, card = LR.card_ids(len(lash_V), LR.face_edges(vi, ls, lt))
    uvv, ok = LR.vertex_uv(len(lash_V), vi, uv)
    rep, pairs = LR.check_rule_a(card, uvv, ok, faces)
    rep['faces'] = [f[0] for f in faces]
    rep['dev_pair_complete'] = len(faces) == 3
    rep['card_sizes'] = {int(k): int(v) for k, v in zip(*np.unique(np.bincount(card), return_counts=True))}
    pc = LR.nearest_root_pairs(lash_V, head_V, card)
    m = pairs[:, 0] >= 0
    rep['same_pair_as_rule_c_on_mh01'] = int((np.sort(pairs[m], 1) == np.sort(pc[m], 1)).all(1).sum())
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w') as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep))
    return 0 if rep['pass'] else 4


if __name__ == '__main__':
    sys.exit(main())
