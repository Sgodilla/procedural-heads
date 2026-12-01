"""P25 fix round (review MUST 2, ruled 17 Nov 02:2x): e's ONE fixed face mask.

e (runner/reward.METRIC) is the p95 over one face vertex set that is the same for every target and every candidate:
e2lib.head_regions' 'face' mask computed ONCE on the start slot's face (r3a_faces.POOL_MEAN_FACE at its pinned state
sha256, T_START_POOL_SHA), and pinned by the sha256 of its sorted vertex index list (index_sha256: the list as
compact JSON, ASCII). The S2 pin (amendment 2026-11-18c): the start slot is start_of r3a_faces.START_PERSON,
so the set was recomputed on it, with a new sha256 and so a new METRIC name; before it, the set of T-START's v1
pooled mean (a2a081f8..., state 68d772d3...). head_regions is NOT index-based: it thresholds each face's own
geometry (eye centres, IOD), so two faces give two sets; that is why the set is computed once and pinned, never on a
target's or a candidate's rest.

The pinned set is one file, {version, source, n_head, ranges}: the sorted indices as [first, last] runs (inclusive).
It is MetaHuman-derived (fix round M1), so it lives on D: only, never on ext4 or in git: mask_path() is
MASK_ENV when set (a box's staged copy, from m1_box_v2's 'authority' part), else MASK_DEFAULT on D: (the same names
as runner/reward's E_MASK_ENV and E_MASK_DEFAULT; a test pins them equal). runner/reward.face_mask reads it, expands
the runs, checks the index list's sha256 against reward.E_MASK_SHA256 and the head size, and serves the boolean mask;
the METRIC name carries that sha256, so an oracle gain made with any other mask is refused (r2/oracle_score.foreign).
Only the sha256 is in git.

compute() runs in a scene-style process (scene_server's backend importable): the start slot's state from the
pinned inputs (r3a_faces.start_state: since the S2 pin, the start person redrawn; its sha256 must be T_START_POOL_SHA),
registered in an R3aFaceAuthority (screening), loaded, evaluated, rest64 (placement included), then
head_regions(rest)['face']. Label-free: main()
runs under an audit hook that refuses any open of a label file. Prints counts and the sha256 only.

M2: every file this tool writes is MetaHuman-derived, so it writes on D: only. --tmp (required) is the
folder for the pooled-mean state file (a temporary folder is made inside it and removed); --write's path too. Each
must have its real path under /data/ on D:'s device (d_problem: /data a mount point, the nearest existing folder
on its st_dev, not the laptop disk's); there is no fallback when D: is absent. --write never overwrites a file.

    cd procedural-heads && OPENBLAS_NUM_THREADS=1 nice -n 19 ~/venvs/chargen-model/bin/python -I -B \
        runner/r3a_e_mask.py --tmp <a D: folder> --check     # recompute and compare with mask_path() (exit 0 on equal)
    ... runner/r3a_e_mask.py --tmp <a D: folder> --write PATH    # write a mask file on D: (a new pin is ruled)
"""
import hashlib
import json
import os
import sys

VERSION = 'r3a_e_face_mask_v1'
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MASK_ENV = 'CHARGEN_R3A_E_MASK'                       # = runner/reward.E_MASK_ENV
MASK_DEFAULT = '/data/chargen_data/metahuman/r3a_e_mask/r3a_e_face_mask.json'    # = reward.E_MASK_DEFAULT (D: only)
D_MOUNT = '/data'
SOURCE = {'function': 'e2lib.head_regions(rest64)["face"]', 'face': 'r3a_pool_mean', 'library': 'identity_v21',
          'face_state_sha256': 'bb90cafac794264d7c35796778057cc8468d6de6b3e351b43b34773272893e07'}   # S2 pin, 18 Nov
LABEL_KINDS = ('presets_meta', 'u9_labels', '/identities/PR', 'pool_cache', 'quarantine')


def mask_path():
    """The mask file's path: MASK_ENV when set, else MASK_DEFAULT (read at call time)."""
    return os.environ.get(MASK_ENV) or MASK_DEFAULT


def d_problem(path):
    """None when path's real path lies strictly under D_MOUNT, D_MOUNT is a mount point and the nearest existing
    folder of the path is on D_MOUNT's device (not the root file system's); else why not. M2: this tool's files are
    MetaHuman-derived and are written on D: only, with no fallback."""
    if not isinstance(path, str) or not path:
        return 'no path'
    rp = os.path.realpath(path)
    if not rp.startswith(D_MOUNT + os.sep):
        return f'{path} is not under {D_MOUNT}/ (MetaHuman-derived files are written on D: only)'
    if not os.path.ismount(D_MOUNT):
        return f'D: is not mounted at {D_MOUNT} (no fallback)'
    near = rp
    while not os.path.exists(near):
        near = os.path.dirname(near)
    dev = os.stat(D_MOUNT).st_dev
    if os.stat(near).st_dev != dev or dev == os.stat('/').st_dev:
        return f'{path} is not on D:\'s device'
    return None


def index_sha256(idx):
    """sha256 of a sorted vertex index list: compact JSON (no spaces), ASCII."""
    idx = [int(i) for i in idx]
    if idx != sorted(set(idx)):
        raise ValueError('index_sha256: the indices are sorted and distinct')
    return hashlib.sha256(json.dumps(idx, separators=(',', ':')).encode('ascii')).hexdigest()


def runs_of(idx):
    """Sorted distinct indices -> [[first, last], ...] (inclusive runs)."""
    out = []
    for i in idx:
        i = int(i)
        if out and i == out[-1][1] + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return out


def expand(runs):
    """[[first, last], ...] -> the index list; ValueError unless the runs are ints, ascending and apart."""
    out, last = [], -2
    for r in runs:
        if not (isinstance(r, list) and len(r) == 2 and all(isinstance(x, int) and not isinstance(x, bool)
                                                            for x in r) and last + 1 < r[0] <= r[1]):
            raise ValueError('expand: runs are [first, last] ints, ascending, apart')
        out.extend(range(r[0], r[1] + 1))
        last = r[1]
    return out


def mask_doc(idx, n_head):
    return {'version': VERSION, 'source': dict(SOURCE), 'n_head': int(n_head), 'ranges': runs_of(idx)}


def doc_bytes(doc):
    return (json.dumps(doc, sort_keys=True, separators=(',', ':')) + '\n').encode('ascii')


def read(path=None):
    """(index list, n_head) of a mask file (path, else mask_path()); ValueError on a malformed one."""
    with open(path or mask_path(), 'rb') as f:
        doc = json.loads(f.read())
    if not isinstance(doc, dict) or set(doc) != {'version', 'source', 'n_head', 'ranges'} or \
            doc['version'] != VERSION or doc['source'] != SOURCE or not isinstance(doc['n_head'], int):
        raise ValueError('the e face mask file is not a ' + VERSION + ' file')
    idx = expand(doc['ranges'])
    if not idx or idx[-1] >= doc['n_head']:
        raise ValueError('the e face mask is empty or outside the head')
    return idx, doc['n_head']


def _scene_imports():
    for p in (ROOT, os.path.join(ROOT, 'scene_server')):
        if p not in sys.path:
            sys.path.insert(0, p)
    import backend as B                       # noqa: F401  (sets e2lib's paths)
    import runner.r3a_faces as F
    import e2lib as E2
    return B, F, E2


def face_set(F, E2, a, face_id, sha):
    """head_regions' face set (sorted indices, n_head) of a registered face of authority a."""
    import numpy as np
    a.load(F.LIBRARY_NAME, face_id)
    ev = a.evaluate({'load': {'library': F.LIBRARY_NAME, 'id': face_id, 'sha256': sha}, 'start': None, 'fit': None,
                     'mix': {}, 'sum': {}})
    rest = np.asarray(a.rest64(ev), np.float64)
    m = E2.head_regions(rest)[0]['face']
    return [int(i) for i in np.flatnonzero(m)], int(m.shape[0])


def compute(tmp, others=()):
    """(index list, n_head) on the pooled mean, plus {face_id: index list} of other registered faces (others:
    {face_id: (path, sha256)}, for the check that the set depends on the face). tmp: a folder for the state file."""
    B, F, E2 = _scene_imports()
    inputs = F.Inputs()
    pool = F.start_state(F.PoolSampler(inputs, F.SharedMeshGuard(inputs)))     # S2: the start slot's state
    data = F.canonical_bytes(pool)
    sha = hashlib.sha256(data).hexdigest()
    if sha != F.T_START_POOL_SHA or sha != SOURCE['face_state_sha256']:
        raise RuntimeError(f'the start state is {sha[:16]}, not T-START\'s and SOURCE\'s ({F.T_START_POOL_SHA[:16]}, '
                           f'{SOURCE["face_state_sha256"][:16]})')
    pp = os.path.join(tmp, 'pool_mean_state.json')
    with open(pp, 'wb') as f:
        f.write(data)
    faces = {F.POOL_MEAN_FACE: {'path': pp, 'sha256': sha}}
    faces.update({k: {'path': p, 'sha256': s} for k, (p, s) in dict(others).items()})
    a = F.authority_class()(faces, screening=True)
    idx, n = face_set(F, E2, a, F.POOL_MEAN_FACE, sha)
    oth = {k: face_set(F, E2, a, k, s)[0] for k, (p, s) in dict(others).items()}
    return idx, n, oth


def _hook(e, args):
    if e == 'open' and isinstance(args[0], (str, bytes)):
        p = os.fsdecode(args[0])
        if any(k in p for k in LABEL_KINDS) or ('/identities/' in p and p.endswith('state.json')):
            raise PermissionError('blocked label open')


def main(argv=None):
    import argparse
    import tempfile
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--check', action='store_true')
    g.add_argument('--write')
    ap.add_argument('--tmp', required=True, help='a folder on D: for the pooled-mean state file (M2)')
    ap.add_argument('--other', action='append', default=[], help='face_id=path=sha256 (a registered draw face)')
    a = ap.parse_args(argv)
    for what, p in (('--tmp', a.tmp), ('--write', a.write)):
        why = None if p is None and what == '--write' else d_problem(p)
        if why:
            raise SystemExit(f'r3a_e_mask: {what}: {why}')
    if not os.path.isdir(a.tmp):
        raise SystemExit('r3a_e_mask: --tmp is an existing folder')
    if a.write and os.path.lexists(a.write):
        raise SystemExit('r3a_e_mask: --write never overwrites a file')
    others = {}
    for o in a.other:
        fid, path, sha = o.split('=', 2)
        others[fid] = (path, sha)
    sys.addaudithook(_hook)
    with tempfile.TemporaryDirectory(prefix='p25_emask_', dir=a.tmp) as tmp:
        if d_problem(tmp):                       # the folder made inside --tmp: on D: too (checked, not assumed)
            raise SystemExit('r3a_e_mask: the temporary folder is not on D:')
        idx, n, oth = compute(tmp, others)
    out = {'n_head': n, 'n_face': len(idx), 'sha256': index_sha256(idx),
           'others': {k: {'n_face': len(v), 'n_differ': len(set(v) ^ set(idx))} for k, v in oth.items()}}
    if a.write:
        with open(a.write, 'xb') as f:
            f.write(doc_bytes(mask_doc(idx, n)))
        if d_problem(a.write):
            raise SystemExit('r3a_e_mask: the written file is not on D:')
        out['written'] = True
    else:
        pidx, pn = read()
        out['equal_to_file'] = (pidx == idx and pn == n)
    print(json.dumps(out, sort_keys=True))
    return 0 if (a.write or out['equal_to_file']) else 1


if __name__ == '__main__':
    sys.exit(main())
