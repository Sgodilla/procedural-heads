"""fit_prior_v21: the pooled prior of face.fit_measured on a v2.1 start (placed edits change 1; review NOTE-5 and the
coordinator's ruling of 13 Nov: the fit's prior comes from the 1,199 v2.1 faces, built and pinned like the start
table). chargen scene_server, WP1, 13 Nov 2026. numpy; reads the real library, writes only --out.

    cd procedural-heads && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 19 \
        ~/venvs/chargen-model/bin/python -I -B scene_server/fit_prior_v21.py build --out DIR
    ... fit_prior_v21.py check --prior DIR/fit_prior_v21.json        (rebuild in memory; compare everything)
    ... fit_prior_v21.py sidecar --prior DIR/fit_prior_v21.json --out DIR2   (check, then write the code sidecar)

What it is. serverlib/fit_measured.FaceFit's prior is N(mu = the start's z, S), S = the covariance of the
z = (W - Wm) @ B of all faces of E2's pool cache (the 1,200 v1 L2 faces, L2_0865 in), shrunk as
0.95 S + 0.05 mean(diag S) I. A v2.1 start is the pool mean of the 1,199 v2.1 faces (L2_0865 held back), so its fit
takes S from those faces: the same faces, in id order, that start_table_v21.load_faces admits (manifest a166b163, sha
of every state), W = their verified patch_weights (FaceAuthority.library_weights), z in FaceFit's own coordinates
(Fitter.Wm, the frozen WeightSpace basis B, whose sha256 is recorded). The file holds the RAW covariance ('<f8'
[405, 405], np.save: equal bytes on a rebuild) and the shrinkage rule; PlacedFit shrinks it as FaceFit shrinks its own.
The 'pool' row records n, the ids' sha256 (equal to the start table's one pool: facelib checks it), the z mean and
the W mean digest. compare_v1 records how far it is from FaceFit's v1 prior (information only). facelib pins this
file's sha256. The code rows are not in the file (the revised ruling (a) of 13 Nov): `sidecar` re-checks the content
and writes them to the pinned sidecar fit_prior_v21.code.json (start_table_v21's format code_sidecar/1), so the prior's
own sha256 changes only with its content.
"""
import argparse
import hashlib
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import backend as B  # noqa: E402  (the pinned authority build; numpy after the BLAS variables)
import numpy as np  # noqa: E402

import digest as DG  # noqa: E402
import facelib as FL  # noqa: E402
import start_table_v21 as ST  # noqa: E402

LIBRARY = 'identity_v21'
NAME = 'fit_prior_v21.json'
COV = 'fit_prior_v21_cov.npy'
CODE_NAME = 'fit_prior_v21.code.json'
FORMAT = 'fit_prior_v21/2'
RULE = 'v21_pooled_z_cov'
SHRINK = {'keep': 0.95, 'diag_mean': 0.05}
CODE = ('scene_server/fit_prior_v21.py', 'scene_server/start_table_v21.py', 'design/primitives/e2_face/e2lib.py',
        'design/primitives/e2_face/e2_inverse.py', 'design/primitives/serverlib/fit_measured.py',
        'design/primitives/serverlib/basis_guard.py', 'mh_trial/scale/identity_spec_v2.py',
        'mh_trial/scale/identity_spec_v21.py')


class FitPriorError(RuntimeError):
    pass


def ids_sha256(ids):
    return ST.ids_sha256(ids)


def cov_bytes(C):
    b = io.BytesIO()
    np.save(b, np.ascontiguousarray(C, '<f8'), allow_pickle=False)
    return b.getvalue()


def dumps(doc):
    return json.dumps(doc, sort_keys=True, indent=1) + '\n'


def build():
    """(the document, the covariance bytes). Raises FitPriorError on an input it refuses."""
    pins = B.pin_problems()
    if pins:
        raise FitPriorError('not the pinned authority build: ' + '; '.join(pins))
    fa = B.FaceAuthority()
    fa.model                                           # e2lib, e2_inverse and serverlib on sys.path
    import basis_guard
    import fit_measured as FMx
    ff = FMx.FaceFit()                                 # FaceFit's own Fitter (Wm, B) and its v1 prior
    Fi = ff.Fi
    lib = fa.libs.library(LIBRARY)
    faces = ST.load_faces(fa, lib)
    if len(faces) != ST.N_FACES:
        raise FitPriorError(f'{len(faces)} faces, not {ST.N_FACES}')
    B_ = np.asarray(Fi.WS.B, np.float64)
    W = np.stack([f['W'] for f in faces])
    Z = (W - Fi.Wm[None]).reshape(len(faces), -1) @ B_                     # FaceFit's form, the v2.1 faces
    S = np.cov(Z.T)
    if not np.isfinite(S).all() or S.shape != (B_.shape[1],) * 2:
        raise FitPriorError(f'the covariance is not a finite {B_.shape[1]}-square matrix')
    S1 = ff.S_prior                                                        # v1: already shrunk
    S21 = SHRINK['keep'] * S + SHRINK['diag_mean'] * np.mean(np.diag(S)) * np.eye(len(S))
    ev = np.linalg.eigvalsh(S21)
    pool = {'n': len(faces), 'ids_sha256': ids_sha256([f['id'] for f in faces]),
            'W_mean_digest': DG.array_digest(W.mean(0)), 'z_mean': [float(x) for x in Z.mean(0)],
            'shrunk_eig_min': float(ev[0]), 'shrunk_eig_max': float(ev[-1]),
            'compare_v1': {'n_v1': int(len(Fi.W)),
                           'shrunk_max_abs_diff': float(np.abs(S21 - S1).max()),
                           'shrunk_max_abs_v1': float(np.abs(S1).max()),
                           'shrunk_frobenius_rel': float(np.linalg.norm(S21 - S1) / np.linalg.norm(S1))}}
    C = S
    cb = cov_bytes(C)
    spec = FL.LIBRARIES[LIBRARY]
    doc = {
        'what': 'face.fit_measured prior of a v2.1 start: the pooled z covariance of the 1,199 v2.1 faces '
                '(placed edits change 1; review NOTE-5)',
        'format': FORMAT, 'library': LIBRARY, 'rule': RULE, 'shrink': dict(SHRINK),
        'faces': {'n': len(faces), 'ids_sha256': ids_sha256([f['id'] for f in faces]),
                  'held_back_absent': list(ST.HELD_OUT), 'rule': 'start_table_v21.load_faces'},
        'pool': pool,
        'cov': {'file': COV, 'sha256': hashlib.sha256(cb).hexdigest(), 'shape': list(C.shape), 'dtype': '<f8',
                'raw': 'np.cov(Z.T), unshrunk'},
        'z_space': {'centre_Wm_digest': DG.array_digest(np.asarray(Fi.Wm, np.float64)),
                    'basis_file_sha256': FL.file_sha256(basis_guard.FROZEN_NPY), 'basis_shape': list(B_.shape)},
        'inputs': {'manifest': ST.MANIFEST[1], 'held_back': spec['held_back'][1],
                   'start_table': spec['start']['table'][1]},
    }
    return doc, cb


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--out', required=True)
    c = sub.add_parser('check')
    c.add_argument('--prior', required=True)
    sc = sub.add_parser('sidecar')
    sc.add_argument('--prior', required=True)
    sc.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    if a.cmd == 'build':
        os.makedirs(a.out, exist_ok=True)
        pj, pc = os.path.join(a.out, NAME), os.path.join(a.out, COV)
        if os.path.exists(pj) or os.path.exists(pc):
            raise SystemExit(f'{a.out} already holds a prior: never overwritten')
        doc, cb = build()
        ST.write_new(pc, cb)
        ST.write_new(pj, dumps(doc).encode())
        print(json.dumps({'prior': pj, 'sha256': FL.file_sha256(pj), 'cov_sha256': doc['cov']['sha256'],
                          'n': doc['pool']['n'], 'compare_v1': doc['pool']['compare_v1']}, indent=1))
        return 0
    with open(a.prior, 'rb') as f:
        raw = f.read()
    old = json.loads(raw)
    with open(os.path.join(os.path.dirname(a.prior), old['cov']['file']), 'rb') as f:
        ob = f.read()
    new, nb = build()
    differ = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
    rows = ST.code_rows(ROOT, CODE)
    scp = ST.pinned_sidecar(os.path.dirname(a.prior), 'fit_prior', CODE_NAME)
    prev = {}
    if os.path.isfile(scp):
        with open(scp) as f:
            prev = json.load(f).get('code', {})
    rep = {'prior': a.prior, 'prior_sha256': hashlib.sha256(raw).hexdigest(),
           'same_except_code': not differ and ob == nb, 'differ': differ, 'cov_bytes_equal': ob == nb,
           'code_changed_vs_sidecar': sorted(k for k in set(prev) | set(rows) if prev.get(k) != rows.get(k)),
           'sidecar_present': bool(prev)}
    print(json.dumps(rep, indent=1))
    if not rep['same_except_code']:
        return 1
    if a.cmd == 'sidecar':
        ST.empty_out(a.out)
        os.makedirs(a.out, exist_ok=True)
        q = os.path.join(a.out, CODE_NAME)
        ST.write_new(q, dumps(ST.sidecar_doc(NAME, rep['prior_sha256'], 'scene_server/fit_prior_v21.py', rows,
                                             {'same_except_code': True, 'differ': [],
                                              'cov_bytes_equal': True})).encode())
        h = FL.file_sha256(q)
        print(json.dumps({'sidecar': q, 'sha256': h, 'copy_in_as': ST.sha_name(CODE_NAME, h)}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
