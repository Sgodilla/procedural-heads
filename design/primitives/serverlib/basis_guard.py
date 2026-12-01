"""The frozen face-weight basis B: one loader check for every reader (SPEC v3.1 S67; the harness agent's final report,
11 Nov 2026). Claude-written tooling code.

B is frozen/e2_zero_sum_basis_28.npy (28 x 27, '<f8', C order; frozen/make_frozen_basis.py). It must never be rebuilt
by SVD at run time: its 27 equal singular values let LAPACK return any rotation, and it does on other BLAS kernels (v3
G1). So every reader loads the frozen file and REFUSES it on any mismatch:
  - the file's sha256 (FILE_SHA256),
  - the sha256 of its raw little-endian float64 bytes (RAW_SHA256; needs numpy) and its shape,
  - the metadata file frozen/e2_zero_sum_basis_28.json, which must carry the same two values (an edit of the metadata
    alone is refused too).
The two hashes are pinned here as constants, not read from the metadata, so a changed file cannot vouch for itself.
e2_face/e2lib.zero_sum_basis pins the raw hash on its own (FROZEN_BASIS_SHA256); check() also refuses if the two pins
disagree. Readers: serverlib/fit_measured.py (FaceFit, the S7 dispatch) and api_build.py call check(); e2lib checks on
its own; the e2_face/ and e9_observe/ scripts and two review check scripts read B through e2lib.

    python -I -B serverlib/basis_guard.py      # self-test: the real file passes; a copy with one changed byte (data or
                                               # header) and a changed metadata hash are refused
"""
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PRIM = os.path.dirname(HERE)
FROZEN_NPY = os.path.join(PRIM, 'frozen', 'e2_zero_sum_basis_28.npy')
FROZEN_META = os.path.join(PRIM, 'frozen', 'e2_zero_sum_basis_28.json')
RAW_SHA256 = '06db618e9b5ef9dfdb80aef795651956b021e21bca8827c79602b90db660e167'    # raw '<f8' C-order bytes
FILE_SHA256 = 'ef45274353274ce6b661577bbaac67e4e05c3f5768fc52e4ebdcc53953f143d8'   # the .npy file
SHAPE = (28, 27)


class BasisMismatch(RuntimeError):
    pass


def check(path=FROZEN_NPY, meta=FROZEN_META, need_numpy=False):
    """Load and check B. Returns the array (numpy) or None (no numpy and need_numpy False: the file hash still binds
    it). Raises BasisMismatch on any mismatch."""
    try:
        with open(path, 'rb') as f:
            data = f.read()
    except OSError as e:
        raise BasisMismatch(f'frozen basis {path}: cannot read ({e})') from None
    h = hashlib.sha256(data).hexdigest()
    if h != FILE_SHA256:
        raise BasisMismatch(f'frozen basis {path}: file sha256 {h[:16]} is not the pinned {FILE_SHA256[:16]}')
    try:
        with open(meta, encoding='utf-8') as f:
            m = json.load(f)
    except (OSError, ValueError) as e:
        raise BasisMismatch(f'frozen basis metadata {meta}: cannot read ({e})') from None
    if m.get('sha256_raw_le_f64') != RAW_SHA256 or m.get('sha256_npy_file') != FILE_SHA256:
        raise BasisMismatch(f'frozen basis metadata {meta}: its hashes are not the pinned ones')
    try:
        import numpy as np
    except ImportError:
        if need_numpy:
            raise BasisMismatch('frozen basis: numpy is needed to load B') from None
        return None
    import io
    b = np.load(io.BytesIO(data), allow_pickle=False)
    r = hashlib.sha256(np.ascontiguousarray(b, dtype='<f8').tobytes()).hexdigest()
    if b.shape != SHAPE or r != RAW_SHA256:
        raise BasisMismatch(f'frozen basis {path}: shape {b.shape} or raw sha256 {r[:16]} does not match')
    import sys
    e2 = sys.modules.get('e2lib')            # the second pin, in e2lib (when loaded), must agree with this one
    if e2 is not None and getattr(e2, 'FROZEN_BASIS_SHA256', RAW_SHA256) != RAW_SHA256:
        raise BasisMismatch('frozen basis: e2lib pins another raw sha256')
    return b


if __name__ == '__main__':
    import shutil
    import tempfile
    bad = 0

    def expect(label, fn, refused):
        global bad
        try:
            fn()
            got = False
        except BasisMismatch as e:
            got, label = True, f'{label} ({str(e)[:70]})'
        bad += got != refused
        print('OK ' if got == refused else 'BAD', 'refused' if got else 'accepted', '|', label)

    import sys
    sys.path.insert(0, os.path.join(PRIM, 'e2_face'))
    import e2lib                                          # noqa: E402  (its own pin must agree with this file's)
    print('e2lib pins the same raw sha256:', e2lib.FROZEN_BASIS_SHA256 == RAW_SHA256,
          '| same file:', os.path.realpath(e2lib.FROZEN_BASIS) == os.path.realpath(FROZEN_NPY))
    bad += not (e2lib.FROZEN_BASIS_SHA256 == RAW_SHA256 and
                os.path.realpath(e2lib.FROZEN_BASIS) == os.path.realpath(FROZEN_NPY))
    expect('the frozen file', lambda: check(need_numpy=True), False)
    d = tempfile.mkdtemp(prefix='basis-guard-')
    raw = open(FROZEN_NPY, 'rb').read()
    for name, pos in (('one data byte changed', len(raw) - 3), ('one header byte changed', 20)):
        p = os.path.join(d, name.replace(' ', '_') + '.npy')
        b2 = bytearray(raw)
        b2[pos] ^= 0x01
        open(p, 'wb').write(bytes(b2))
        expect(name, lambda p=p: check(p, need_numpy=True), True)
    mp = os.path.join(d, 'meta.json')
    m = json.load(open(FROZEN_META))
    m['sha256_raw_le_f64'] = '0' * 64
    json.dump(m, open(mp, 'w'))
    expect('metadata hash changed', lambda: check(FROZEN_NPY, mp), True)
    e2lib.FROZEN_BASIS = os.path.join(d, 'one_data_byte_changed.npy')    # e2lib's own loader on the changed copy
    try:
        e2lib.zero_sum_basis(28)
        print('BAD accepted | e2lib.zero_sum_basis on the changed copy')
        bad += 1
    except RuntimeError as e:
        print('OK  refused | e2lib.zero_sum_basis on the changed copy', f'({str(e)[:60]})')
    shutil.rmtree(d, ignore_errors=True)
    print('basis guard self-test:', 'PASS' if not bad else f'FAIL ({bad})')
    raise SystemExit(1 if bad else 0)
