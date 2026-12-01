"""P16 canonical array content (CAC) of a golden .npz (PREREG P16 amendment A2.5, ruled 16 Nov 12:2x): a sha256 over the
arrays themselves, so two golden files holding the same arrays agree whatever their zip timestamps or member order.

For each member, in sorted key order (Python str order of the names, '.npy' stripped), the hash takes
    key (UTF-8) + b'\\0' + dtype.str (ASCII, e.g. '<f4', '|b1', '<i8') + b'\\0'
    + shape as ASCII decimals joined by ',' ('' for a 0-d array) + b'\\0'
    + len(raw) as 8 bytes little-endian + raw
where raw = numpy.ascontiguousarray(a).tobytes() (C order). Arrays load with allow_pickle=False (object arrays refused).

Commands (numbers only; no array is written):
  python -I p16_cac.py dir DIR OUT.json
      every *.npz under DIR -> {relative path: cac}
  python -I p16_cac.py pins GOLD_DIR OUT.json FACE [FACE ...]
      the laptop CAC file of A2.4 (ii): for each face, every array file the step-1 golden JSON
      (GOLD_DIR/golden/<face>.json) records under golden_arrays/<face>/ (the B10 cases and lash.npz). Each file's
      sha256 must equal the recorded one first. Prints the output's sha256 (it goes in the pins file).
      Exit 2 on a missing file, a sha mismatch, a face with no recorded arrays, or a recorded path outside
      golden_arrays/<face>/.
  python -I p16_cac.py check PINS.json PINS_SHA256 BOX_GOLD_DIR OUT.json FACE [FACE ...]
      the box side of A2.4 (ii): the CAC of each box golden file against the pinned laptop CAC; writes
      {face: {file: 'equal' | 'differs' | 'missing'}} and the valid files. Exit 2 if the pins file's sha256
      differs, 0 otherwise (a differing case is a result, not a setup error).
"""
import hashlib
import json
import os
import sys

KIND = 'p16_laptop_cac'


def cac(path):
    import numpy as np
    h = hashlib.sha256()
    with np.load(path, allow_pickle=False) as z:
        for k in sorted(z.files):
            a = z[k]
            raw = np.ascontiguousarray(a).tobytes()
            h.update(k.encode('utf-8') + b'\0' + a.dtype.str.encode('ascii') + b'\0'
                     + ','.join(str(int(n)) for n in a.shape).encode('ascii') + b'\0'
                     + len(raw).to_bytes(8, 'little') + raw)
    return h.hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def recorded_files(doc):
    """Every {'path', 'sha256'} record in a golden JSON (hair cases' arrays_file, lash_arrays_file)."""
    out = []

    def walk(o):
        if isinstance(o, dict):
            if isinstance(o.get('path'), str) and isinstance(o.get('sha256'), str):
                out.append((o['path'], o['sha256']))
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(doc)
    return out


def make_pins(gold_dir, faces, out_path):
    """The laptop CAC file (A2.4 (ii)). Returns (doc, errors); writes out_path only when there is no error."""
    res = {'kind': KIND, 'faces': {}}
    errors = []
    for face in faces:
        gp = os.path.join(gold_dir, 'golden', f'{face}.json')
        if not os.path.isfile(gp):
            errors.append(f'{face}: no golden JSON {gp}')
            continue
        with open(gp) as f:
            recs = recorded_files(json.load(f))
        if not recs:
            errors.append(f'{face}: the golden JSON records no array file')
            continue
        fr = {}
        for path, sha in recs:
            parts = path.replace('\\', '/').split('/')
            if len(parts) < 3 or parts[-3] != 'golden_arrays' or parts[-2] != face or not parts[-1].endswith('.npz'):
                errors.append(f'{face}: recorded path outside golden_arrays/{face}/: {path}')
                continue
            name = parts[-1]
            p = os.path.join(gold_dir, 'golden_arrays', face, name)
            if not os.path.isfile(p):
                errors.append(f'{face}/{name}: missing')
                continue
            if file_sha256(p) != sha:
                errors.append(f'{face}/{name}: file sha256 differs from the golden JSON record')
                continue
            if name in fr:
                errors.append(f'{face}/{name}: recorded twice')
                continue
            fr[name] = cac(p)
        res['faces'][face] = dict(sorted(fr.items()))
    res['counts'] = {f: len(v) for f, v in res['faces'].items()}
    if not errors:
        with open(out_path, 'w') as f:
            json.dump(res, f, indent=1, sort_keys=True)
    return res, errors


def check(pins_path, pins_sha, box_gold_dir, faces, out_path):
    """Box side of A2.4 (ii). Returns (doc, setup_error or None)."""
    if file_sha256(pins_path) != pins_sha:
        return None, f'pins file {pins_path}: sha256 differs from the pinned value'
    with open(pins_path) as f:
        pins = json.load(f)
    if pins.get('kind') != KIND:
        return None, f'pins file {pins_path}: not a {KIND} file'
    res = {'faces': {}, 'valid': {}}
    for face in faces:
        want = pins['faces'].get(face)
        if want is None:
            return None, f'{face}: not in the pins file'
        r = {}
        for name, c in sorted(want.items()):
            p = os.path.join(box_gold_dir, 'golden_arrays', face, name)
            r[name] = 'missing' if not os.path.isfile(p) else ('equal' if cac(p) == c else 'differs')
        res['faces'][face] = r
        res['valid'][face] = sorted(n for n, v in r.items() if v == 'equal')
    with open(out_path, 'w') as f:
        json.dump(res, f, indent=1, sort_keys=True)
    return res, None


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    cmd, rest = argv[0], argv[1:]
    if cmd == 'dir' and len(rest) == 2:
        top, out = rest
        res = {}
        for r, _ds, fs in os.walk(top):
            for fn in sorted(fs):
                if fn.endswith('.npz'):
                    p = os.path.join(r, fn)
                    res[os.path.relpath(p, top)] = cac(p)
        with open(out, 'w') as f:
            json.dump(dict(sorted(res.items())), f, indent=1)
        print('files', len(res))
        return 0
    if cmd == 'pins' and len(rest) >= 3:
        res, errors = make_pins(rest[0], rest[2:], rest[1])
        for e in errors:
            print('ERROR', e)
        if errors:
            return 2
        print('faces', len(res['faces']), 'files', sum(res['counts'].values()), 'sha256', file_sha256(rest[1]))
        return 0
    if cmd == 'check' and len(rest) >= 5:
        res, err = check(rest[0], rest[1], rest[2], rest[4:], rest[3])
        if err:
            print('SETUP', err)
            return 2
        for face, r in res['faces'].items():
            n = {v: sum(1 for x in r.values() if x == v) for v in ('equal', 'differs', 'missing')}
            print(face, n)
        return 0
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
