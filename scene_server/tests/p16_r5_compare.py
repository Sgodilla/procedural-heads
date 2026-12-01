"""PREREG P16 (draft 3e1) R5 (a)-(d) and the DL16 count: compare the base-build digests of two driver runs. chargen P16.

  python3 -I p16_r5_compare.py --label NAME --a DIR_A --b DIR_B --out FILE.json [--faces f1,f2] [--keys arrays|all]
      [--same-cases] [--hash differ] [--report-only] [--arrays-a DIR --arrays-b DIR]

DIR_A and DIR_B are a run's mode folders (<out>/r3 or <out>/r5); each face's <face>.json there, and the DiffLocks cases
in the sibling <mode>_difflocks_local/<face>.json, are read. Every base record of B (hair and lash) is compared with the
same case in A, key by key over its 'digests' (every array the tools write, the placed roots, baby's f curve_sha256; the
lash mesh): byte-equal means every digest is equal.
  --keys all     also compares the tool records' digests (not for --place-threads runs, whose record names the threads)
  --same-cases   B must hold exactly A's cases (R5 (a): all of R3's base builds), not a subset
  --hash differ  the two runs' hash('p16') must differ, or the check means nothing (ruled 21:4x)
  --report-only  differences are reported, never a fail ((e))
  --arrays-a/-b  folders of saved arrays (--save-arrays, B10 only, on D:): each differing array's size, max |a - b|
Exit 0 = every compared case equal (or --report-only), 4 = a difference, 2 = a setup error (a missing face, case or
digest set; no case compared). Output: numbers-only JSON.
"""
import json
import os
import sys
import time


def arg(argv, name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


def load(d, face):
    out = {'hair': {}, 'lash': {}, 'run': None}
    p = os.path.join(d, f'{face}.json')
    if not os.path.isfile(p):
        return None
    doc = json.load(open(p))
    out['run'] = doc.get('run')
    for k in ('hair', 'lash'):
        out[k].update({c: v['base'] for c, v in doc.get(k, {}).items() if 'base' in v})
    loc = os.path.join(d.rstrip('/') + '_difflocks_local', f'{face}.json')
    if os.path.isfile(loc):
        out['hair'].update({c: v['base'] for c, v in json.load(open(loc)).get('hair', {}).items() if 'base' in v})
    return out


def sizes(np, fa, fb, keys):
    """max |a - b| per differing array key ('<object>/<array>'), from the saved arrays of one case."""
    out = {}
    if not (os.path.isfile(fa) and os.path.isfile(fb)):
        return {'unmeasured': 'no saved arrays for this case'}
    za, zb = np.load(fa, allow_pickle=False), np.load(fb, allow_pickle=False)
    for k in keys:
        ob, _, part = k.partition('/')                   # '<object>/position', '/offsets', '/attr:<dom>:<type>:<name>'
        nk = 'head__mh_scalp_w' if k == 'head/tint' else f'{ob}__{part.split(":")[-1]}'
        if nk not in za.files or nk not in zb.files:
            out[k] = 'unmeasured'
            continue
        a, b = za[nk], zb[nk]
        if a.shape != b.shape:
            out[k] = {'shapes': [list(a.shape), list(b.shape)]}
        elif a.dtype.kind in 'fi':
            dd = np.abs(a.astype(np.float64) - b.astype(np.float64))
            out[k] = {'max_abs': float(dd.max()) if dd.size else 0.0, 'n_differ': int((dd > 0).sum()), 'n': int(dd.size)}
        else:
            out[k] = {'n_differ': int((a != b).sum()), 'n': int(a.size)}
    return out


def main(argv):
    label, da, db, outp = arg(argv, '--label'), arg(argv, '--a'), arg(argv, '--b'), arg(argv, '--out')
    if not (label and da and db and outp):
        print(__doc__)
        return 2
    keys_all = arg(argv, '--keys', 'arrays') == 'all'
    same = '--same-cases' in argv
    report_only = '--report-only' in argv
    want_hash = arg(argv, '--hash')
    aa, ab = arg(argv, '--arrays-a'), arg(argv, '--arrays-b')
    faces = [f for f in (arg(argv, '--faces') or '').split(',') if f]
    if not faces:
        faces = sorted(f[:-5] for f in os.listdir(db) if f.endswith('.json') and not f.startswith('r6_ks'))
    res = {'label': label, 'a': da, 'b': db, 'keys': 'all' if keys_all else 'arrays', 'same_cases': same,
           'report_only': report_only, 'started': time.strftime('%Y-%m-%d %H:%M:%S %Z'), 'faces': {}, 'setup': [],
           'differ': [], 'compared': {'hair': 0, 'lash': 0}, 'hash': {}}
    np = None
    if aa and ab:
        import numpy as np
    for face in faces:
        A, B = load(da, face), load(db, face)
        if A is None or B is None:
            res['setup'].append(f'{face}: missing in {"A" if A is None else "B"}')
            continue
        fr = {'hair': 0, 'lash': 0, 'differ': 0}
        hp = [(A['run'] or {}).get('hash_p16'), (B['run'] or {}).get('hash_p16')]
        res['hash'][face] = {'a': hp[0], 'b': hp[1], 'differ': hp[0] != hp[1] and None not in hp,
                             'pythonhashseed': [(A['run'] or {}).get('PYTHONHASHSEED'), (B['run'] or {}).get('PYTHONHASHSEED')]}
        if want_hash == 'differ' and not res['hash'][face]['differ']:
            res['setup'].append(f"{face}: hash('p16') does not differ between the runs ({hp})")
        for kind in ('hair', 'lash'):
            ca, cb = set(A[kind]), set(B[kind])
            if same and ca != cb:
                res['setup'].append(f'{face} {kind}: case sets differ (only A {sorted(ca - cb)}, only B {sorted(cb - ca)})')
            if not cb <= ca:
                res['setup'].append(f'{face} {kind}: cases of B missing in A: {sorted(cb - ca)}')
            for cid in sorted(ca & cb):
                ga, gb = A[kind][cid].get('digests'), B[kind][cid].get('digests')
                if not ga or not gb:
                    res['setup'].append(f'{cid}: no digests in {"A" if not ga else "B"}')
                    continue
                bad = sorted(k for k in set(ga) | set(gb) if ga.get(k) != gb.get(k))
                if keys_all and kind == 'hair' and A[kind][cid].get('record') != B[kind][cid].get('record'):
                    bad.append('record_digest')
                fr[kind] += 1
                res['compared'][kind] += 1
                if bad:
                    fr['differ'] += 1
                    d = {'case': cid, 'kind': kind, 'keys': bad}
                    if np is not None and kind == 'hair':
                        nm = cid.split('/')[-1] + '.npz'
                        d['sizes'] = sizes(np, os.path.join(aa, face, nm), os.path.join(ab, face, nm), bad)
                    res['differ'].append(d)
        res['faces'][face] = fr
    n = res['compared']['hair'] + res['compared']['lash']
    if n == 0:
        res['setup'].append('no case compared')
    res['ended'] = time.strftime('%Y-%m-%d %H:%M:%S %Z')
    verdict = 'SETUP ERROR' if res['setup'] else ('DIFFER (report only)' if res['differ'] and report_only
                                                 else ('FAIL' if res['differ'] else 'PASS'))
    res['verdict'] = verdict
    os.makedirs(os.path.dirname(os.path.abspath(outp)), exist_ok=True)
    with open(outp, 'w') as f:
        json.dump(res, f, indent=1, sort_keys=True)
    print(f'@@P16 r5 {label}: {verdict}; compared hair {res["compared"]["hair"]}, lash {res["compared"]["lash"]}; '
          f'differ {len(res["differ"])}; setup {res["setup"][:3]}', flush=True)
    for d in res['differ'][:10]:
        print(f'@@P16 r5 {label} differ {d["case"]}: {d["keys"][:6]}' + (f' sizes {d.get("sizes")}' if d.get('sizes') else ''))
    return 2 if res['setup'] else (4 if res['differ'] and not report_only else 0)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
