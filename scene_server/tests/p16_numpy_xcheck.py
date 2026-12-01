"""PREREG P16 (draft 3e1) R5 (e), report only (ruled 21:4x): the venv's numpy against Blender's bundled numpy on
hairlib's pure-numpy outputs, outside Blender. chargen P16.

  <python> p16_numpy_xcheck.py --out A.json [--save DIR] [--plant ulp] [--faces f]   once per interpreter (the venv's python,
                                                                              then Blender's bundled python3.13)
  python3 -I p16_numpy_xcheck.py --compare A.json B.json --out C.json [--arrays-a DIR --arrays-b DIR]

On mh01 and the dev pair (development faces only): rule (c')'s lash pivots (lashroots.lash_pivots: the pivots r, the
signed distances s, the spreads D) and one stable placement (hair.place_hair: braids, D6's hairline, seed 0; every
group's points, counts, ids and roots, the tint weights and baby's f curve_sha256), on each face's rest from the D:
arrays (the head as given, not Blender's evaluated copy). Each output's sha256 (dtype, shape, bytes) is recorded;
--save keeps the arrays on D: (MetaHuman-derived) so --compare can give each difference's size. --plant ulp (dev test)
moves one float32 ulp in braids' main points before digesting. Report only: a difference never fails (exit 0); exit 2
is a setup error.
"""
import hashlib
import importlib
import importlib.util
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.dirname(os.path.dirname(HERE))


def arg(argv, name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


def digest(np, a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(f'{a.dtype.str}|{a.shape}|'.encode())
    h.update(a.tobytes())
    return h.hexdigest()


def run(argv):
    import numpy as np
    sys.path.insert(0, HERE)
    import p16_inputs as IN
    spec = importlib.util.spec_from_file_location('scene_server_hairlib_loader', os.path.join(WT, 'scene_server', 'hairlib', 'loader.py'))
    ld = importlib.util.module_from_spec(spec)
    sys.modules['scene_server_hairlib_loader'] = ld
    spec.loader.exec_module(ld)
    H = ld.load()
    LR = importlib.import_module('scene_server.hairlib.lashroots')
    TP = importlib.import_module('scene_server.hairlib.topology')
    HR = importlib.import_module('scene_server.hairlib.hair')
    CT = importlib.import_module('scene_server.hairlib.catalogue')
    out, save, plant = arg(argv, '--out'), arg(argv, '--save'), arg(argv, '--plant')
    if save and not save.startswith('/data/'):
        print('setup: --save must be on D: (MetaHuman-derived arrays)')
        return 2
    t0 = time.time()
    topo_d = IN.topology()
    topo = TP.Topology(*IN.head_faces(topo_d))
    To = LR.outer_triangles(topo.T, topo.outer)
    V_ref, _ = IN.ref_head()
    sgn = LR.outward_sign_ref(V_ref, To)
    tl = topo_d[IN.LASH]
    styles = json.load(open(os.path.join(WT, 'mh_hair2', 'styles2.json')))['styles']
    style = 'braids'
    ent = CT.local_entry(style, IN.STORE, styles)
    with np.load(os.path.join(IN.STORE, 'ref_head.npz'), allow_pickle=False) as z:
        Vr, ref_meta = z['V'], json.loads(str(z['meta']))
    sgroups, meta = CT.box_load(style, IN.STORE)
    res = {'python': sys.version.split()[0], 'numpy': np.__version__, 'executable': sys.executable, 'plant': plant,
           'env': {k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OPENBLAS_CORETYPE', 'NPY_DISABLE_CPU_FEATURES')},
           'started': time.strftime('%Y-%m-%d %H:%M:%S %Z'), 'faces': {}}
    faces = [f for f in (arg(argv, '--faces') or '').split(',') if f] or ['mh01'] + list(IN.dev_ids())
    if set(faces) - ({'mh01'} | set(IN.dev_ids())):
        print('setup: development faces only (mh01 and the dev pair)')
        return 2
    for face in faces:
        M = IN.rest(face)
        arrs = {}
        _n, card = LR.card_ids(len(M[IN.LASH]), LR.face_edges(tl['vi'], tl['ls'], tl['lt']))
        r, info = LR.lash_pivots(M[IN.LASH], card, M[IN.HEAD], To, sgn)
        arrs.update({'lash/r': r, 'lash/s': info['s'], 'lash/D': info['D']})
        o = HR.place_hair(sgroups, meta, styles[style], Vr, ref_meta, topo, np.asarray(M[IN.HEAD]),
                          colour=dict(ent['colour']), hairline={**ent['scalp'], **IN.D6_HAIRLINE}, edge=dict(ent['edge']),
                          thin=dict(ent['thin']), baby=None, seed=0, scalp_tint=dict(ent['scalp_tint']), place=None,
                          mode='field', group_opts={})
        for g, d in sorted(o['placed'].items()):
            for k in ('pts', 'counts', 'ids', 'r_tri', 'r_bary', 'rad'):
                if d.get(k) is not None:
                    arrs[f'{g}/{k}'] = np.asarray(d[k])
        arrs['tint_w'] = np.asarray(o['tint_w'])
        if plant == 'ulp':
            p = np.array(arrs['main/pts'], np.float32, copy=True)
            p.flat[0] = np.nextafter(p.flat[0], np.float32(np.inf))
            arrs['main/pts'] = p
        an = ((o['record'].get('baby') or {}).get('anchor') or {})
        res['faces'][face] = {'digests': {k: digest(np, v) for k, v in sorted(arrs.items())},
                              'baby_anchor_curve_sha256': an.get('curve_sha256'),
                              'shapes': {k: list(np.shape(v)) for k, v in sorted(arrs.items())}}
        if save:
            os.makedirs(os.path.join(save, face), exist_ok=True)
            np.savez(os.path.join(save, face, 'xcheck.npz'), **{k.replace('/', '__'): v for k, v in arrs.items()})
        print(f'@@P16 r5e {face} done {round(time.time() - t0, 1)} s', flush=True)
    res['seconds'] = round(time.time() - t0, 1)
    with open(out, 'w') as f:
        json.dump(res, f, indent=1, sort_keys=True)
    print(f'@@P16 r5e run: python {res["python"]}, numpy {res["numpy"]}, {res["seconds"]} s -> {out}', flush=True)
    return 0


def compare(argv):
    i = argv.index('--compare')
    pa, pb, out = argv[i + 1], argv[i + 2], arg(argv, '--out')
    A, B = json.load(open(pa)), json.load(open(pb))
    aa, ab = arg(argv, '--arrays-a'), arg(argv, '--arrays-b')
    res = {'a': {k: A[k] for k in ('python', 'numpy', 'plant')}, 'b': {k: B[k] for k in ('python', 'numpy', 'plant')},
           'faces': {}, 'differ': 0, 'setup': []}
    if set(A['faces']) != set(B['faces']) or not A['faces']:
        res['setup'].append('face sets differ or are empty')
    for face in sorted(set(A['faces']) & set(B['faces'])):
        da, db = A['faces'][face], B['faces'][face]
        bad = sorted(k for k in set(da['digests']) | set(db['digests']) if da['digests'].get(k) != db['digests'].get(k))
        if da['baby_anchor_curve_sha256'] != db['baby_anchor_curve_sha256']:
            bad.append('baby_anchor_curve_sha256')
        fr = {'compared': len(da['digests']) + 1, 'differ': bad}
        if bad and aa and ab:
            import numpy as np
            za = np.load(os.path.join(aa, face, 'xcheck.npz'), allow_pickle=False)
            zb = np.load(os.path.join(ab, face, 'xcheck.npz'), allow_pickle=False)
            fr['sizes'] = {}
            for k in bad:
                nk = k.replace('/', '__')
                if nk in za.files and nk in zb.files and za[nk].shape == zb[nk].shape:
                    dd = np.abs(za[nk].astype(np.float64) - zb[nk].astype(np.float64))
                    fr['sizes'][k] = {'max_abs': float(dd.max()) if dd.size else 0.0, 'n_differ': int((dd > 0).sum()),
                                      'n': int(dd.size)}
                else:
                    fr['sizes'][k] = 'unmeasured (shape or key)'
        res['faces'][face] = fr
        res['differ'] += len(bad)
    res['verdict'] = 'SETUP ERROR' if res['setup'] else ('DIFFER (report only)' if res['differ'] else 'EQUAL')
    with open(out, 'w') as f:
        json.dump(res, f, indent=1, sort_keys=True)
    print(f'@@P16 r5e compare: {res["verdict"]}; numpy {A["numpy"]} vs {B["numpy"]}; differing outputs {res["differ"]}; '
          + '; '.join(f'{f}: {v["differ"][:4]} {v.get("sizes", "")}' for f, v in res['faces'].items() if v['differ']), flush=True)
    return 2 if res['setup'] else 0


if __name__ == '__main__':
    a = sys.argv[1:]
    sys.exit(compare(a) if '--compare' in a else run(a))
