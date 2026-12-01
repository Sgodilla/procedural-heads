"""Cross-kernel test of E2's frozen weight-space basis (SPEC v3 G1; graphics review 2).

Laptop (CPU, seconds per kernel; one heavy job at a time):
  nice -n 19 ~/venvs/chargen-tools/bin/python -I -B basis_xkernel_test.py \
      --out ../v3_checks/basis_xkernel
  Runs one child per OpenBLAS kernel (default, Haswell, Zen, Sandybridge; OPENBLAS_NUM_THREADS=1), then compares.

Box, inside Blender's Python (job X1b in jobs/jobs_v3.json; not run here: no Blender on the laptop):
  blender -b --factory-startup -t 2 --python-exit-code 1 --python basis_xkernel_test.py -- --child --tag blender \
      --out /work/bx
  then  python basis_xkernel_test.py --compare /work/bx   (against frozen/xkernel_reference.npz, the laptop default)

Pass (every kernel, every interpreter):
  - the basis loads from frozen/ and its sha256 matches (e2lib refuses otherwise);
  - fit_measured's self-check (pool face 7 from its exact features, SE 0.01 mm) leaves <= 0.001 mm;
  - each of the 23 anchored controls (+1 mm on the pool-mean face) moves its own feature by 1.00 +- 0.03 mm;
  - across kernels and machines, compared with a TOLERANCE, never a hash: |W - W_ref| <= 1e-9 for 6 fitted pool
    faces, rest-mesh vertices within 1e-6 mm, control responses within 1e-6 mm.
The canary column reports how far the runtime SVD basis (the old code) is from the frozen one on that kernel: it
shows the hazard the frozen file removes; it is not a pass criterion.
"""
import ctypes
import glob
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PRIM = os.path.dirname(HERE)
REF = os.path.join(PRIM, 'frozen', 'xkernel_reference.npz')
CORES = ['', 'Haswell', 'Zen', 'Sandybridge']
TOL_W, TOL_V_MM, TOL_CTRL_MM, TOL_FIT_MM = 1e-9, 1e-6, 1e-6, 1e-3


def corename():
    for lib in glob.glob(os.path.join(os.path.dirname(np.__file__), '..', 'numpy.libs', '*openblas*')):
        L = ctypes.CDLL(lib)
        for name in ('scipy_openblas_get_corename64_', 'openblas_get_corename64_', 'openblas_get_corename'):
            if hasattr(L, name):
                f = getattr(L, name)
                f.restype = ctypes.c_char_p
                return f().decode()
    return 'unknown (not numpy-bundled OpenBLAS)'


def child(tag, out):
    sys.path[:0] = [HERE, os.path.join(PRIM, 'e2_face')]
    import e2lib as E                                                   # noqa: E402
    from fit_measured import FaceFit, OBSERVED                          # noqa: E402
    b = E.zero_sum_basis(28)                                            # frozen; raises on a hash mismatch
    U, _, _ = np.linalg.svd(np.eye(28) - 1.0 / 28)                      # the old runtime basis (canary only)
    canary = float(np.abs(U[:, :27] - b).max())
    ff = FaceFit()
    Fi = ff.Fi
    n = len(Fi.W)
    faces = sorted(set([7] + [int(x) for x in np.linspace(0, n - 1, 5)]))
    Ws, resid = [], {}
    for ti in faces:
        Ws_start = Fi.W[[k for k in range(len(Fi.W)) if k != ti]].mean(0)
        y = dict(zip(OBSERVED, ff.observe(Fi.W[ti])))
        W1 = ff.fit(Ws_start, y, {f: 0.01 for f in OBSERVED})
        resid[ti] = float(np.abs(ff.observe(W1) - ff.observe(Fi.W[ti])).max())
        Ws.append(W1)
    V7 = Fi.M.rest(Ws[faces.index(7)]) * 10.0                          # mm
    D = np.load(os.path.join(E.OUT, 'controls_anchored.npz'))['D']
    ctrl = [int(x) for x in np.load(os.path.join(E.OUT, 'controls.npz'))['ctrl']]
    W0 = Fi.Wm
    f0 = Fi.feats(W0)
    dF = np.array([Fi.feats(W0 + (Fi.WS.B @ D[:, k]).reshape(W0.shape)) - f0 for k in ctrl])
    own = np.array([dF[i, k] for i, k in enumerate(ctrl)])
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, f'{tag}.npz'), W=np.array(Ws), V7=V7, dF=dF, faces=np.array(faces))
    res = {'tag': tag, 'core': corename(), 'numpy': np.__version__, 'python': sys.version.split()[0],
           'OPENBLAS_CORETYPE': os.environ.get('OPENBLAS_CORETYPE', ''),
           'basis_sha256': hashlib.sha256(np.ascontiguousarray(b, '<f8').tobytes()).hexdigest(),
           'canary_runtime_svd_vs_frozen_max': canary,
           'fit_selfcheck_face7_mm': resid[7], 'fit_resid_max_mm': max(resid.values()),
           'controls_own_min_mm': float(own.min()), 'controls_own_max_mm': float(own.max()),
           'controls_own': {E.FNAMES[k]: round(float(own[i]), 4) for i, k in enumerate(ctrl)},
           'pass_own': bool(np.all(np.abs(own - 1.0) <= 0.03)), 'pass_fit': bool(resid[7] <= TOL_FIT_MM)}
    json.dump(res, open(os.path.join(out, f'{tag}.json'), 'w'), indent=1)
    print(json.dumps({k: res[k] for k in ('tag', 'core', 'canary_runtime_svd_vs_frozen_max', 'fit_selfcheck_face7_mm',
                                          'controls_own_min_mm', 'controls_own_max_mm')}))


def compare(out, ref_path=REF):
    ref = np.load(ref_path)
    rows = []
    for p in sorted(glob.glob(os.path.join(out, '*.json'))):
        if p.endswith('summary.json'):
            continue
        r = json.load(open(p))
        a = np.load(p[:-5] + '.npz')
        same_faces = bool(np.array_equal(a['faces'], ref['faces']))
        dW = float(np.abs(a['W'] - ref['W']).max()) if same_faces else float('nan')
        dV = float(np.abs(a['V7'] - ref['V7']).max())
        dC = float(np.abs(a['dF'] - ref['dF']).max())
        ok = (r['pass_fit'] and r['pass_own'] and same_faces and dW <= TOL_W and dV <= TOL_V_MM and dC <= TOL_CTRL_MM)
        rows.append({**{k: r[k] for k in ('tag', 'core', 'OPENBLAS_CORETYPE', 'canary_runtime_svd_vs_frozen_max',
                                         'fit_selfcheck_face7_mm', 'fit_resid_max_mm', 'controls_own_min_mm',
                                         'controls_own_max_mm', 'pass_fit', 'pass_own')},
                     'max_dW': dW, 'max_dV_mm': dV, 'max_dctrl_mm': dC,
                     'W_bit_identical': bool(same_faces and np.array_equal(a['W'], ref['W'])), 'PASS': bool(ok)})
    summ = {'tolerances': {'W': TOL_W, 'vertices_mm': TOL_V_MM, 'controls_mm': TOL_CTRL_MM, 'fit_mm': TOL_FIT_MM,
                           'own_control_mm': '1.00 +- 0.03'},
            'reference': os.path.relpath(ref_path, PRIM), 'rows': rows, 'ALL_PASS': all(r['PASS'] for r in rows)}
    json.dump(summ, open(os.path.join(out, 'summary.json'), 'w'), indent=1)
    for r in rows:
        print(f"{r['tag']:12s} {r['core']:12s} canary {r['canary_runtime_svd_vs_frozen_max']:.3f}  fit "
              f"{r['fit_selfcheck_face7_mm']:.4f} mm (max {r['fit_resid_max_mm']:.4f})  own "
              f"{r['controls_own_min_mm']:.3f}..{r['controls_own_max_mm']:.3f}  dW {r['max_dW']:.1e}  dV "
              f"{r['max_dV_mm']:.1e} mm  dctrl {r['max_dctrl_mm']:.1e}  bit-identical W {r['W_bit_identical']}  "
              f"{'PASS' if r['PASS'] else 'FAIL'}")
    print('ALL_PASS', summ['ALL_PASS'])
    return summ


def main(args):
    out = args[args.index('--out') + 1] if '--out' in args else os.path.join(PRIM, 'v3_checks', 'basis_xkernel')
    if '--child' in args:
        child(args[args.index('--tag') + 1] if '--tag' in args else 'child', out)
        return
    if '--compare' in args:
        compare(args[args.index('--compare') + 1])
        return
    for c in CORES:
        env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
        env.pop('OPENBLAS_CORETYPE', None)
        if c:
            env['OPENBLAS_CORETYPE'] = c
        p = subprocess.run([sys.executable, '-I', '-B', os.path.abspath(__file__), '--child', '--tag', c or 'default',
                            '--out', out], env=env, capture_output=True, text=True, timeout=1200)
        if p.returncode:
            sys.exit(f'child {c or "default"} failed:\n{p.stderr[-3000:]}')
        print(p.stdout.strip().splitlines()[-1], flush=True)
    if not os.path.exists(REF):                                         # first run: the laptop default is the reference
        d = np.load(os.path.join(out, 'default.npz'))
        np.savez(REF, W=d['W'], V7=d['V7'], dF=d['dF'], faces=d['faces'])
        print('wrote reference', REF, hashlib.sha256(open(REF, 'rb').read()).hexdigest()[:16])
    compare(out)


if __name__ == '__main__':
    main(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:])
