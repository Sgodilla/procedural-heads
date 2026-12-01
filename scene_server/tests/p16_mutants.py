"""PREREG P16 (draft 3e1) section 6.2 and L6: the mutation run. chargen P16.

  python3 -I -B scene_server/tests/p16_mutants.py [--only M2,M4] [--list] [--log DIR]
      exit 0 = the baselines pass and every mutant run is killed for its expected reason, 1 = a mutant survived or
      was killed for another reason, 2 = setup error (a baseline fails, an edit does not match once, or a mutated file
      was never served)

Each mutant runs in a FRESH process (python -I -B) that applies the mutant's
exact-string edits to the source text IN MEMORY and then runs the killing test as __main__:
  - importlib's SourceFileLoader.get_data serves the mutated text for that one path, and refuses its .pyc (so neither
    a cached nor a written bytecode file can carry a mutant; sys.dont_write_bytecode is set);
  - builtins.open serves the same text, for the static tests that parse source (the D6 lint, R2's static test);
  - for M17 the fresh-interpreter probes of test_hairlib_imports get the same install, prepended to their -c code.
No file is written, so a mutant cannot outlive its process (15 Nov lesson: leftover files faked kills). A mutant is
KILLED only when the test exits 1, every expected check fails (with the expected text in its line where one is given),
no traceback was printed, and every mutated file was served; the unmutated baseline of the same command must pass
those checks first. Any other exception or exit code is a survival for this rule (L6: "any other exception does not
count as a kill").

M1, M26 and M27 edit hairlib's lashroots.py (rule (c')). The mutants that edited the older character generator's
glue (and ran in Blender) are not here: that generator is not in this repository.
M29, M31 and M32 (the R6 gate) are not in PREREG P16's L6 list: they edit hairlib/__init__.py and are killed by
hairlib/tests/test_r6_gate.py.
"""
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
LOG = '/data/chargen_data/agent_tmp/p16_groom/dev/logs/mutants'
PINS = {'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'NUMPY_MADVISE_HUGEPAGE': '0',
        'OPENBLAS_CORETYPE': 'HASWELL', 'NPY_DISABLE_CPU_FEATURES': 'X86_V4 AVX512_ICL', 'OPENCV_FOR_THREADS_NUM': '2',
        'CHARGEN_LAPTOP': '1', 'PYTHONDONTWRITEBYTECODE': '1'}
T_STABLE = 'scene_server/hairlib/tests/test_hairlib_stable.py'
T_PURE = 'scene_server/hairlib/tests/test_hairlib_pure.py'
T_IMPORTS = 'scene_server/hairlib/tests/test_hairlib_imports.py'
T_R6 = 'scene_server/hairlib/tests/test_r6_gate.py'
LASHROOTS = 'scene_server/hairlib/lashroots.py'

# test commands: name -> (runner, script, args)
TESTS = {
    'synthetic': ('py', T_STABLE, ['--no-data']),
    'adversarial': ('py', T_STABLE, ['--no-p17']),
    'lash': ('py', T_STABLE, ['--lash', '--no-continuity']),
    'pure': ('py', T_PURE, []),
    'L2': ('py', T_PURE, ['--licence', '--only', 'L2']),
    'L3': ('py', T_PURE, ['--licence', '--only', 'L3']),
    'L4': ('py', T_PURE, ['--licence', '--only', 'L4']),
    'imports': ('py', T_IMPORTS, []),
    'r6': ('py', T_R6, []),
}

M21_REBIND = '''    _cand = np.nonzero(sc_ref['verts'])[0]
    _P = _sf.evaluate(np.asarray(V_ref, np.float64), T, tri, bary)
    _nv = _cand[_sf.knn(_P, np.asarray(V_tgt, np.float64)[_cand], 1)[0][:, 0]]
    _vt = np.full(int(T.max()) + 1, -1, np.int64)
    _vc = np.zeros(int(T.max()) + 1, np.int64)
    for _k in (2, 1, 0):
        _vt[T[:, _k]] = np.arange(len(T))
        _vc[T[:, _k]] = _k
    tri = _vt[_nv].astype(np.asarray(tri).dtype)
    bary = np.eye(3)[_vc[_nv]].astype(np.asarray(bary).dtype)
'''

# id -> {'edits': [(file, old, new)], 'test': TESTS key, 'expect': [(check id, text in its FAIL line or None)], 'what'}
MUTANTS = {
    'M1': {'what': "the stable scaling goes back to the nearest-2 world pair (rule (c')'s pivot replaced by the pair mean)",
           'edits': [(LASHROOTS, "    r, D = softmin_pivots(co, card, s, tau_mm)\n",
                      "    r, D = softmin_pivots(co, card, s, tau_mm)\n"
                      "    _p = nearest_root_pairs(W, head_V, card)\n"
                      "    r = np.where(_p[:, :1] >= 0, co[_p].mean(1), np.nan)\n")],
           'test': 'lash', 'expect': [('A4', None)]},
    'M2': {'what': 'the trim seed goes back to len(group)',
           'edits': [('scene_server/hairlib/trim.py', "    draws = _rng.full_draws(seed, 'trim', group, S, PLAN)",
                      "    draws = _rng.full_draws(seed, 'trim', str(len(group)), S, PLAN)")],
           'test': 'synthetic', 'expect': [('F2', None)]},
    'M3': {'what': 'the trim decision uses the target rest\'s edge distance',
           'edits': [('scene_server/hairlib/hair.py', "    sets, trec = _trim.trimmed_stable(groups, sc, tcfg, ref_meta)",
                      "    sets, trec = _trim.trimmed_stable(groups, dict(sc, edge_dist=_trim.scalp_region_ref(topo, V_tgt, hl)"
                      "['edge_dist']), tcfg, ref_meta)")],
           'test': 'adversarial', 'expect': [('A1', None)]},
    'M4': {'what': 'pigment draws are sized by the kept count',
           'edits': [('scene_server/hairlib/pigment.py', "group, int(n_full), [('normal', 'normal', 1), ('grey', 'uniform', 1)])",
                      "group, len(ids), [('normal', 'normal', 1), ('grey', 'uniform', 1)])"),
                     ('scene_server/hairlib/pigment.py', "np.exp(sig * d['normal'][ids])", "np.exp(sig * d['normal'][:len(ids)])"),
                     ('scene_server/hairlib/pigment.py', "np.where(d['grey'][ids] < g", "np.where(d['grey'][:len(ids)] < g")],
           'test': 'synthetic', 'expect': [('F1', None)]},
    'M5': {'what': 'a new-code root offset runs along the face normal',
           'edits': [('scene_server/hairlib/baby.py', "    nrm = _sf.interp_normals(Nv_tgt, T, tri, bary)\n",
                      "    nrm = _sf.interp_normals(Nv_tgt, T, tri, bary)\n"
                      "    _fn = np.cross(V_tgt[T[tri, 1]] - V_tgt[T[tri, 0]], V_tgt[T[tri, 2]] - V_tgt[T[tri, 0]])\n"
                      "    _fn = _fn / np.linalg.norm(_fn, axis=1, keepdims=True)\n"
                      "    nrm = _fn * np.sign((_fn * nrm).sum(1))[:, None]\n")],
           'test': 'synthetic', 'expect': [('F3', None)]},
    'M6': {'what': 'nearest-query ties are broken on float32',
           'edits': [('scene_server/hairlib/surface.py', "    X, Y = _f64(X), _f64(Y)\n    k = int(k)\n",
                      "    X, Y = np.asarray(X, np.float32), np.asarray(Y, np.float32)\n    k = int(k)\n")],
           'test': 'synthetic', 'expect': [('F4', None)]},
    'M7': {'what': 'a builtin sum() over floats',
           'edits': [('scene_server/hairlib/place.py',
                      "    t = np.clip((np.asarray(x, np.float32) - e0) / max(e1 - e0, 1e-12), 0.0, 1.0)\n",
                      "    t = np.clip((np.asarray(x, np.float32) - e0) / max(e1 - e0, 1e-12), 0.0, 1.0)\n"
                      "    _m7 = sum([float(e0), float(e1)])\n")],
           'test': 'pure', 'expect': [('D6', 'place.py')]},
    'M8': {'what': 'the pool returns results in completion order',
           'edits': [('scene_server/hairlib/place.py', "        return list(ex.map(fn, items))\n",
                      "        from concurrent.futures import as_completed\n"
                      "        fs = [ex.submit(fn, x) for x in items]\n"
                      "        return [f.result() for f in as_completed(fs)]\n")],
           'test': 'synthetic', 'expect': [('F5', None)]},
    'M10': {'what': 'licence: the manifest-kind refusal removed',
            'edits': [('scene_server/hairlib/catalogue.py',
                       "    if key in dl and not lane_a:\n        reasons.add('manifest kind difflocks')",
                       "    if False:\n        reasons.add('manifest kind difflocks')")],
            'test': 'L2', 'expect': [('L2', None)]},
    'M11': {'what': 'licence: the npz meta-kind refusal removed',
            'edits': [('scene_server/hairlib/catalogue.py',
                       "        if mk == 'difflocks' and not lane_a:\n            reasons.add('store meta kind difflocks')",
                       "        if False:\n            reasons.add('store meta kind difflocks')")],
            'test': 'L2', 'expect': [('L2', None)]},
    'M12': {'what': 'licence: the guard call removed',
            'edits': [('scene_server/hairlib/catalogue.py',
                       "        v = g.check_bundle(g.manifest_from_paths([(npz, f'hair_store/{key}.npz')]), list_path, expect_sha256)",
                       "        v = {'ok': True}")],
            'test': 'L2', 'expect': [('L2', None)]},
    'M13': {'what': 'licence: the unknown-kind raise removed (the guard\'s, which the catalogue build calls)',
            'edits': [('design/primitives/serverlib/licence_guard.py',
                       "        if not isinstance(kind, str) or kind not in KINDS:\n            raise BuildError(f'style {key}: source kind",
                       "        if False:\n            raise BuildError(f'style {key}: source kind")],
            'test': 'L4', 'expect': [('L4', None)]},
    'M14': {'what': 'the stable part rule reads the target rest',
            'edits': [('scene_server/hairlib/tint.py', "        mass_r, area_r, E_r = _density(n_verts, T, V_ref, r_tri, r_bary)",
                       "        mass_r, area_r, E_r = _density(n_verts, T, V, r_tri, r_bary)")],
            'test': 'adversarial', 'expect': [('A2', None)]},
    'M16': {'what': 'a missing groom_builder read as stable_v1',
            'edits': [('scene_server/hairlib/__init__.py', "    v = (args or {}).get(FIELD, LEGACY)",
                       "    v = (args or {}).get(FIELD, 'stable_v1')")],
            'test': 'pure', 'expect': [('V1', None)]},
    'M17': {'what': 'the core imports another scene_server module',
            'edits': [('scene_server/hairlib/place.py', "from . import topology as mt\n",
                       "from . import topology as mt\nfrom .. import digest as _m17  # noqa: F401\n")],
            'test': 'imports', 'expect': [('Q3 scene_server.hairlib.place ', 'scene_server/digest.py')], 'subprocess': True},
    'M18': {'what': 'the scalp region uses the target\'s UV -> world scale',
            'edits': [('scene_server/hairlib/hair.py', "    sc = _trim.scalp_region_ref(topo, V_ref, hl)\n",
                       "    sc = _trim.scalp_region_ref(topo, V_ref, hl)\n    sc['verts'] = topo.scalp(V_tgt, hl)['verts']\n")],
            'test': 'adversarial', 'expect': [('A1', None)]},
    'M21': {'what': 'baby roots re-bound to the target (nearest scalp vertex)',
            'edits': [('scene_server/hairlib/baby.py', "    Nv = sgn * _sf.vertex_normals(V_tgt, T)\n",
                       M21_REBIND + "    Nv = sgn * _sf.vertex_normals(V_tgt, T)\n")],
            'test': 'adversarial', 'expect': [('A3', None)]},
    'M22': {'what': 'licence: the BOX membership refusal removed',
            'edits': [('scene_server/hairlib/catalogue.py',
                       "    if key not in (BOX | frozenset(dl) if lane_a else BOX):\n        reasons.add('not a BOX key')",
                       "    if False:\n        reasons.add('not a BOX key')")],
            'test': 'L2', 'expect': [('L2', None)]},
    'M24': {'what': 'the baby band ignores the anchor f (a flat band at the V_ref scalp border)',
            'edits': [('scene_server/hairlib/baby.py', "        f = 0.0 if anchor is None else np.interp(az, anchor[0], anchor[1])\n",
                       "        f = 0.0\n")],
            'test': 'synthetic', 'expect': [('F10', None)]},
    'M25': {'what': 'the band anchor f read on the target (azimuth and position from V_tgt)',
            'edits': [('scene_server/hairlib/baby.py', "        Pa = (ab[:, :, None] * np.asarray(V_ref, np.float64)[at]).sum(1)\n",
                       "        Pa = (ab[:, :, None] * np.asarray(V_tgt, np.float64)[at]).sum(1)\n")],
            'test': 'adversarial', 'expect': [('A3', None)]},
    'M26': {'what': "rule (c')'s softmin replaced by a hard argmin (one-hot weights)",
            'edits': [(LASHROOTS, "    w = np.exp(-(d - d.min()) / (float(tau_mm) * 1e-3))\n",
                       "    w = (np.arange(len(d)) == np.argmin(d)).astype(np.float64)\n")],
            'test': 'synthetic', 'expect': [('F12', None)]},
    'M27': {'what': "rule (c')'s clamp at 0 removed (inside vertices weighted by their signed depth)",
            'edits': [(LASHROOTS, "    d = np.maximum(np.asarray(s, np.float64), 0.0)\n", "    d = np.asarray(s, np.float64)\n")],
            'test': 'synthetic', 'expect': [('F13', None)]},
    'M23': {'what': 'licence: the sidecar check removed',
            'edits': [('scene_server/hairlib/catalogue.py',
                       "    if not os.path.isfile(js):\n        reasons.add('sidecar missing')\n    else:\n        with open(js) as f:\n"
                       "            sk = json.load(f).get('kind')\n        if sk != mk:\n            reasons.add('sidecar kind disagrees')\n",
                       "    pass\n")],
            'test': 'L3', 'expect': [('L3', None)]},
    # ---- the R6 gate (not PREREG P16's L6 list) ----
    'M29': {'what': 'the R6 gate lets a counted run build stable_v1 while R6_STATUS is FAIL',
            'edits': [('scene_server/hairlib/__init__.py', "    if why and not r6_passed():\n",
                       "    if why and not r6_passed() and False:\n")],
            'test': 'r6', 'expect': [('G3', None)]},
    'M31': {'what': 'a dev stable_v1 build does not log R6_STATUS',
            'edits': [('scene_server/hairlib/__init__.py', "        print(f'[hairlib] {FIELD} {STABLE_V1} with R6_STATUS",
                       "        (lambda *a, **k: None)(f'[hairlib] {FIELD} {STABLE_V1} with R6_STATUS")],
            'test': 'r6', 'expect': [('G4', None)]},
    'M32': {'what': 'a legacy build is gated in a counted run',
            'edits': [('scene_server/hairlib/__init__.py', "    if version == LEGACY:\n",
                       "    if version == LEGACY and not counted_run(env):\n")],
            'test': 'r6', 'expect': [('G5', None)]},
}


def group_of(mid):
    return TESTS[MUTANTS[mid]['test']][0]


# ------------------------------------------------------------------------------------------- the child's install
def install(mid, announce=True):
    """Serve the mutant's text for its files in this process (get_data, open); refuse their bytecode caches."""
    import builtins
    import importlib.machinery as mach
    import importlib.util as iu
    import io
    sys.dont_write_bytecode = True
    texts = {}
    for rel, old, new in MUTANTS[mid]['edits']:
        p = os.path.realpath(os.path.join(ROOT, rel))
        if p not in texts:
            with open(p, encoding='utf-8') as f:
                texts[p] = f.read()
        n = texts[p].count(old)
        if n != 1:
            print(f'@@MUTANT setup {mid}: {rel}: {n} matches for {old[:60]!r}', flush=True)
            raise SystemExit(2)
        texts[p] = texts[p].replace(old, new)
    caches = {os.path.realpath(iu.cache_from_source(p)) for p in texts}
    served = set()

    def mark(p):
        if p not in served:
            served.add(p)
            print(f'@@MUTANT served {mid} {os.path.relpath(p, ROOT)}', file=sys.stderr, flush=True)

    orig_get_data = mach.SourceFileLoader.get_data

    def get_data(self, path):
        rp = os.path.realpath(path)
        if rp in texts:
            mark(rp)
            return texts[rp].encode('utf-8')
        if rp in caches:
            raise OSError('p16 mutant: no bytecode for a mutated file')
        return orig_get_data(self, path)
    mach.SourceFileLoader.get_data = get_data
    orig_open = builtins.open

    def popen(f, mode='r', *a, **k):
        if isinstance(f, (str, os.PathLike)) and 'r' in mode and '+' not in mode:
            rp = os.path.realpath(f)
            if rp in texts:
                mark(rp)
                return io.BytesIO(texts[rp].encode('utf-8')) if 'b' in mode else io.StringIO(texts[rp])
        return orig_open(f, mode, *a, **k)
    builtins.open = popen
    if MUTANTS[mid].get('subprocess'):
        boot = ('import importlib.util as _u\n'
                f'_s = _u.spec_from_file_location("p16_mutants_boot", {os.path.abspath(__file__)!r})\n'
                '_m = _u.module_from_spec(_s)\n_s.loader.exec_module(_m)\n'
                f'_m.install({mid!r})\n')
        orig_run = subprocess.run

        def run(args, *a, **k):
            if isinstance(args, list) and args and args[0] == sys.executable and '-c' in args:
                i = args.index('-c') + 1
                args = args[:i] + [boot + args[i]] + args[i + 1:]
            return orig_run(args, *a, **k)
        subprocess.run = run
    if announce:
        print(f'@@MUTANT installed {mid}: {len(MUTANTS[mid]["edits"])} edit(s) in {len(texts)} file(s)', flush=True)


def child(argv):
    mid = argv[argv.index('--child') + 1]
    script = argv[argv.index('--script') + 1]
    rest = argv[argv.index('--args') + 1:] if '--args' in argv else []
    if mid != 'none':
        install(mid)
    import runpy
    sys.argv = [script] + rest
    runpy.run_path(script, run_name='__main__')


# ------------------------------------------------------------------------------------------- the parent
def command(mid, test):
    _runner, script, args = TESTS[test]
    s = os.path.join(ROOT, script)
    return [sys.executable, '-I', '-B', os.path.abspath(__file__), '--child', mid, '--script', s, '--args'] + args


def run(mid, test, log_dir, timeout):
    env = dict(os.environ, **PINS)
    t = time.time()
    try:
        r = subprocess.run(command(mid, test), capture_output=True, text=True, cwd=ROOT, env=env, timeout=timeout)
        out, rc = r.stdout + '\n' + r.stderr, r.returncode
    except subprocess.TimeoutExpired as e:
        dec = (lambda x: x.decode('utf-8', 'replace') if isinstance(x, bytes) else (x or ''))
        out, rc = dec(e.stdout) + '\n' + dec(e.stderr), 'timeout'
    with open(os.path.join(log_dir, f'{mid}_{test}.log'), 'w') as f:
        f.write(out)
    fails = [ln for ln in out.splitlines() if ln.startswith('FAIL ')]
    return {'rc': rc, 'seconds': round(time.time() - t, 1), 'fails': fails, 'traceback': 'Traceback (most recent call last)' in out,
            'served': sorted(set(re.findall(r'@@MUTANT served \S+ (\S+)', out))), 'setup': '@@MUTANT setup' in out}


def failed(fails, cid, text):
    return any(re.match(r'FAIL\s+' + re.escape(cid) + (r'' if cid.endswith(' ') else r'\b'), ln) and (text is None or text in ln)
               for ln in fails)


def main(argv):
    if '--child' in argv:
        return child(argv)
    only = set(argv[argv.index('--only') + 1].split(',')) if '--only' in argv else None
    grp = argv[argv.index('--group') + 1] if '--group' in argv else None
    mids = [m for m in sorted(MUTANTS, key=lambda x: int(x[1:])) if (only is None or m in only) and (grp is None or group_of(m) == grp)]
    if '--list' in argv:
        for m in mids:
            print(m, MUTANTS[m]['test'], [c for c, _ in MUTANTS[m]['expect']], MUTANTS[m]['what'])
        return 0
    log_dir = argv[argv.index('--log') + 1] if '--log' in argv else LOG
    os.makedirs(log_dir, exist_ok=True)
    timeout = 900
    res = {'started': time.strftime('%Y-%m-%d %H:%M:%S %Z'), 'baselines': {}, 'mutants': {}}
    rc = 0
    for test in sorted({MUTANTS[m]['test'] for m in mids}):
        b = run('none', test, log_dir, timeout)
        need = [(c, None) for m in mids if MUTANTS[m]['test'] == test for c, _ in MUTANTS[m]['expect']]
        bad = [c for c, _ in need if failed(b['fails'], c, None)]
        b['ok'] = b['rc'] == 0 and not b['traceback'] and not bad
        res['baselines'][test] = b
        print(f'baseline {test}: rc {b["rc"]} {b["seconds"]} s ' + ('ok' if b['ok'] else f'NOT OK {bad} {b["fails"][:3]}'), flush=True)
        if not b['ok']:
            rc = 2
    if rc:
        print('a baseline does not pass: no mutant counts')
    else:
        for m in mids:
            M = MUTANTS[m]
            r = run(m, M['test'], log_dir, timeout)
            files = sorted({os.path.relpath(os.path.realpath(os.path.join(ROOT, e[0])), ROOT) for e in M['edits']})
            served = set(r['served']) >= set(files) or M.get('subprocess')
            exp = all(failed(r['fails'], c, txt) for c, txt in M['expect'])
            r['killed'] = bool(r['rc'] == 1 and exp and not r['traceback'] and served and not r['setup'])
            r['why'] = None if r['killed'] else {'rc': r['rc'], 'expected_failed': exp, 'traceback': r['traceback'],
                                                  'served': served, 'setup': r['setup']}
            r['what'] = M['what']
            res['mutants'][m] = r
            print(f'{m} ({M["test"]}): ' + ('KILLED' if r['killed'] else f'NOT KILLED {r["why"]}') + f'  {r["seconds"]} s; '
                  f'fails {[ln[:60] for ln in r["fails"]]}', flush=True)
            if r['setup']:
                rc = 2
            elif not r['killed']:
                rc = rc or 1
    res['ended'] = time.strftime('%Y-%m-%d %H:%M:%S %Z')
    with open(os.path.join(log_dir, 'mutants_' + (grp or 'all') + '.json'), 'w') as f:
        json.dump(res, f, indent=1, sort_keys=True)
    print('exit', rc)
    return rc


if __name__ == '__main__':
    a = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv and '--child' in sys.argv[sys.argv.index('--'):] else sys.argv[1:]
    code = main(a)
    sys.exit(code or 0)
