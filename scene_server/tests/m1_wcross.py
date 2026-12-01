"""M1 entry gate (b): the authority's face across machines (REVIEW1 must-fix 9). WP1, 12 Nov 2026. Numbers and rules:
scene_server/tests/PREREG_m1_entry.md (written and hashed before any run; nothing here changes them).

  P=~/venvs/chargen-model/bin/python                      # the pinned authority build (numpy 2.5.4, OpenBLAS
  nice -n 19 $P -I scene_server/tests/m1_wcross.py states --out <dir>/states.json        # 0.3.34.106.0), laptop
  nice -n 19 $P -I scene_server/tests/m1_wcross.py dump --states <dir>/states.json --out <dir>/w_laptop.npz
  box:  <python 3.12> -I m1_wcross.py dump --states states.json --out w_box.npz --numpy-dir /root/mhc/pyauth
  $P -I scene_server/tests/m1_wcross.py compare --ref w_laptop.npz --box w_box.npz --out <dir>/w_result.json
  amendment A1 (PREREG_m1_entry_amendment_2026-11-13.md): the laptop reference is built twice, then checked
  nice -n 19 $P -I scene_server/tests/m1_wcross.py dump --states <dir>/states.json --out <dir>/w_laptop_lrsum.npz \
      --builtins-sum lr
  $P -I scene_server/tests/m1_wcross.py same --a <dir>/w_laptop.npz --b <dir>/w_laptop_lrsum.npz --out <dir>/same.json

states   the fixed canonical face states (laptop only; the proto Server and the m0 test driver produce them):
         L  the 6 stored pilot v2 faces (doc.load_face, the exact stored state)
         LE the same 6 with two summed generator deltas each (exactify on a loaded face)
         S  face.start_from() six times (k = 0..5), each plain, + 3 deltas, + fit_measured, + fit, 2 mixes and 3 deltas
         R  200 random cell sequences (m0_face_test.random_cells, seed 20261112, a fit allowed in every 4th): the face
            state after each sequence that has one
dump     evaluates every state in a fresh cache with backend.FaceAuthority (it refuses an interpreter that is not the
         pinned build at one live BLAS thread) -> W (float64 [15, 29]), the float32 rest (DNA cm), e2lib's float64 rest
         (cm); records the machine (CPU model and flags, the Python and whether its sum() is compensated, numpy, its
         SIMD dispatch and core library's sha256, the OpenBLAS version, live core and threads, the library's sha256),
         the data and the code that ran (sha256). --builtins-sum lr replaces builtins.sum with a left-to-right sum
         (CPython 3.11's order; the PREREG 4.5 "plain" run) before the authority is imported; the dump records it
         (builtins_sum 'lr', and sum_compensated is then False, so such a dump never passes compare's validity)
         Amendment A2: a plain-id 'load' (the registered states' pre-2fd39d4 form) is converted to the identity_v1 ref
         only for the six ids of LEGACY_LOADS, at their pinned state.json sha256 (legacy_load); recorded in legacy_loads
compare  logs its own md5 and digest.py's BEFORE it reads a dump, then applies the PREREG's rules to every state;
         `pass` needs every validity check, code_same included (PREREG 4.4: code_differs empty apart from CODE_UNPINNED)
same     two dumps of the same states on ONE machine: W, the float32 rest and the float64 rest equal byte for byte in
         every state (amendment A1's double build); exit 0 only then
"""
import glob
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(HERE)
ROOT = os.path.dirname(SS)
PREREG = os.path.join(HERE, 'PREREG_m1_entry.md')
BLAS_ENV = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')
KERNEL_ENV = ('OPENBLAS_CORETYPE', 'NPY_DISABLE_CPU_FEATURES', 'NPY_ENABLE_CPU_FEATURES')
LOAD_FACES = ('L2_0887', 'L2_0528', 'L2_1048', 'L2_0835', 'L2_0078', 'L2_0306')    # pilot v2 p001 p021 p052 p108 p112 p163
SEED, N_SEQ = 20261112, 200
# PREREG 4.4 validity: the loaded repository modules must be the same on both machines, apart from these two files,
# which section 7 leaves unpinned (the planner edits them for SPEC v3.4)
CODE_UNPINNED = ('design/primitives/dsl.py', 'design/primitives/proto/scene_doc.py')
# Amendment A2 (PREREG_m1_entry_amendment_2026-11-13_A2.md): the registered states.json names its six
# stored faces (blocks L and LE, 12 states) by plain id, the load form before 2fd39d4; the authority now takes only
# {library, id, sha256}. A CLOSED map, not a lookup: these six ids only, each to its identity_v1 state.json sha256 (the
# same values as the 12 Nov dump's data_sha256). The file is hashed at dump time and must still be that file.
LEGACY_LIBRARY = 'identity_v1'
LEGACY_LOADS = {
    'L2_0078': '5042e282bc67b411d6c2614ec45b730e79c1efb5554c65145fb2db1868216af4',
    'L2_0306': '1fb21a1c8312a864d84349552931e927236bb5404e1455a0ddac967220f46eb7',
    'L2_0528': 'f148070b65459271ec9e9337932d83d2c815996feaf7570e195daeaa0355b7da',
    'L2_0835': '53962e64893bc45ef07ecaf2fdf17bc8cc20640bd6baa510894713bc197db614',
    'L2_0887': '5245d687f02d0aa421366e2186072f1b74244798a69c33ee33cc1acd94ac1f75',
    'L2_1048': '9e2f91c311b020fc708ea8252a1ae86b8060be5673a0e5b3b8874b9c522c5a49',
}
LOAD_REF_KEYS = {'library', 'id', 'sha256'}
AMENDMENT_GLOB = 'PREREG_m1_entry_amendment_*.md'
# PREREG_m1_entry.md section 4 (copied, not re-derived): the pass rules of (b)
W_TOL = 1e-9                 # digest.TIERS['W'] across machines
REST64_TOL_MM = 1e-6         # digest.TIERS['rest64_mm'] across machines (e2lib's float64 rest, in mm)
REST32_ULP = 2               # digest.TIERS['float32'] across machines (SPEC W-1) ...
REST32_FLOOR_CM = 1e-7       # ... or within 1e-6 mm absolute (the rest64 tier), element by element
# The only things the authority reads from api.json (through scene_doc): the order in which mixes and summed deltas
# are applied. api.json is being edited for SPEC v3.4, so the ORDERS are pinned (PREREG 4.4 validity), not the file.
FACE_REGIONS_PIN = ['scalp', 'temples', 'back_of_head', 'forehead', 'brows', 'eyes', 'upper_cheeks', 'ears', 'nose',
                    'lower_cheeks', 'mouth', 'chin', 'jaw_under', 'neck', 'jaw_sides']
FACE_ADJUST_PIN = ['face.adjust_' + n for n in (
    'face_width_cheekbones', 'forehead_width', 'midcheek_width', 'jaw_width', 'chin_width', 'face_length',
    'forehead_height', 'chin_height', 'philtrum_length', 'nose_length', 'nose_width', 'nose_bridge_height',
    'nose_tip_projection', 'eye_spacing', 'eye_width', 'eye_height', 'mouth_width', 'upper_lip_height',
    'lower_lip_height', 'upper_lip_projection', 'chin_projection', 'brow_ridge_projection', 'brow_height',
    'cheek_projection', 'lip_fullness', 'eye_size', 'eye_height_in_head', 'eye_depth', 'eye_spread', 'eyeball_size',
    'ear_length', 'ear_protrusion', 'ear_height', 'ear_depth', 'occiput_projection', 'crown_height')]


def arg(argv, name, default=None):
    return argv[argv.index(name) + 1] if name in argv and argv.index(name) + 1 < len(argv) else default


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def md5_file(p):
    with open(p, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()


def log_md5(files, log_path):
    """Batch-1 rule: the analysis code's md5s go to a log BEFORE any detection. Returns the lines written."""
    t = time.strftime('%Y-%m-%d %H:%M:%S %Z')
    lines = [f'{t}  {md5_file(f)}  {os.path.relpath(f, ROOT) if f.startswith(ROOT) else f}' for f in files]
    with open(log_path, 'a') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)
    return lines


# ============================================================================================ states (laptop)
def states(argv):
    import random
    sys.path.insert(0, HERE)
    import m0_common as M          # sets the BLAS variables before numpy loads; the pinned authority
    import m0_face_test as F
    fa = M.face_authority()
    SD = M.SD
    feats = [n for n in SD.FACE_ADJUST if n[len('face.adjust_'):] in fa.controls()]
    presets = fa.presets()
    out = []

    def run(cells, mode='agent', load=None):
        s, b = M.new_server(mode=mode)
        if load:
            b.load_face(load)
        d = M.Driver(s)
        for c in cells:
            res, ok = d.cell(c)
            bad = [(n, r) for (n, _), r in zip(c, res) if 'error' in r]
            if bad:
                raise RuntimeError(f'a fixed state call was refused: {bad[:2]}')
        if b.update_face() is None:
            raise RuntimeError('a fixed state has no face')
        return fa.canonical(s.doc, b.gen)

    for f in LOAD_FACES:
        out.append({'id': f'L:{f}', 'fs': run([], mode='generator', load=f)})
    for i, f in enumerate(LOAD_FACES):
        cells = [[(feats[i % 6], {'delta_mm': 1.25}), (feats[(i + 7) % len(feats)], {'delta_mm': -0.6})]]
        out.append({'id': f'LE:{f}', 'fs': run(cells, mode='generator', load=f)})
    for k in range(6):
        start = [[('face.start_from', {})]]
        deltas = [(feats[(3 * k) % len(feats)], {'delta_mm': 1.5}), (feats[(3 * k + 5) % len(feats)],
                  {'delta_mm': -2.25}), (feats[(3 * k + 11) % len(feats)], {'delta_mm': 0.8})]
        fit = ('face.fit_measured', F.fit_args(random.Random(SEED + 101 + k)))
        mixes = [('face.mix_region', {'region': SD.FACE_REGIONS[(2 * k) % len(SD.FACE_REGIONS)],
                                      'preset': presets[(3 * k) % len(presets)], 'share': 0.35}),
                 ('face.mix_region', {'region': SD.FACE_REGIONS[(2 * k + 5) % len(SD.FACE_REGIONS)],
                                      'preset': presets[(3 * k + 13) % len(presets)], 'share': 0.6})]
        tag = f'S:{k}'
        out.append({'id': f'{tag}', 'fs': run(start)})
        out.append({'id': f'{tag}+d', 'fs': run(start + [deltas])})
        out.append({'id': f'{tag}+fit', 'fs': run(start + [[fit]])})
        out.append({'id': f'{tag}+fit+mix+d', 'fs': run(start + [[fit], mixes + deltas])})
    rng = random.Random(SEED)
    n_face = 0
    for j in range(N_SEQ):
        s, b = M.new_server()
        d = M.Driver(s)
        for c in F.random_cells(rng, fa, with_fit=(j % 4 == 0)):
            d.cell(c)
        if b.update_face() is None:
            continue
        out.append({'id': f'R:{j:03d}', 'fs': fa.canonical(s.doc, b.gen)})
        n_face += 1
    blocks = {}
    for st in out:
        blocks[st['id'].split(':')[0]] = blocks.get(st['id'].split(':')[0], 0) + 1
    n_fit = sum(1 for st in out if st['fs'].get('fit'))
    doc = {'what': 'M1 entry gate (b): fixed canonical face states (PREREG_m1_entry.md section 4)', 'seed': SEED,
           'n_sequences': N_SEQ, 'blocks': blocks, 'n_with_fit': n_fit, 'states': out}
    p = arg(argv, '--out')
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    with open(p, 'w') as fh:
        json.dump(doc, fh, sort_keys=True, indent=0)
    print(json.dumps({'states': len(out), 'blocks': blocks, 'with_fit': n_fit, 'sha256': sha256_file(p)}))


# ============================================================================================ dump (any machine)
def _cpu():
    model, flags = None, set()
    try:
        with open('/proc/cpuinfo') as f:
            for ln in f:
                if model is None and ln.startswith('model name'):
                    model = ln.split(':', 1)[1].strip()
                elif not flags and ln.startswith('flags'):
                    flags = set(ln.split(':', 1)[1].split())
    except OSError:
        pass
    keep = sorted(x for x in flags if x in ('sse4_2', 'avx', 'avx2', 'fma', 'f16c') or x.startswith(('avx512', 'amx')))
    cg = None
    try:
        cg = open('/sys/fs/cgroup/cpu.max').read().strip()
    except OSError:
        pass
    return {'model': model, 'simd_flags': keep, 'nproc': os.cpu_count(), 'cgroup_cpu_max': cg}


def machine_record(B, np):
    import platform
    rt = B.blas_runtime()
    so = None
    if rt.get('lib'):
        with open('/proc/self/maps') as f:
            so = next((ln.split(None, 5)[5].strip() for ln in f if len(ln.split(None, 5)) == 6 and
                       os.path.basename(ln.split(None, 5)[5].strip()) == rt['lib']), None)
    cfg = np.show_config(mode='dicts')
    core = getattr(getattr(getattr(np, '_core', None), '_multiarray_umath', None), '__file__', None)
    return {'cpu': _cpu(), 'python': sys.version.split()[0], 'python_impl': sys.implementation.name,
            'sum_compensated': sum([0.1] * 10) == 1.0,    # builtins.sum: compensated from 3.12 on (PREREG 4.5)
            'platform': platform.platform(),
            'numpy': np.__version__, 'numpy_dir': os.path.dirname(np.__file__),
            'numpy_simd': cfg.get('SIMD Extensions'), 'openblas_build': cfg['Build Dependencies']['blas'].get('version'),
            'openblas_live': rt, 'openblas_so_sha256': sha256_file(so) if so else None,
            'numpy_core_so_sha256': sha256_file(core) if core else None,
            'env': {k: os.environ.get(k) for k in BLAS_ENV + KERNEL_ENV}, 'pins': B.pin_problems(),
            'hostname_hash': hashlib.sha256(platform.node().encode()).hexdigest()[:12]}


def legacy_load(load, state_path):
    """Amendment A2's shim for one state's 'load': (the load to evaluate, the conversion record or None).
    None stays None; a canonical ref {library, id, sha256} is returned UNCHANGED (never rewritten); a plain id is
    converted only if it is one of LEGACY_LOADS and its state.json (state_path(id), the file the authority reads) still
    hashes as pinned. Anything else is refused (SystemExit)."""
    if load is None:
        return None, None
    if isinstance(load, dict):
        if set(load) != LOAD_REF_KEYS:
            raise SystemExit(f'refused: a load of unknown form {str(load)[:80]}')
        return load, None
    if not isinstance(load, str):
        raise SystemExit(f'refused: a load of unknown form {str(load)[:80]}')
    if load not in LEGACY_LOADS:
        raise SystemExit(f'refused: plain load id {load[:40]!r} is not one of the six of amendment A2')
    got = sha256_file(state_path(load))
    if got != LEGACY_LOADS[load]:
        raise SystemExit(f'refused: {LEGACY_LIBRARY}/{load} state.json has sha256 {got[:16]}, not the pinned '
                         f'{LEGACY_LOADS[load][:16]}')
    return {'library': LEGACY_LIBRARY, 'id': load, 'sha256': got}, {'id': load, 'library': LEGACY_LIBRARY, 'sha256': got}


def lr_sum(iterable, /, start=0):
    """builtins.sum without compensation: start + x0 + x1 + ... left to right (CPython 3.11 and older)."""
    total = start
    for x in iterable:
        total = total + x
    return total


def dump(argv):
    mode = arg(argv, '--builtins-sum', 'builtin')
    if mode not in ('builtin', 'lr'):
        raise SystemExit('--builtins-sum builtin|lr')
    if mode == 'lr':                                        # before anything of the authority is imported
        import builtins
        builtins.sum = lr_sum
    for k in BLAS_ENV:                                      # one BLAS thread, set before numpy loads (S55)
        os.environ[k] = '1'
    set_kernel = {k: os.environ[k] for k in KERNEL_ENV if os.environ.get(k)}
    if set_kernel:
        raise SystemExit(f'the gate measures the machine\'s own kernel choice: unset {sorted(set_kernel)}')
    nd = arg(argv, '--numpy-dir')
    if nd:
        sys.path.insert(0, os.path.abspath(nd))
    import numpy as np
    if nd and not os.path.abspath(np.__file__).startswith(os.path.abspath(nd) + os.sep):
        raise SystemExit(f'numpy came from {np.__file__}, not from --numpy-dir {nd}')
    sys.path.insert(0, SS)
    import backend as B
    fa = B.FaceAuthority()                                  # refuses an unpinned build or a live thread count != 1
    sp = arg(argv, '--states')
    doc = json.load(open(sp))
    ids, Ws, R32, R64, secs = [], [], [], [], []
    t0 = time.time()
    started = time.strftime('%Y-%m-%d %H:%M:%S %Z')
    state_path = fa.libs.library(LEGACY_LIBRARY).state_path
    converted = {}
    for st in doc['states']:
        fa._cache.clear()                                   # every state evaluated from scratch
        t = time.time()
        fs = st['fs']
        load, conv = legacy_load(fs.get('load'), state_path)    # amendment A2: the six plain ids, closed map
        if conv is not None:
            fs = dict(fs, load=load)
            converted.setdefault(conv['id'], dict(conv, states=[]))['states'].append(st['id'])
        ev = fa.evaluate(fs)
        if ev is None:
            raise SystemExit(f'{st["id"]}: no face')
        ids.append(st['id'])
        Ws.append(np.asarray(ev.W, np.float64))
        R32.append(np.ascontiguousarray(ev.rest, np.float32))
        R64.append(np.asarray(fa.rest64(ev), np.float64))
        secs.append(round(time.time() - t, 3))
    rec = machine_record(B, np)
    rec['pins_at_start'] = fa.unpinned
    rec['builtins_sum'] = mode
    rec['legacy_loads'] = {'library': LEGACY_LIBRARY, 'n_states': sum(len(v['states']) for v in converted.values()),
                           'faces': {k: converted[k] for k in sorted(converted)}}
    rec['face_orders'] = {'regions': list(B.SD.FACE_REGIONS), 'adjust': list(B.SD.FACE_ADJUST)}
    import fit_measured as FMX
    data = [os.path.join(fa.lib, 'face_model_presets.npz'), os.path.join(fa.lib, 'identities', 'topology_lod0.npz'),
            os.path.join(fa.lib, 'identities', 'identity_index.json'), FMX.E9_SUMMARY] + \
        [os.path.join(fa.e2out, f) for f in ('pool_cache.npz', 'controls.npz', 'controls_anchored.npz',
                                             'representation.json')] + \
        [os.path.join(fa.lib, 'identities', 'L2', f, 'state.json') for f in LOAD_FACES]
    code = sorted({os.path.realpath(m.__file__) for m in list(sys.modules.values())
                   if getattr(m, '__file__', None) and os.path.realpath(m.__file__).startswith(os.path.realpath(ROOT))})
    rec.update(started=started, seconds=round(time.time() - t0, 1), per_state_s={'max': max(secs), 'sum': sum(secs)},
               states_file=os.path.basename(sp), states_sha256=sha256_file(sp), n_states=len(ids),
               data_sha256={os.path.basename(os.path.dirname(p)) + '/' + os.path.basename(p) if p.endswith('state.json')
                            else os.path.basename(p): sha256_file(p) for p in data},
               code_sha256={os.path.relpath(p, os.path.realpath(ROOT)): sha256_file(p) for p in code},
               frozen_basis_sha256=sha256_file(os.path.join(ROOT, 'design', 'primitives', 'frozen',
                                                            'e2_zero_sum_basis_28.npy')))
    out = arg(argv, '--out')
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.savez(out, ids=np.array(ids), W=np.stack(Ws), R32=np.stack(R32), R64=np.stack(R64), meta=np.array(json.dumps(rec)))
    with open(out[:-4] + '_machine.json', 'w') as fh:
        json.dump(rec, fh, indent=1)
    print(json.dumps({'n': len(ids), 'seconds': rec['seconds'], 'cpu': rec['cpu']['model'], 'numpy': rec['numpy'],
                      'core': rec['openblas_live'].get('core'), 'threads': rec['openblas_live'].get('threads'),
                      'pins': rec['pins'], 'sha256': sha256_file(out)}))


# ============================================================================================ compare
def compare(argv):
    out = arg(argv, '--out')
    od = os.path.dirname(os.path.abspath(out))
    os.makedirs(od, exist_ok=True)
    log_md5([os.path.abspath(__file__), os.path.join(SS, 'digest.py')], os.path.join(od, 'analysis_md5.log'))
    for k in BLAS_ENV:
        os.environ[k] = '1'
    import numpy as np
    sys.path.insert(0, SS)
    import digest as DG
    t = DG.TIERS
    if (t['W']['cross_abs'], t['rest64_mm']['cross_abs'], t['float32']['cross_ulp']) != (W_TOL, REST64_TOL_MM, REST32_ULP):
        raise SystemExit(f'digest.TIERS differ from the pre-registered rules: {t}')
    A, Bx = np.load(arg(argv, '--ref'), allow_pickle=False), np.load(arg(argv, '--box'), allow_pickle=False)
    ma, mb = json.loads(str(A['meta'])), json.loads(str(Bx['meta']))
    res = {'prereg': 'scene_server/tests/PREREG_m1_entry.md',
           'prereg_sha256': sha256_file(PREREG) if os.path.isfile(PREREG) else None,
           'amendments_sha256': {os.path.basename(p): sha256_file(p)
                                 for p in sorted(glob.glob(os.path.join(HERE, AMENDMENT_GLOB)))},
           'rules': {'W_max_abs': W_TOL, 'rest64_max_mm': REST64_TOL_MM, 'rest32': f'<= {REST32_ULP} ulp or <= '
                     f'{REST32_FLOOR_CM} cm (1e-6 mm) absolute, element by element'},
           'laptop': {k: v for k, v in ma.items() if k not in ('code_sha256',)},
           'box': {k: v for k, v in mb.items() if k not in ('code_sha256',)}, 'checks': {}}
    ids_a, ids_b = [str(x) for x in A['ids']], [str(x) for x in Bx['ids']]
    c = res['checks']
    c['same_states'] = ids_a == ids_b and ma['states_sha256'] == mb['states_sha256']
    c['both_pinned'] = ma['pins'] == [] and mb['pins'] == [] and ma['pins_at_start'] == [] and mb['pins_at_start'] == []
    c['same_data'] = ma['data_sha256'] == mb['data_sha256'] and ma['frozen_basis_sha256'] == mb['frozen_basis_sha256']
    pinned_orders = {'regions': FACE_REGIONS_PIN, 'adjust': FACE_ADJUST_PIN}
    c['face_orders_pinned'] = ma.get('face_orders') == pinned_orders and mb.get('face_orders') == pinned_orders
    c['python_3_12'] = all(m.get('python_impl') == 'cpython' and str(m.get('python', '')).startswith('3.12.') and
                           m.get('sum_compensated') is True for m in (ma, mb))       # PREREG 4.5
    c['same_numpy_binaries'] = all(ma.get(k) is not None and ma.get(k) == mb.get(k)
                                   for k in ('openblas_so_sha256', 'numpy_core_so_sha256'))
    c['code_differs'] = sorted(k for k in set(ma['code_sha256']) | set(mb['code_sha256'])
                               if ma['code_sha256'].get(k) != mb['code_sha256'].get(k))
    c['code_same'] = all(k in CODE_UNPINNED for k in c['code_differs'])     # PREREG 4.4 validity
    per, worst = [], {'W': (0.0, None), 'rest64_mm': (0.0, None), 'rest32_ulp': (0, None), 'rest32_cm': (0.0, None)}
    over2 = []
    ulp_hist = {'0': 0, '1': 0, '2': 0, '3-9': 0, '>=10': 0}
    n_ok = {'W': 0, 'rest64': 0, 'rest32': 0, 'rest32_plain_2ulp': 0}
    eq = {'W': 0, 'rest32': 0}
    if c['same_states']:
        WA, WB, R64A, R64B, R32A, R32B = A['W'], Bx['W'], A['R64'], Bx['R64'], A['R32'], Bx['R32']   # read once
        for i, sid in enumerate(ids_a):
            wa, wb = WA[i], WB[i]
            w = DG.check('W', wa, wb, same_box=False)
            r64 = DG.check('rest64_mm', R64A[i] * 10.0, R64B[i] * 10.0, same_box=False)
            a32, b32 = R32A[i], R32B[i]
            plain = DG.check('float32', a32, b32, same_box=False)
            u = DG.ulp_distance_f32(a32, b32)
            d = np.abs(a32.astype(np.float64) - b32.astype(np.float64))
            ok32 = bool(np.all((u <= REST32_ULP) | (d <= REST32_FLOOR_CM)))
            for key, cond in (('0', u == 0), ('1', u == 1), ('2', u == 2), ('3-9', (u >= 3) & (u <= 9)), ('>=10', u >= 10)):
                ulp_hist[key] += int(np.count_nonzero(cond))
            bad = np.argwhere(u > REST32_ULP)
            for v, ax in bad[:max(0, 20 - len(over2))]:
                over2.append({'state': sid, 'vertex': int(v), 'axis': int(ax), 'ulp': int(u[v, ax]),
                              'abs_cm': float(d[v, ax]), 'value_cm': float(a32[v, ax])})
            row = {'id': sid, 'W_max': w['max_abs'], 'W_ok': w['ok'], 'W_equal_bytes': wa.tobytes() == wb.tobytes(),
                   'rest64_max_mm': r64['max_abs'], 'rest64_ok': r64['ok'], 'rest32_max_ulp': int(u.max()),
                   'rest32_max_cm': float(d.max()), 'rest32_n_over_2ulp': int(np.count_nonzero(u > REST32_ULP)),
                   'rest32_ok': ok32, 'rest32_plain_2ulp_ok': plain['ok'], 'rest32_equal_bytes': a32.tobytes() == b32.tobytes()}
            per.append(row)
            n_ok['W'] += row['W_ok']
            n_ok['rest64'] += row['rest64_ok']
            n_ok['rest32'] += row['rest32_ok']
            n_ok['rest32_plain_2ulp'] += row['rest32_plain_2ulp_ok']
            eq['W'] += row['W_equal_bytes']
            eq['rest32'] += row['rest32_equal_bytes']
            for k, v in (('W', row['W_max']), ('rest64_mm', row['rest64_max_mm']), ('rest32_ulp', row['rest32_max_ulp']),
                         ('rest32_cm', row['rest32_max_cm'])):
                if v > worst[k][0]:
                    worst[k] = (v, sid)
    n = len(per)
    res.update(n_states=n, n_ok=n_ok, n_equal_bytes=eq, worst=worst, rest32_ulp_histogram=ulp_hist,
               rest32_over_2ulp_first20=over2, per_state=per)
    res['b1_W'] = c['same_states'] and n > 0 and n_ok['W'] == n
    res['b2_rest64'] = c['same_states'] and n > 0 and n_ok['rest64'] == n
    res['b3_rest32'] = c['same_states'] and n > 0 and n_ok['rest32'] == n
    res['report_rest32_plain_2ulp'] = c['same_states'] and n > 0 and n_ok['rest32_plain_2ulp'] == n
    res['valid'] = bool(c['same_states'] and c['both_pinned'] and c['same_data'] and c['face_orders_pinned']
                        and c['python_3_12'] and c['same_numpy_binaries'] and c['code_same'])
    res['pass'] = bool(res['b1_W'] and res['b2_rest64'] and res['b3_rest32'] and res['valid'])
    with open(out, 'w') as fh:
        json.dump(res, fh, indent=1, default=str)
    print(json.dumps({'n_states': n, 'n_ok': n_ok, 'n_equal_bytes': eq, 'worst': worst, 'ulp_hist': ulp_hist,
                      'checks': c, 'laptop': [ma['cpu']['model'], ma['numpy'], ma['openblas_live'].get('core')],
                      'box': [mb['cpu']['model'], mb['numpy'], mb['openblas_live'].get('core')]}, default=str), flush=True)
    print('@@M1_WCROSS@@', 'PASS' if res['pass'] else 'FAIL', flush=True)
    return 0 if res['pass'] else 1


# ============================================================================================ same (one machine)
def same(argv):
    """Amendment A1: two laptop dumps of the same states (builtins.sum as built in, and forced left to right) must hold
    the same W, float32 rest and float64 rest bytes in every state. Writes --out (json); exit 0 only if all are equal."""
    import numpy as np
    pa, pb, out = arg(argv, '--a'), arg(argv, '--b'), arg(argv, '--out')
    A, Bx = np.load(pa, allow_pickle=False), np.load(pb, allow_pickle=False)
    ma, mb = json.loads(str(A['meta'])), json.loads(str(Bx['meta']))
    ids_a, ids_b = [str(x) for x in A['ids']], [str(x) for x in Bx['ids']]
    # which builds (M2): --a the normal build, --b the plain (forced left-to-right) build
    if (ma.get('builtins_sum'), ma.get('sum_compensated')) != ('builtin', True):
        raise SystemExit(f'refused: --a must be the normal build (builtins_sum builtin, sum_compensated True), not '
                         f'{ma.get("builtins_sum")!r} / {ma.get("sum_compensated")!r}')
    if (mb.get('builtins_sum'), mb.get('sum_compensated')) != ('lr', False):
        raise SystemExit(f'refused: --b must be the plain build (builtins_sum lr, sum_compensated False), not '
                         f'{mb.get("builtins_sum")!r} / {mb.get("sum_compensated")!r}')
    if not ids_a or not ids_b:                                                    # N2
        raise SystemExit(f'refused: a dump with no states ({len(ids_a)} and {len(ids_b)})')
    if not ma.get('states_sha256') or not mb.get('states_sha256'):
        raise SystemExit('refused: a dump without states_sha256')
    res = {'what': 'm1_wcross same (amendment A1: the double laptop build)',
           'a': {'file': os.path.basename(pa), 'sha256': sha256_file(pa), 'builtins_sum': ma.get('builtins_sum'),
                 'sum_compensated': ma.get('sum_compensated'), 'python': ma.get('python'), 'pins': ma.get('pins')},
           'b': {'file': os.path.basename(pb), 'sha256': sha256_file(pb), 'builtins_sum': mb.get('builtins_sum'),
                 'sum_compensated': mb.get('sum_compensated'), 'python': mb.get('python'), 'pins': mb.get('pins')},
           'same_states': ids_a == ids_b and ma.get('states_sha256') == mb.get('states_sha256'),
           'same_code': ma.get('code_sha256') == mb.get('code_sha256'), 'n_states': len(ids_a), 'arrays': {}}
    for k in ('W', 'R32', 'R64'):
        a, b = A[k], Bx[k]
        if not res['same_states'] or a.shape != b.shape or a.dtype != b.dtype:
            res['arrays'][k] = {'equal_states': 0, 'all_equal': False, 'why': f'{a.shape} {a.dtype} vs {b.shape} {b.dtype}'}
            continue
        eq = [a[i].tobytes() == b[i].tobytes() for i in range(len(a))]
        res['arrays'][k] = {'equal_states': int(sum(eq)), 'all_equal': all(eq) and a.tobytes() == b.tobytes(),
                            'first_differing': [ids_a[i] for i, e in enumerate(eq) if not e][:10],
                            'max_abs': float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max()) if a.size else 0.0}
    res['pass'] = bool(res['same_states'] and res['same_code'] and all(v['all_equal'] for v in res['arrays'].values()))
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, 'w') as fh:
            json.dump(res, fh, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'what'}), flush=True)
    print('@@M1_WCROSS_SAME@@', 'EQUAL' if res['pass'] else 'DIFFER', flush=True)
    return 0 if res['pass'] else 1


if __name__ == '__main__':
    av = sys.argv[1:]
    what = av[0] if av else ''
    if what == 'states':
        states(av)
    elif what == 'dump':
        dump(av)
    elif what == 'compare':
        sys.exit(compare(av))
    elif what == 'same':
        sys.exit(same(av))
    else:
        print(__doc__)
        sys.exit(1)
