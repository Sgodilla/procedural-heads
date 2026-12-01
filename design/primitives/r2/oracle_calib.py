"""Shared fits and helpers of oracle_r2's two real-server scripts (package R2h-a, fix round 1 after the 11:38 review):
oracle_noise_calib.py (the printed-noise constants, re-ruled SHOULD 12) and oracle_conventions.py (MUST 2). Pure.

Fits (each on dev faces; x = the known set value, y = the measured value):
  offset           y = c_face + x            residual r = (y - x) - mean_face(y - x); dof n - 1 per face
  offset_circular  the same on the circle    (angles folded to [-180, 180) about the face's circular mean)
  linear           y = a_face + b_face x     least squares per face; dof n - 2 per face
  linear_circular  the same on the circle    (y unwrapped about the face's circular mean first)
  cuberoot_gain    y = A_face g^(1/3) + C_face   (fix1d, the sclera ruling of 16 Nov: a linear-light gain g on the
                                             sclera pixels moves their L* as L = (L0 + 16) g^(1/3) - 16, so dL to a
                                             fixed reference is A g^(1/3) + C with A = L0 + 16, C = -16 - L_ref);
                                             least squares in g^(1/3); dof n - 2 per face, as linear
  pooled_slope     y = c_face + b x          one slope over all faces (x and y centred per face): b, its se from the
                                             residuals, dof N - F - 1
  face_slopes      each face's own least-squares slope (the conventions sign check: every face, not the pool)
The pooled residual sd = sqrt(sum r^2 / sum dof) over the faces. sclera_models() fits the sclera sweep both ways and
names the better fit (report-only in R3a: the oracle's sclera step stays linear).
provenance() (S2 of the fix1b check) records what a result measured: the tree's HEAD and dirty flag, api.json's
sha256, the sha256 of every file MEASURE_MODULES matches (the measures and the prims the preflights call) and the
Blender version. The PREREG_R3a pin step compares them with the running tree (that comparison is the coordinator's).
N-c of the fix1c check (fix1d): collect() takes the provenance before a run's first measurement and after its last,
and provenance_changes() names what differs; a run with any change is refused (its result cannot be pinned).
ended() fails a preflight cell closed (fix1d): a refused cell, or a note that an argument was clamped.
"""
import glob
import hashlib
import json
import math
import os
import re
import subprocess

REFUSED_IDS = re.compile(r'gen0[0-4][0-9]|eval', re.I)       # never eval_people, never the test people gen000-gen049
OUT_ROOT = '/data/chargen_data/agent_tmp/'                  # renders are MetaHuman-derived: results go on D:


def fold(a):
    return (a + 180.0) % 360.0 - 180.0


def refused_ids(ids):
    return [i for i in ids if REFUSED_IDS.search(str(i))]


def finite_pairs(xs, ys):
    return [(float(x), float(y)) for x, y in zip(xs, ys)
            if isinstance(y, (int, float)) and not isinstance(y, bool) and math.isfinite(y)]


def residuals(xs, ys, model):
    """(residuals, dof) of one face's measured ys against the known xs under model."""
    p = finite_pairs(xs, ys)
    n = len(p)
    if model in ('offset', 'offset_circular'):
        if n < 2:
            return [], 0
        if model == 'offset':
            d = [y - x for x, y in p]
            c = sum(d) / n
            return [v - c for v in d], n - 1
        d = [fold(y - x) for x, y in p]
        c = math.degrees(math.atan2(sum(math.sin(math.radians(v)) for v in d),
                                    sum(math.cos(math.radians(v)) for v in d)))
        return [fold(v - c) for v in d], n - 1
    if model == 'linear_circular':
        c = math.degrees(math.atan2(sum(math.sin(math.radians(y)) for _, y in p),
                                    sum(math.cos(math.radians(y)) for _, y in p)))
        return residuals([x for x, _ in p], [c + fold(y - c) for _, y in p], 'linear')
    if model == 'cuberoot_gain':
        if any(x <= 0 for x, _ in p):
            return [], 0
        return residuals([x ** (1.0 / 3.0) for x, _ in p], [y for _, y in p], 'linear')
    if model == 'linear':
        if n < 3:
            return [], 0
        mx, my = sum(x for x, _ in p) / n, sum(y for _, y in p) / n
        sxx = sum((x - mx) ** 2 for x, _ in p)
        if sxx == 0:
            return [], 0
        b = sum((x - mx) * (y - my) for x, y in p) / sxx
        return [(y - my) - b * (x - mx) for x, y in p], n - 2
    raise ValueError(f'model {model!r}')


def pooled_sd(per_face, model):
    """per_face: {face: (xs, ys)}. Returns {'pooled_sd', 'dof', 'per_face': {face: sd or None}, 'degenerate'}."""
    ss, dof, per = 0.0, 0, {}
    for face, (xs, ys) in sorted(per_face.items()):
        r, k = residuals(xs, ys, model)
        per[face] = math.sqrt(sum(v * v for v in r) / k) if k else None
        ss += sum(v * v for v in r)
        dof += k
    sd = math.sqrt(ss / dof) if dof else None
    return {'pooled_sd': sd, 'dof': dof, 'per_face': per, 'model': model, 'degenerate': sd is not None and sd == 0.0}


def pooled_slope(per_face):
    """per_face: {face: (xs, ys)}: one slope with per-face intercepts. Returns {'slope', 'se', 'dof', 'n'} (slope None
    when x does not vary; se None without residual dof)."""
    sxy = sxx = 0.0
    cen = []
    for xs, ys in per_face.values():
        p = finite_pairs(xs, ys)
        if len(p) < 2:
            continue
        mx, my = sum(x for x, _ in p) / len(p), sum(y for _, y in p) / len(p)
        c = [(x - mx, y - my) for x, y in p]
        cen.append(c)
        sxy += sum(a * b for a, b in c)
        sxx += sum(a * a for a, _ in c)
    n = sum(len(c) for c in cen)
    if not sxx:
        return {'slope': None, 'se': None, 'dof': 0, 'n': n}
    b = sxy / sxx
    dof = n - len(cen) - 1
    ss = sum((y - b * x) ** 2 for c in cen for x, y in c)
    se = math.sqrt(ss / dof / sxx) if dof > 0 else None
    return {'slope': b, 'se': se, 'dof': dof, 'n': n}


def line_fit(xs, ys):
    """(intercept, slope) of the least-squares line of y on x over the finite points, or None (fewer than 2 points
    or x constant)."""
    p = finite_pairs(xs, ys)
    if len(p) < 2:
        return None
    mx, my = sum(x for x, _ in p) / len(p), sum(y for _, y in p) / len(p)
    sxx = sum((x - mx) ** 2 for x, _ in p)
    if not sxx:
        return None
    b = sum((x - mx) * (y - my) for x, y in p) / sxx
    return my - b * mx, b


LAB_OFFSET = 16.0                    # CIELAB: L* = 116 f(Y / Yn) - 16 (a definition, not a measured value)


def sclera_models(per_face):
    """Item 1 of the sclera ruling: the sclera sweep ({face: (gains, dL)}) under the linear model and the
    cube-root model, each with its pooled residual sd; per face the cube-root fit's A, C and L0 = A - 16; better_fit
    = 'cuberoot_gain' when its pooled residual sd is not worse than the linear one's (else 'linear'; 'none' when
    either has no residual dof)."""
    lin, cub = pooled_sd(per_face, 'linear'), pooled_sd(per_face, 'cuberoot_gain')
    fits = {}
    for face, (xs, ys) in sorted(per_face.items()):
        p = finite_pairs(xs, ys)
        f = line_fit([x ** (1.0 / 3.0) for x, _ in p], [y for _, y in p]) if all(x > 0 for x, _ in p) else None
        fits[face] = None if f is None else {'A': f[1], 'C': f[0], 'L0': f[1] - LAB_OFFSET}
    if lin['pooled_sd'] is None or cub['pooled_sd'] is None:
        better = 'none'
    else:
        better = 'cuberoot_gain' if cub['pooled_sd'] <= lin['pooled_sd'] else 'linear'
    return {'linear': lin, 'cuberoot_gain': dict(cub, fits=fits), 'better_fit': better}


def face_slopes(per_face):
    """{face: its own least-squares slope of y on x, or None (fewer than 2 finite points, or x constant)}."""
    out = {}
    for face, (xs, ys) in per_face.items():
        p = finite_pairs(xs, ys)
        mx = sum(x for x, _ in p) / len(p) if p else 0.0
        sxx = sum((x - mx) ** 2 for x, _ in p)
        out[face] = (sum((x - mx) * y for x, y in p) / sxx) if len(p) >= 2 and sxx else None
    return out


def out_dir(path):
    out = os.path.abspath(path)
    if not out.startswith(OUT_ROOT):
        raise SystemExit(f'--out must be under {OUT_ROOT} (renders are MetaHuman-derived)')
    return out


API_JSON = 'design/primitives/api.json'
MEASURE_MODULES = (   # N-c (fix1d): globs over the tree, expanded sorted when provenance() runs
    'design/primitives/proto/server.py', 'design/primitives/proto/scene_doc.py', 'design/primitives/dsl.py',
    'design/primitives/proto/chargen/*.py',          # the kernel's prims and measures (camera, env, eyes, skin, face)
    'design/primitives/proto/chargen/skills/light.py', 'design/primitives/serverlib/fit_measured.py',
    'scene_server/backend.py', 'scene_server/worker.py', 'scene_server/episode.py',
    'scene_server/prim/*.py',                        # the real server's face, eyes and skin parts
    'scene_server/measure/*.py', 'scene_server/measure/data/*',   # the measures (shape, colour, lab ...) and data
    'mh_env/*.py')                                   # set_hdri, the light and the camera's env (P3)


def file_sha256(path):
    """sha256 of a file, or None if it is missing."""
    try:
        with open(path, 'rb') as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return None


def measured_files(root):
    """{tree path: sha256} of every file MEASURE_MODULES matches under root, and {pattern: None} for a pattern that
    matches nothing (recorded, so a file that appears later is a change)."""
    out = {}
    for pat in MEASURE_MODULES:
        hits = sorted(h for h in glob.glob(os.path.join(root, pat)) if os.path.isfile(h))
        if not hits:
            out[pat] = None
        for h in hits:
            out[os.path.relpath(h, root)] = file_sha256(h)
    return out


def provenance(root, blender=None):
    """S2: what a real-server result measured. root: the tree the server runs from; blender: its Blender binary (None
    if unknown: recorded as None, never guessed)."""
    env = dict(os.environ, GIT_OPTIONAL_LOCKS='0')

    def git(*a):
        r = subprocess.run(['git', '-C', root, *a], capture_output=True, text=True, env=env, timeout=120)
        return r.stdout.strip() if r.returncode == 0 else None
    status = git('status', '--porcelain', '--untracked-files=all')
    version = None
    if blender:
        try:
            r = subprocess.run([blender, '--version'], capture_output=True, text=True, timeout=120)
            version = (r.stdout.splitlines() or [None])[0] if r.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            version = None
    return {'head': git('rev-parse', 'HEAD'), 'dirty': None if status is None else bool(status),
            'dirty_paths': None if status is None else len(status.splitlines()),
            'api_json_sha256': file_sha256(os.path.join(root, API_JSON)),
            'measure_module_sha256': measured_files(root), 'blender_version': version}


def provenance_changes(start, end):
    """N-c (fix1d): what differs between the provenance taken at a run's start and at its end ([] = nothing): a
    measured file by its path, any other field by its key."""
    if not (isinstance(start, dict) and isinstance(end, dict)):
        return ['provenance missing']
    out = []
    for k in sorted(set(start) | set(end)):
        a, b = start.get(k), end.get(k)
        if k == 'measure_module_sha256' and isinstance(a, dict) and isinstance(b, dict):
            out += [f'{k}: {m}' for m in sorted(set(a) | set(b)) if a.get(m, 'absent') != b.get(m, 'absent')]
        elif a != b:
            out.append(k)
    return out


def collect(items, measure, prov):
    """N-c (fix1d): ({item: measure(item)}, the provenance before the first measurement, the provenance after the
    last)."""
    start = prov()
    out = {it: measure(it) for it in items}
    return out, start, prov()


CLAMP_NOTE = ' clamped to '         # dsl.check_value's and the face sum's note: the value set is not the one asked


def ended(reply, what):
    """fix1d: a preflight cell's end reply, failed closed: a refused (undone) cell, or a note that an argument was
    clamped (the measurement would be recorded against a value that was never set), raises."""
    if not isinstance(reply, dict):
        raise RuntimeError(f'{what}: no end reply')
    if reply.get('refused'):
        raise RuntimeError(f'{what}: the cell was refused')
    clamped = [str(n) for n in reply.get('notes') or [] if CLAMP_NOTE in str(n)]
    if clamped:
        raise RuntimeError(f'{what}: an argument was clamped ({clamped[0][:160]})')
    return reply


def write_result(out_dir_, name, payload):
    """The result JSON (sorted keys, fixed separators) and its sha256 (the value oracle_tables.SOURCES pins)."""
    data = json.dumps(payload, sort_keys=True, indent=1, separators=(',', ': ')).encode()
    path = os.path.join(out_dir_, name)
    with open(path, 'wb') as f:
        f.write(data)
    sha = hashlib.sha256(data).hexdigest()
    with open(path + '.sha256', 'w') as f:
        f.write(f'{sha}  {name}\n')
    return path, sha


def ok(reply, what):
    if not isinstance(reply, dict) or 'error' in reply:
        raise RuntimeError(f'{what}: {(reply or {}).get("error")}')
    return reply['ok']


def load_r2(here):
    """The r2 package as oracle_dev loads it (for a script run by path)."""
    import importlib
    import importlib.util
    import sys
    if 'r2' not in sys.modules:
        spec = importlib.util.spec_from_file_location('r2', os.path.join(here, '__init__.py'),
                                                      submodule_search_locations=[here])
        mod = importlib.util.module_from_spec(spec)
        sys.modules['r2'] = mod
        spec.loader.exec_module(mod)
    return importlib.import_module


def r3a_stage_face(root, stage_root, face):
    """(auth, sha256, refs, char_calls) for one G14-PASS face in a staged R3a folder (dev split only)."""
    import sys
    if root not in sys.path:
        sys.path.insert(0, root)
    from runner import r3a_faces as RF, r3a_gate as RG
    sroot = os.path.abspath(stage_root)
    with open(os.path.join(sroot, 'stage.json'), encoding='utf-8') as f:
        st = json.load(f)
    block = st['block']
    blk_dir = os.path.join(sroot, st['block_rel'])
    with open(os.path.join(sroot, st['target_table']['rel']), encoding='utf-8') as f:
        tt = json.load(f)
    rows = {r['person_id']: r for r in tt['rows']}
    if face not in rows or face not in st['released']:
        raise RuntimeError(f'{face}: not released in {sroot}')
    row = rows[face]
    t_rel, r_rel = st['gates']['people']['table'], st['gates']['people']['report']
    gate = RG.Gate(os.path.join(sroot, t_rel), st['files'][t_rel], os.path.join(sroot, r_rel), st['files'][r_rel])
    pt_rel, pr_rel = st['gates']['pool']['table'], st['gates']['pool']['report']
    pt_path = os.path.join(sroot, pt_rel)
    pool_gate = RG.Gate(pt_path, st['files'][pt_rel], os.path.join(sroot, pr_rel), st['files'][pr_rel])
    with open(pt_path, encoding='utf-8') as f:
        pool_row = json.loads(next(line for line in f if line.strip()))
    pool_rel = st['pool_mean']
    sha = row['face']['face_state_sha256']
    registry = {
        RF.POOL_MEAN_FACE: {'path': os.path.join(sroot, pool_rel), 'sha256': st['files'][pool_rel],
                            'recipe_sha256': pool_row['recipe_sha256']},
        face: {'path': os.path.join(blk_dir, row['state_file']['path']), 'sha256': sha,
               'recipe_sha256': row['recipe_sha256'], 'block': block},
    }
    auth = RF.authority_class()(registry, gates={'pool_mean': pool_gate, 'person': gate})
    shots = {}
    with open(os.path.join(sroot, st['shot_records']['rel']), encoding='utf-8') as f:
        for line in f:
            if line.strip():
                sr = json.loads(line)
                shots[sr['image_sha256']] = sr['record']
    refs = [{'image_id': r['image_id'], 'view': r['view'], 'size': list(r['size']),
             'file': os.path.join(sroot, r['file']), 'image_sha256': r['image_sha256'],
             'shot': shots[r['image_sha256']]} for r in st['released'][face]]
    skip = {'skin.set_tone_offset', 'eyes.set_sclera_brightness'}
    char_calls = [(c['name'], dict(c['args'])) for c in row['character'] if c['name'] not in skip]
    return auth, sha, refs, char_calls
