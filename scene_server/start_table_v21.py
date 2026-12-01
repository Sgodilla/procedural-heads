"""The v2.1 start-face table: face.start_from's pool means on the identity_v21 library (part B item 3; the adoption's
condition 6). chargen scene_server, 13 Nov 2026. Laptop only, the pinned authority build (backend.pin_problems
must be empty); reads the libraries, writes one JSON table. MetaHuman-derived numbers: the table lives on D: (or the
box) and never in git.

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/start_table_v21.py \
        build --out /data/chargen_data/primitives_2026-11-13/start_v21
    ... start_table_v21.py check --table <start_table_v21.json>      (rebuild in memory; compare, 'code' apart)
    ... start_table_v21.py sidecar --table <start_table_v21.json> --out DIR   (check, then write the code sidecar)

Condition 6 (WP4_V21_ADOPTION_2026-11-12.md):
  faces    the 1,199 L2 faces of lib_2026-11-12_v21/s075, each admitted through facelib (rebuild21, the held-back
           rule) and checked against the library manifest (its sha256 pinned); refused unless exactly 1,199 with
           L2_0865 (held back: no face at s 0.75) absent. No label file is read.
  pool     ONE pool, 'all': every admitted face.
  start    W = the pool mean of the faces' weights; offset ZERO (no apply_offset); T_place = the pool mean of the v2
           delta of each placed group (t_place_of); the start state is face_dict(W) with each group's mean delta added
           (identity_spec_v2.apply_delta), under the version 'e2_face_start_v21' (never e2_face_edit_v1).
  checks   route A (that state through rest_from_presets, check_mix=False) and route B (Model.rest(Wx) + Dtr @ T) agree
           within 1e-5 cm; v1's guards (Sampler2.check under v1_arithmetic, nearest preset >= 0.25 in preset
           distances); mesh_guard_v21's numbers as ABSOLUTE counts: G1 edges under 0.25x == 0, G2 blink_pred <= 14.85,
           G3 eye-region edges under 0.5x == 0 and flipped triangles == 0 (never MeshGuard.verdict(num, num), which
           compares a face with itself); backend.head_geometry has no problem. mesh_guard_v21.py must be the reviewed
           file (MESH_GUARD_SHA256: WP4's, committed f61e145). A pool that fails any check is written as
           {"refused": reason} with its n and ids, and face.start_from refuses it.
  table    per pool: n, ids and their sha256, W_mean (exact float64), groups_placed, delta_cm (exact), the
           T_place digest, the bare start's float32 rest sha256 (rest32_sha256, the authority's FaceEval key) and every
           check number; the sha256 of every input (manifest, held_back, presets, placement table, offset basis,
           the 10 eval rigs). facelib pins the table's sha256; the backend checks, on the first
           use of each pool, that its own bare start has rest32_sha256.
  code     the code's sha256 rows are NOT in the table (the coordinator's revised ruling (a)): they are in a
           pinned sidecar next to it, start_table_v21.code.json (format code_sidecar/1: the table's file name and
           sha256, the rows of CODE, the content check that made it), so the table's sha256 changes only when its
           content does. `sidecar` rebuilds the table in memory, refuses unless everything but 'code' equals the
           table, and only then writes the rows of the tree it ran in. m1_start_v21_test requires the pinned
           sidecar's rows to equal the tree's files: an edit to any CODE file fails m1_run until the sidecar is
           re-made and re-pinned.
No training data may be generated with face.start_from on identity_v21 followed by face.mix_region: it is refused on
a v2.1 start until it is built for placed faces (placed edits change 2). face.fit_measured on a v2.1 start
is built (placed edits change 1).
"""
import hashlib
import json
import os
import sys

for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):      # one BLAS thread, before numpy loads
    os.environ[_k] = '1'
HERE = os.path.dirname(os.path.abspath(__file__))                              # procedural-heads/scene_server
ROOT = os.path.dirname(HERE)
SCALE = os.path.join(ROOT, 'mh_trial', 'scale')
for _p in (SCALE, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import backend as B  # noqa: E402
import digest as DG  # noqa: E402
import facelib as FL  # noqa: E402

LIBRARY = 'identity_v21'
TABLE_NAME = 'start_table_v21.json'
FORMAT = 'start_table_v21/2'
N_FACES = 1199
HELD_OUT = ('L2_0865',)
MANIFEST = ('manifest_v21_s075.sha256', 'a166b163ae3724400bf5e8fd6e8ad5794798dbb53960a475d3bc6ede2f0ed603')
MESH_GUARD_SHA256 = 'e31502e36235c70af529bd15888800b05c105f03b85e3e9ab33bfd489f9fa5e2'   # mesh_guard_v21.py at f61e145
EVAL_DIR = os.environ.get('CHARGEN_WP4_EVAL') or '/data/chargen_data/agent_tmp/wp4/box/fetched/eval'
EVAL_FILES = ('L1_0016.npz', 'L1_0064.npz', 'L1_0198.npz', 'L2_0475.npz', 'L2_0542.npz', 'L2_0752.npz', 'L2_1018.npz',
              'L3_0128.npz', 'L3_0146.npz', 'L3_0163.npz')
CODE = ('scene_server/start_table_v21.py', 'scene_server/backend.py', 'scene_server/digest.py',
        'mh_trial/scale/mesh_guard_v21.py', 'mh_trial/scale/identity_spec.py', 'mh_trial/scale/identity_spec_v2.py',
        'mh_trial/scale/identity_spec_v21.py', 'mh_trial/scale/face_model.py', 'design/primitives/e2_face/e2lib.py')
CODE_NAME = 'start_table_v21.code.json'         # the pinned code sidecar (revised ruling (a))
POOL = FL.START_POOL                              # the one pool: every admitted face
ROUTE_TOL_CM = 1e-5
NEAR_MIN = 0.25
G2_MAX = 14.85


class StartTableError(RuntimeError):
    pass


def ids_sha256(ids):
    return hashlib.sha256(','.join(ids).encode()).hexdigest()


def rest_sha256(rest):
    """The authority's FaceEval key of a rest: sha256 of its float32 little-endian bytes."""
    return hashlib.sha256(np.ascontiguousarray(rest, '<f4').tobytes()).hexdigest()


def guard_numbers(num):
    """G1-G3 as ABSOLUTE counts (condition 6.3): '' when the face passes, else every failing guard."""
    bad = []
    if num['edges_under_0.25x_preset_min'] != 0:
        bad.append(f'G1: {num["edges_under_0.25x_preset_min"]} edges under 0.25x the presets\' minimum')
    if not num['blink_pred'] <= G2_MAX:
        bad.append(f'G2: predicted blink {num["blink_pred"]:.4g} > {G2_MAX}')
    if num['eye_edges_under_0.5x'] != 0:
        bad.append(f'G3: {num["eye_edges_under_0.5x"]} eye-region edges under 0.5x')
    if num['tris_flipped_vs_presets'] != 0:
        bad.append(f'G3: {num["tris_flipped_vs_presets"]} flipped triangles')
    return '; '.join(bad)


def start_state(M, V2, blocks, W, groups, delta_cm, name):
    """(state with the mean deltas added, Wx): route A's state. Offset zero: no apply_offset."""
    state, Wx = M.face_dict(np.asarray(W, np.float64), name)
    v = [float(x) for x in state['coeffs']]
    for g in groups:
        V2.apply_delta(v, blocks, FL.group_patches(g), [float(x) for x in delta_cm[g]])
    return dict(state, coeffs=v), Wx


def t_place(groups, delta_cm):
    return FL.t_place_of({'placement': {'groups_placed': list(groups), 'delta_cm': delta_cm}})


def file_rows(root, rel_pin_pairs):
    out = {}
    for rel, pin in rel_pin_pairs:
        p = os.path.join(root, rel)
        h = FL.file_sha256(p)
        if h != pin:
            raise StartTableError(f'{rel} has sha256 {h[:16]}, not the pinned {pin[:16]}')
        out[rel] = h
    return out


def manifest_faces(lib):
    """{id: state sha256} of the L2 states the pinned manifest lists."""
    p = os.path.join(lib.root, MANIFEST[0])
    if FL.file_sha256(p) != MANIFEST[1]:
        raise StartTableError(f'{MANIFEST[0]} is not the pinned {MANIFEST[1][:16]}')
    out = {}
    with open(p) as fh:
        lines = fh.read().splitlines()
    for line in lines:
        sha, path = line.split(None, 1)
        parts = path.strip().split('/')
        if len(parts) >= 4 and parts[-4:-2] == ['identities', 'L2'] and parts[-1] == 'state.json':
            if parts[-2] in out:
                raise StartTableError(f'{MANIFEST[0]} lists {parts[-2]} twice')
            out[parts[-2]] = sha
    return out


def load_faces(fa, lib):
    """The admitted faces of the start pool, in id order, with every per-face check of the docstring."""
    listed = manifest_faces(lib)
    d = os.path.join(lib.root, 'identities', 'L2')
    on_disk = sorted(x for x in os.listdir(d) if os.path.isfile(os.path.join(d, x, 'state.json')))
    if on_disk != sorted(listed):
        raise StartTableError(f'the L2 state files ({len(on_disk)}) are not the manifest\'s ({len(listed)})')
    if len(on_disk) != N_FACES or any(h in on_disk for h in HELD_OUT) or not all(h in lib.held for h in HELD_OUT):
        raise StartTableError(f'{len(on_disk)} L2 faces, not {N_FACES} with {", ".join(HELD_OUT)} held back and absent')
    faces = []
    for fid in on_disk:
        lf = fa.load(LIBRARY, fid)                           # facelib: rebuild21, the held-back rule (new work)
        if lf.ref['sha256'] != listed[fid]:
            raise StartTableError(f'{LIBRARY}/{fid}: the state is not the manifest\'s')
        faces.append({'id': fid, 'W': np.asarray(fa.library_weights(lf), np.float64),
                      'placed': list(lf.placement['groups_placed']), 'delta': lf.placement['delta_cm']})
    return faces


def pool_row(fa, ctx, P):
    """The pool's row, or {'refused': reason} with its n and ids."""
    M, V2, IS, MG, G, S2, blocks, presets, gkeys = ctx
    name = POOL
    ids = [f['id'] for f in P]
    row = {'n': len(P), 'ids': ids, 'ids_sha256': ids_sha256(ids)}
    if not P:
        return dict(row, refused='empty pool')
    Wm = np.mean(np.stack([f['W'] for f in P]), 0)                              # 6.1: W = the pool mean
    dm = {g: [float(x) for x in np.mean(np.stack([np.asarray(f['delta'][g], np.float64) if g in f['placed']
                                                   else np.zeros(3) for f in P]), 0)] for g in gkeys}
    state, Wx = start_state(M, V2, blocks, Wm, gkeys, dm, f'start_v21_{name}')
    T = t_place(gkeys, dm)
    import face_model as FM
    RA = np.ascontiguousarray(FM.rest_from_presets(state, M.M, check_mix=False), np.float32)   # route A
    RB = M.rest(Wx) + M.Dtr @ T                                                  # route B (rest64's)
    route = float(np.abs(RA.astype(np.float64) - RB).max())
    num = G.measure(RA)
    with V2.v1_arithmetic():
        why = S2.check(state['coeffs'])
        near = IS.nearest_preset(state['coeffs'], presets, S2.scale)
    geo = B.head_geometry(RA)
    checks = {'route_A_vs_B_max_abs_cm': route, 'v1_guards': why or 'pass',
              'near_preset_distance': float(near[0]), 'nearest_preset': near[1],
              'G1_edges_under_0.25x': num['edges_under_0.25x_preset_min'],
              'G1_edge_min_ratio': num['edge_min_ratio_to_preset_min'], 'G2_blink_pred': num['blink_pred'],
              'G3_eye_edges_under_0.5x': num['eye_edges_under_0.5x'],
              'G3_tris_flipped': num['tris_flipped_vs_presets'], 'eye_edge_min_ratio': num['eye_edge_min_ratio'],
              'head_geometry_problems': list(geo['problems'])}
    bad = []
    if not route <= ROUTE_TOL_CM:
        bad.append(f'routes A and B differ by {route:.3g} cm')
    if why:
        bad.append(f'v1 guards: {why}')
    if not float(near[0]) >= NEAR_MIN:
        bad.append(f'nearest preset {near[1]} at {float(near[0]):.4g} < {NEAR_MIN}')
    g = guard_numbers(num)
    if g:
        bad.append(g)
    if geo['problems']:
        bad.append('head geometry: ' + '; '.join(geo['problems']))
    row.update(checks=checks)
    if bad:
        return dict(row, refused='; '.join(bad))
    row.update(W_mean=Wm.tolist(), W_mean_digest=DG.array_digest(Wm), groups_placed=list(gkeys), delta_cm=dm,
               t_place_digest=DG.array_digest(T), rest32_sha256=rest_sha256(RA),
               mean_v2_delta_max_abs_mm=10 * max(abs(x) for g in gkeys for x in dm[g]))
    return row


def build():
    """The table (a dict). Raises StartTableError on any input it refuses."""
    pins = B.pin_problems()
    if pins:
        raise StartTableError('not the pinned authority build: ' + '; '.join(pins))
    mg = os.path.join(SCALE, 'mesh_guard_v21.py')
    if FL.file_sha256(mg) != MESH_GUARD_SHA256:
        raise StartTableError(f'mesh_guard_v21.py is not the reviewed {MESH_GUARD_SHA256[:16]} (ruling Q4)')
    fa = B.FaceAuthority()
    M = fa.model
    lib = fa.libs.library(LIBRARY)
    presets, table, blocks = lib.verifier()
    basis = lib.basis()
    v1root = fa.libs.root('identity_v1')
    import identity_spec as IS
    import mesh_guard_v21 as MG
    V2 = FL._v2()
    S2 = V2.Sampler2(presets, basis['presets'], table)       # the v1 guards over the basis's 28 free presets
    eval_sha = {f: FL.file_sha256(os.path.join(EVAL_DIR, f)) for f in EVAL_FILES}
    if sorted(os.listdir(EVAL_DIR)) != sorted(EVAL_FILES):
        raise StartTableError('the eval-rig folder does not hold exactly the 10 WP4 rigs')
    G = MG.MeshGuard(v1root, EVAL_DIR)
    faces = load_faces(fa, lib)
    gkeys = sorted({g for f in faces for g in f['placed']}, key=FL.group_patches)
    ctx = (M, V2, IS, MG, G, S2, blocks, presets, gkeys)
    pools = {POOL: pool_row(fa, ctx, faces)}
    ids = [f['id'] for f in faces]
    spec = FL.LIBRARIES[LIBRARY]
    return {
        'what': 'face.start_from start faces on identity_v21 (condition 6; part B item 3; rulings Q1-Q4, 13 Nov)',
        'format': FORMAT, 'library': LIBRARY, 'version': 'e2_face_start_v21', 'rule': 'start_v21_pool_mean',
        'offset': 'zero',
        'faces': {'n': len(faces), 'ids_sha256': ids_sha256(ids), 'held_back_absent': list(HELD_OUT)},
        'checks_rule': {'route_tol_cm': ROUTE_TOL_CM, 'near_preset_min': NEAR_MIN, 'G1_edges_under_0.25x': 0,
                        'G2_blink_max': G2_MAX, 'G3_eye_edges_under_0.5x': 0, 'G3_tris_flipped': 0},
        'inputs': {'manifest': MANIFEST[1], 'held_back': spec['held_back'][1],
                   'presets': spec['presets'][2], 'placement_table': table['sha256'],
                   'offset_basis': basis['sha256'], 'eval_rigs': eval_sha},
        'pools': pools}


def code_rows(root=ROOT, code=CODE):
    """{relative path: sha256} of the code files of the tree the builder runs in."""
    return {rel: FL.file_sha256(os.path.join(root, rel)) for rel in code}


def sidecar_doc(artefact, artefact_sha256, builder, rows, check):
    """A code sidecar (format code_sidecar/1): what code a pinned artefact was checked against."""
    return {'format': 'code_sidecar/1', 'artefact': artefact, 'artefact_sha256': artefact_sha256, 'builder': builder,
            'code': dict(rows), 'content_check': dict(check),
            'what': 'the code rows of the tree whose rebuild of the artefact equalled it (all but \'code\')'}


def write_new(path, data):
    """Write bytes to a new file (never over an existing one), through a .part file."""
    if os.path.exists(path):
        raise SystemExit(f'{path} exists: a pinned file is never overwritten (move it first)')
    with open(path + '.part', 'wb') as fh:
        fh.write(data)
    os.replace(path + '.part', path)


def pinned_sidecar(folder, which, fresh_name):
    """The path in folder of the code sidecar facelib pins for identity_v21's start table ('start') or fit prior
    ('fit_prior'): its name carries its sha8 (option (a'), rulings note 4: a pinned sidecar is never renamed or
    overwritten); fresh_name (the name a fresh build writes) when none is pinned."""
    code = (FL.LIBRARIES['identity_v21'].get(which) or {}).get('code')
    return os.path.join(folder, code[0] if code else fresh_name)


def sha_name(fresh_name, sha):
    """The name a new sidecar is copied in under: start_table_v21.code.<sha8>.json (rulings note 4)."""
    return f'{fresh_name[:-len(".json")]}.{sha[:8]}.json'


def empty_out(out):
    """`sidecar` builds into a fresh folder only (rulings note 5): the out folder is absent or empty."""
    if os.path.lexists(out) and (not os.path.isdir(out) or os.listdir(out)):
        raise SystemExit(f'{out}: the out folder must be empty (a sidecar is built in a fresh folder, then copied in '
                         f'under its sha name)')


def dumps(doc):
    return json.dumps(doc, sort_keys=True, indent=1) + '\n'


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ['build'] and '--out' in argv:
        out = argv[argv.index('--out') + 1]
        doc = build()
        os.makedirs(out, exist_ok=True)
        p = os.path.join(out, TABLE_NAME)
        write_new(p, dumps(doc).encode())
        print(json.dumps({'table': p, 'sha256': FL.file_sha256(p), 'faces': doc['faces'],
                          'pools': {k: {'n': v['n'], 'refused': v.get('refused'),
                                        'rest32_sha256': v.get('rest32_sha256')} for k, v in doc['pools'].items()}},
                         indent=1))
        return 0
    if argv[:1] in (['check'], ['sidecar']) and '--table' in argv:
        p = argv[argv.index('--table') + 1]
        with open(p, 'rb') as f:
            raw = f.read()
        old = json.loads(raw)
        new = build()
        diff = sorted(k for k in set(old) | set(new) if k != 'code' and old.get(k) != new.get(k))
        rows = code_rows()
        sc = pinned_sidecar(os.path.dirname(p), 'start', CODE_NAME)
        prev = {}
        if os.path.isfile(sc):
            with open(sc) as f:
                prev = json.load(f).get('code', {})
        code = sorted(k for k in set(prev) | set(rows) if prev.get(k) != rows.get(k))
        rep = {'table': p, 'table_sha256': hashlib.sha256(raw).hexdigest(), 'same_except_code': not diff,
               'differ': diff, 'code_changed_vs_sidecar': code, 'sidecar_present': bool(prev)}
        print(json.dumps(rep, indent=1))
        if diff:
            return 1
        if argv[0] == 'sidecar':
            if '--out' not in argv:
                raise SystemExit(__doc__)
            out = argv[argv.index('--out') + 1]
            empty_out(out)
            os.makedirs(out, exist_ok=True)
            doc = sidecar_doc(TABLE_NAME, rep['table_sha256'], 'scene_server/start_table_v21.py', rows,
                              {'same_except_code': True, 'differ': []})
            q = os.path.join(out, CODE_NAME)
            write_new(q, dumps(doc).encode())
            h = FL.file_sha256(q)
            print(json.dumps({'sidecar': q, 'sha256': h, 'copy_in_as': sha_name(CODE_NAME, h)}, indent=1))
        return 0
    raise SystemExit(__doc__)


if __name__ == '__main__':
    sys.exit(main())
