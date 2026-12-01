"""M1 item 0 / ruling 1(a), option (a2): the no-render A/B digest driver. It runs as a CPU step of
M1's first box session, before path D, and is pre-registered with it (report-only). It never renders.

Why: in the M1 entry gate every A-vs-B PSNR sat 1.02-1.89 dB below the A-vs-C control (lowest AB 63.132 dB, p112/s3)
although the meshes agree within 1 um (G1). This driver looks for what else differs between the generator's build (A)
and the scene server's template path (B) at the moment the frame would be rendered.

  Blender (one process per face and path, fresh; the box has the converter, the laptop does not):
    blender -b --factory-startup --offline-mode -t 6 --python-exit-code 1 -P scene_server/tests/m1_ab_digest.py -- \
        build --path A|B --face p112 --template p052 --chars <chars> --store-dir <store> --patterns-dir <patterns> \
        --cache-dir <cache> --trace <the M1 entry gate's derived trace, e.g. gate_in/p112/s3.json> \
        --rest <the authority's float32 rest of the face (.f32), B only> --out <dir>/<face> [--ev <repr of A's EV>]
  then, with any python3 that has numpy:
    python3 -I scene_server/tests/m1_ab_digest.py compare --root <dir> --faces p112,p163,p108,p001 [--out <json>]

build: scene_server/tests/m0_gate.run_path EXACTLY (the committed paths A and B of PREREG_m0, on the entry gate's
groom-free derived trace), with one change: mhc_tools.Session.call is wrapped so that 'render.frame' does not render;
at that call (after stage.meter, light.set and camera.set: the scene a frame would see) it writes
<out>/<path>_abdigest.json and <out>/<path>_abdigest.npz (MetaHuman-derived arrays: box and D: only, never git) and
stops. Per LOD0 mesh, from the EVALUATED mesh (the depsgraph Cycles reads):
  corner normals (float32 [loops, 3]) and has_custom_normals; every UV layer (float32 [loops, 2]); every attribute
  (name, domain, type, sha256 of its data); the per-face smooth flags; the modifiers (type, show_render, settings);
  the object's render flags (hide_render, ray visibility, holdout) and matrix_world; per material slot the C6
  material digest (worker.describe_material: image CONTENT hashes, groups, ramps, curves, colour spaces) and the full
  description (no names, no paths); plus the world's node-tree digest and stage.ev.
compare: per face and mesh, A vs B: corner normals (equal bytes; max angle, float64 atan2(|a x b|, a . b), checked first by
angle_selftest: equal normals read 0, a known 0.005 deg rotation reads 0.005 deg; loops over 0.01, 0.1 and 1 degree), UV
layers (equal; max abs), attributes, smooth flags, modifiers and object flags that differ, material slots whose digest
differs with the first differing description paths. Report-only; the reading is pre-registered in M1's PREREG. It
logs its own md5 (and m0_gate.py's) to analysis_md5.log BEFORE it reads any result (batch-1 rule).
"""
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(HERE)
ROOT = os.path.dirname(SS)
MESHES = ['head_lod0_mesh', 'teeth_lod0_mesh', 'saliva_lod0_mesh', 'eyeLeft_lod0_mesh', 'eyeRight_lod0_mesh',
          'eyeshell_lod0_mesh', 'eyelashes_lod0_mesh', 'eyeEdge_lod0_mesh', 'cartilage_lod0_mesh']
OBJ_FLAGS = ('hide_render', 'visible_camera', 'visible_diffuse', 'visible_glossy', 'visible_transmission',
             'visible_volume_scatter', 'visible_shadow', 'is_holdout', 'is_shadow_catcher')
ANGLE_BANDS_DEG = (0.01, 0.1, 1.0)
MAX_DIFF_PATHS = 40


def arg(argv, name, default=None):
    return argv[argv.index(name) + 1] if name in argv and argv.index(name) + 1 < len(argv) else default


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


# ============================================================================================ inside Blender
class _Stop(Exception):
    """Raised at render.frame after the digests are written: run_path stops there, nothing renders."""


def _attr_array(at, n):
    import numpy as np
    for field, width, dt in (('value', 1, None), ('vector', None, np.float32), ('color', 4, np.float32)):
        try:
            item = at.data[0] if len(at.data) else None
        except (IndexError, TypeError):
            item = None
        if item is None or not hasattr(item, field):
            continue
        v = getattr(item, field)
        w = len(v) if hasattr(v, '__len__') and not isinstance(v, str) else 1
        kind = type(v[0] if w > 1 else v)
        if kind is str:
            return None
        dtype = dt or (np.float32 if kind is float else (np.bool_ if kind is bool else np.int32))
        a = np.empty(n * w, dtype)
        at.data.foreach_get(field, a)
        return a
    return None


def mesh_record(ob, dg, W, DG):
    """The evaluated mesh's normals, UVs, attributes, smooth flags; the object's modifiers, flags, materials."""
    import numpy as np
    oe = ob.evaluated_get(dg)
    me = oe.to_mesh()
    arrays, rec = {}, {}
    try:
        nl, npoly = len(me.loops), len(me.polygons)
        cn = np.empty(nl * 3, np.float32)
        me.corner_normals.foreach_get('vector', cn)
        arrays['corner_normals'] = cn.reshape(-1, 3)
        rec['corner_normals_sha256'] = sha256_bytes(cn.tobytes())
        rec['has_custom_normals'] = bool(me.has_custom_normals)
        rec['loops'], rec['polygons'], rec['vertices'] = nl, npoly, len(me.vertices)
        uv = []
        for k, layer in enumerate(me.uv_layers):
            a = np.empty(nl * 2, np.float32)
            layer.data.foreach_get('uv', a)
            arrays[f'uv{k}'] = a.reshape(-1, 2)
            uv.append({'index': k, 'active_render': bool(layer.active_render), 'sha256': sha256_bytes(a.tobytes())})
        rec['uv'] = uv
        sm = np.empty(npoly, np.bool_)
        me.polygons.foreach_get('use_smooth', sm)
        rec['smooth_sha256'], rec['smooth_share'] = sha256_bytes(sm.tobytes()), float(sm.mean()) if npoly else None
        size = {'POINT': len(me.vertices), 'EDGE': len(me.edges), 'FACE': npoly, 'CORNER': nl}
        attrs = {}
        for at in me.attributes:
            n = size.get(at.domain)
            try:
                a = _attr_array(at, n) if n else None
            except (TypeError, ValueError, RuntimeError, AttributeError):
                a = None                                       # an attribute type the driver cannot read: None
            attrs[f'{at.domain}:{at.data_type}:{at.name}'] = None if a is None else sha256_bytes(a.tobytes())
        rec['attributes'] = attrs
    finally:
        oe.to_mesh_clear()
    rec['modifiers'] = [{'type': m.type, 'show_render': bool(m.show_render),
                         'settings': W._rna_values(m, skip=('name', 'show_viewport', 'show_in_editmode',
                                                            'show_on_cage', 'show_expanded', 'is_active',
                                                            'use_pin_to_last', 'persistent_uid',
                                                            'execution_time'))}       # timing: never equal
                        for m in ob.modifiers]
    rec['object'] = {k: (bool(getattr(ob, k)) if hasattr(ob, k) else None) for k in OBJ_FLAGS}
    rec['matrix_world'] = [round(float(x), 9) for row in ob.matrix_world for x in row]
    mats = []
    for s in ob.material_slots:
        desc = W.describe_material(s.material)
        mats.append({'link': s.link, 'digest': DG.material_digest(desc),
                     'description': json.loads(json.dumps(DG._clean(desc), default=str))})
    rec['materials'] = mats
    return rec, arrays


def build(argv):
    import numpy as np
    path, face, out = arg(argv, '--path'), arg(argv, '--face'), arg(argv, '--out')
    if path not in ('A', 'B'):
        raise SystemExit('--path A|B (the driver compares the generator with the template path)')
    if not os.path.isfile(os.path.join(ROOT, 'mh_character', 'mhc_tools.py')):
        raise SystemExit('needs mh_character/mhc_tools.py (the older character generator), which this repository does '
                         'not ship')
    os.makedirs(out, exist_ok=True)
    sys.path.insert(0, HERE)
    sys.path.insert(0, os.path.join(ROOT, 'mh_character'))
    import bpy
    import m0_gate as G
    import mhc_tools
    gate_argv = [x for x in argv if x != 'build']
    if path == 'B' and arg(gate_argv, '--ev') is None:
        gate_argv += ['--ev', '0.0']                     # stage.ev never reaches a mesh or a material
    real_call = mhc_tools.Session.call
    t0 = time.time()

    def call(self, tool, args):
        if tool != 'render.frame':
            return real_call(self, tool, args)
        W = sys.modules['scene_worker']                    # m0_gate.load_worker's module: the worker's describe
        import digest as DG
        dg = bpy.context.evaluated_depsgraph_get()
        rec = {'what': 'm1_ab_digest build', 'path': path, 'face': face, 'blender': bpy.app.version_string,
               'ev': repr(float(self.stage.ev)), 'meshes': {}, 'build_s': round(time.time() - t0, 1),
               'trace_sha256': G.sha256_file(arg(argv, '--trace'))}
        arrays = {}
        for n in MESHES:
            r, a = mesh_record(self.head.meshes[n], dg, W, DG)
            rec['meshes'][n] = r
            arrays.update({f'{n}:{k}': v for k, v in a.items()})
        world = self.stage.env.world
        rec['world_digest'] = DG.material_digest(W.describe_tree(world.node_tree)) if world and world.node_tree \
            else None
        np.savez(os.path.join(out, f'{path}_abdigest.npz'), **arrays)
        with open(os.path.join(out, f'{path}_abdigest.json'), 'w') as f:
            json.dump(rec, f, indent=1, sort_keys=True)
        print('@@M1_AB_DIGEST_BUILD@@', path, face, rec['ev'], flush=True)
        raise _Stop()
    mhc_tools.Session.call = call
    try:
        G.run_path(gate_argv)
    except _Stop:
        return 0
    finally:
        mhc_tools.Session.call = real_call
    raise SystemExit('the trace reached its end without render.frame: nothing was written')


def selftest(argv):
    """Laptop check of the dump code without the converter (Blender 5.2.3's corner_normals, UV, attribute, modifier
    and material reads, then compare): the scene worker's topo head (real LOD0 topology, grey material) built from
    rest A as 'A' and from rest B as 'B', for face label --face. Same rest twice: compare must say all equal; two
    different faces: the normals must differ. Writes <out>/<face>/{A,B}_abdigest.{json,npz}."""
    import numpy as np
    sys.path.insert(0, SS)
    import bpy
    import worker as W
    import digest as DG
    W.module_paths()
    lib, out, face = arg(argv, '--lib'), arg(argv, '--out'), arg(argv, '--face', 'self')
    d = os.path.join(out, face)
    os.makedirs(d, exist_ok=True)
    for path, rp in (('A', arg(argv, '--rest-a')), ('B', arg(argv, '--rest-b'))):
        rest = np.fromfile(rp, '<f4').reshape(-1, 3)
        sc = W.Scene({'device': 'CPU', 'lib': lib, 'out': d})
        head = sc._topo_head(lib, rest, True)
        dg = bpy.context.evaluated_depsgraph_get()
        rec = {'what': 'm1_ab_digest selftest', 'path': path, 'face': face, 'ev': '0.0', 'meshes': {},
               'world_digest': None}
        arrays = {}
        for n in MESHES:
            r, a = mesh_record(head.meshes[n], dg, W, DG)
            rec['meshes'][n] = r
            arrays.update({f'{n}:{k}': v for k, v in a.items()})
        np.savez(os.path.join(d, f'{path}_abdigest.npz'), **arrays)
        with open(os.path.join(d, f'{path}_abdigest.json'), 'w') as f:
            json.dump(rec, f, indent=1, sort_keys=True)
    print('@@M1_AB_DIGEST_SELFTEST@@', face, flush=True)


# ============================================================================================ compare (any python3)
def log_md5(files, log_path):
    t = time.strftime('%Y-%m-%d %H:%M:%S %Z')
    lines = []
    for f in files:
        with open(f, 'rb') as fh:
            lines.append(f'{t}  {hashlib.md5(fh.read()).hexdigest()}  {os.path.basename(f)}')
    with open(log_path, 'a') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)


def diff_paths(a, b, prefix='', out=None):
    """The first MAX_DIFF_PATHS paths where two JSON values differ (for material descriptions)."""
    out = [] if out is None else out
    if len(out) >= MAX_DIFF_PATHS:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f'{prefix}/{k}: only in {"A" if k in a else "B"}')
            else:
                diff_paths(a[k], b[k], f'{prefix}/{k}', out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f'{prefix}: {len(a)} vs {len(b)} items')
        for i, (x, y) in enumerate(zip(a, b)):
            diff_paths(x, y, f'{prefix}[{i}]', out)
    elif a != b:
        out.append(f'{prefix}: {str(a)[:80]} vs {str(b)[:80]}')
    return out


def normal_angles_deg(na, nb):
    """Per-row angle between two [n, 3] normal arrays, in degrees: float64 atan2(|a x b|, a . b) (review of items 8+1,
    S1). It reads exactly 0 for equal normals and needs no unit length. The old float32-norm arccos form had a floor
    near 0.028 deg for identical normals (arccos is ill-conditioned near 1)."""
    import numpy as np
    a, b = np.asarray(na, np.float64), np.asarray(nb, np.float64)
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(1)))


ANGLE_SELFTEST_DEG = 0.005          # the known rotation the self-test must read back
ANGLE_SELFTEST_TOL_DEG = 2e-5       # float32 storage of the rotated normals: about 1e-7 rad = 6e-6 deg


def angle_selftest():
    """The angle metric on synthetic float32 unit normals (no MetaHuman data), run by every compare before it reads a
    result: equal normals read max_deg == 0 exactly; a rotation by ANGLE_SELFTEST_DEG about an axis perpendicular to
    each normal reads ANGLE_SELFTEST_DEG within ANGLE_SELFTEST_TOL_DEG on every row. Raises AssertionError if not."""
    import numpy as np
    rng = np.random.default_rng(20261113)
    n = rng.normal(size=(4096, 3))
    n = (n / np.linalg.norm(n, axis=1, keepdims=True)).astype(np.float32)
    same = normal_angles_deg(n, n.copy())
    assert float(same.max()) == 0.0, f'equal normals read {float(same.max())} deg, not 0'
    a = n.astype(np.float64)
    k = np.cross(a, rng.normal(size=a.shape))                    # an axis perpendicular to each normal
    k /= np.linalg.norm(k, axis=1, keepdims=True)
    t = np.radians(ANGLE_SELFTEST_DEG)
    rot = (a * np.cos(t) + np.cross(k, a) * np.sin(t)).astype(np.float32)   # Rodrigues; k . a = 0
    got = normal_angles_deg(n, rot)
    err = float(np.abs(got - ANGLE_SELFTEST_DEG).max())
    assert err <= ANGLE_SELFTEST_TOL_DEG, f'a {ANGLE_SELFTEST_DEG} deg rotation read {got.min()}..{got.max()} deg'
    return {'equal_max_deg': float(same.max()), 'rotation_deg': ANGLE_SELFTEST_DEG,
            'rotation_read_deg': [float(got.min()), float(got.max())], 'rotation_max_err_deg': err, 'rows': int(len(n))}


def compare_mesh(n, ra, rb, za, zb):
    import numpy as np
    o = {}
    na, nb = za[f'{n}:corner_normals'], zb[f'{n}:corner_normals']
    if na.shape != nb.shape:
        o['corner_normals'] = {'equal': False, 'why': f'shapes {na.shape} vs {nb.shape}'}
    else:
        ang = normal_angles_deg(na, nb)
        o['corner_normals'] = {'equal': bool(na.tobytes() == nb.tobytes()), 'max_deg': float(ang.max()) if ang.size
                               else 0.0, 'p99_deg': float(np.percentile(ang, 99)) if ang.size else 0.0,
                               'over_deg': {str(t): int((ang > t).sum()) for t in ANGLE_BANDS_DEG},
                               'loops': int(ang.size)}
    o['custom_normals'] = {'A': ra['has_custom_normals'], 'B': rb['has_custom_normals']}
    uv = []
    for ua, ub in zip(ra['uv'], rb['uv']):
        k = ua['index']
        a, b = za[f'{n}:uv{k}'], zb[f'{n}:uv{k}']
        uv.append({'index': k, 'equal': ua['sha256'] == ub['sha256'],
                   'max_abs': float(np.abs(a.astype(np.float64) - b).max()) if a.shape == b.shape and a.size
                   else None, 'active_render': [ua['active_render'], ub['active_render']]})
    o['uv'] = {'layers': [len(ra['uv']), len(rb['uv'])], 'per': uv,
               'equal': len(ra['uv']) == len(rb['uv']) and all(u['equal'] for u in uv)}
    ka, kb = ra['attributes'], rb['attributes']
    o['attributes_differ'] = sorted(k for k in set(ka) | set(kb) if ka.get(k) != kb.get(k))
    o['smooth_equal'] = ra['smooth_sha256'] == rb['smooth_sha256']
    o['modifiers_equal'] = ra['modifiers'] == rb['modifiers']
    if not o['modifiers_equal']:
        o['modifiers_diff'] = diff_paths(ra['modifiers'], rb['modifiers'])
    o['object_flags_differ'] = sorted(k for k in ra['object'] if ra['object'][k] != rb['object'].get(k))
    o['matrix_world_max_abs'] = max(abs(x - y) for x, y in zip(ra['matrix_world'], rb['matrix_world']))
    mats = []
    for i, (ma, mb) in enumerate(zip(ra['materials'], rb['materials'])):
        m = {'slot': i, 'equal': ma['digest'] == mb['digest'], 'link': [ma['link'], mb['link']]}
        if not m['equal']:
            m['diff'] = diff_paths(ma['description'], mb['description'])
        mats.append(m)
    o['materials'] = {'slots': [len(ra['materials']), len(rb['materials'])], 'per': mats,
                      'equal': len(ra['materials']) == len(rb['materials']) and all(m['equal'] for m in mats)}
    o['all_equal'] = bool(o['corner_normals'].get('equal') and o['uv']['equal'] and not o['attributes_differ']
                          and o['smooth_equal'] and o['modifiers_equal'] and not o['object_flags_differ']
                          and o['materials']['equal'])
    return o


def compare(argv):
    import numpy as np
    root = arg(argv, '--root')
    faces = arg(argv, '--faces').split(',')
    out = arg(argv, '--out') or os.path.join(root, 'ab_digest_result.json')
    od = os.path.dirname(os.path.abspath(out))
    os.makedirs(od, exist_ok=True)
    log_md5([os.path.abspath(__file__), os.path.join(HERE, 'm0_gate.py')], os.path.join(od, 'analysis_md5.log'))
    st = angle_selftest()                   # before any result is read: a failing metric stops here (AssertionError)
    print('angle self-test:', json.dumps(st), flush=True)
    res = {'what': 'm1_ab_digest compare (report-only)', 'angle_metric': 'float64 atan2(|a x b|, a . b), degrees',
           'angle_selftest': st, 'faces': {}, 'errors': {}}
    for f in faces:
        d = os.path.join(root, f)
        try:
            R = {p: json.load(open(os.path.join(d, f'{p}_abdigest.json'))) for p in 'AB'}
            Z = {p: np.load(os.path.join(d, f'{p}_abdigest.npz')) for p in 'AB'}
            per = {n: compare_mesh(n, R['A']['meshes'][n], R['B']['meshes'][n], Z['A'], Z['B']) for n in MESHES}
            res['faces'][f] = {'meshes': per, 'world_equal': R['A']['world_digest'] == R['B']['world_digest'],
                               'ev': {p: R[p]['ev'] for p in 'AB'},
                               'all_equal': all(v['all_equal'] for v in per.values())}
        except Exception as e:  # noqa: BLE001  (a missing build is reported, not hidden)
            res['errors'][f] = f'{type(e).__name__}: {str(e)[:300]}'
    with open(out, 'w') as fh:
        json.dump(res, fh, indent=1, default=str)
    for f, v in res['faces'].items():
        for n, m in v['meshes'].items():
            cn = m['corner_normals']
            print(f, n, 'EQUAL' if m['all_equal'] else 'DIFF', 'normals', 'eq' if cn.get('equal') else
                  f"max {cn.get('max_deg', float('nan')):.4f} deg >0.1deg {cn.get('over_deg', {}).get('0.1')}",
                  'uv', 'eq' if m['uv']['equal'] else 'DIFF', 'attrs', m['attributes_differ'][:3],
                  'mats', 'eq' if m['materials']['equal'] else 'DIFF', flush=True)
    for f, e in res['errors'].items():
        print(f, 'ERROR', e, flush=True)
    print('@@M1_AB_DIGEST@@', 'faces', len(res['faces']), 'errors', len(res['errors']),
          'all_equal', {f: v['all_equal'] for f, v in res['faces'].items()}, flush=True)
    return 0


if __name__ == '__main__':
    av = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
    what = av[0] if av else ''
    if what == 'build':
        build(av)                       # inside Blender: return normally (errors raise SystemExit with a message)
    elif what == 'selftest':
        selftest(av)
    elif what == 'compare':
        sys.exit(compare(av))
    else:
        print(__doc__)
        sys.exit(1)
