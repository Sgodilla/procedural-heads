"""M0 exit 4b, the equivalence gate (REVIEW1 must-fix 2), and exit 4 on the real rig. WP1, 12 Nov 2026. Numbers and
rules: scene_server/tests/PREREG_m0.md (written and hashed before the first run; nothing here changes them).

One Blender process per path and face (fresh, nothing shared):
  blender -b --factory-startup --offline-mode -t 6 --python-exit-code 1 -P scene_server/tests/m0_gate.py -- \
      --path A|B|C --face p001 --template p052 --chars /root/mhc/chars --store-dir /root/mhc/store \
      --patterns-dir /root/mhc/patterns --cache-dir /root/mhc/cache --trace <pilot v2 trace.json of the face> \
      --rest <the authority's float32 rest of the face (.f32)> --out <gate dir>/<face> [--ev <repr of EV_A>]
then, with any python3 that has numpy (Pillow if present, else a numpy PNG decoder):
  python3 -I scene_server/tests/m0_gate.py --compare <gate dir> --faces p001,p021,p108,p112,p163

  A  the generator: mhc_tools.Session, the pilot v2 trace's build calls (head.import .. the last call before the first
     env.* call), stage.meter (studio, face_target 0.146, yaw 20) -> EV_A, light.set {'rig': 'studio',
     'az_offset_deg': 20}, the trace's s1 camera.set, render.frame (P2: stage.setup's res 1024, 128 spp, adaptive
     0.01, OIDN, as the trace).
  B  the template path: the same Session and calls, but head.import is the scene server's: the TEMPLATE's DNA through
     the converter with shape keys (mh_head.import_dna_head, as mh_run.load_head does), the face's rest written by
     scene_server/worker.write_rest (mesh.vertices AND the Basis key), mh_head.finish with the FACE's manifest (its
     maps; the geometric half runs on the written face), then worker.refresh_head (the worker's refresh; it must give
     finish's state exactly). stage.meter runs (EV_B reported), then stage.ev = EV_A for the frame.
  C  control: A again in a fresh process with stage.ev = EV_A (the render's own repeatability).
Each path writes <out>/<path>.json (results, timings, checks), <out>/<path>_geom.npz (MetaHuman-derived: box and D:
only, never git) and <out>/gate_<path>.png (renders stay local).
"""
import hashlib
import json
import os
import sys
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(HERE)
ROOT = os.path.dirname(SS)
MESHES = ['head_lod0_mesh', 'teeth_lod0_mesh', 'saliva_lod0_mesh', 'eyeLeft_lod0_mesh', 'eyeRight_lod0_mesh',
          'eyeshell_lod0_mesh', 'eyelashes_lod0_mesh', 'eyeEdge_lod0_mesh', 'cartilage_lod0_mesh']
METER = {'face_target': 0.146, 'rig': 'studio', 'yaw': 20.0}
LIGHT = {'rig': 'studio', 'az_offset_deg': 20.0}
# PREREG_m0.md, section 3 (copied, not re-derived): the pass rules
TOL_M = 1e-6            # metres: meshes, frame, landmarks, roots (the DNA-import tier, digest.TIERS['dna_import_m'])
PSNR_MIN_DB = 60.0
EXIT4_ON_M = 1e-6


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def arg(argv, name, default=None):
    return argv[argv.index(name) + 1] if name in argv and argv.index(name) + 1 < len(argv) else default


# ============================================================================================ inside Blender
def load_worker():
    """scene_server/worker.py under a name of its own (the generator's paths never shadow it)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('scene_worker', os.path.join(SS, 'worker.py'))
    mod = importlib.util.module_from_spec(spec)
    sys.modules['scene_worker'] = mod
    spec.loader.exec_module(mod)
    return mod


def curve_roots(ob):
    """First point of every curve of a hair Curves object, world space, float64 [n, 3]."""
    import numpy as np
    cv = ob.data
    n = len(cv.curves)
    P = np.empty(len(cv.points) * 3, np.float32)
    cv.position_data.foreach_get('vector', P)
    P = P.reshape(-1, 3)
    try:
        off = np.empty(n + 1, np.int32)
        cv.curve_offset_data.foreach_get('value', off)
        first = off[:-1]
    except (AttributeError, RuntimeError, TypeError):
        first = np.array([c.first_point_index for c in cv.curves], np.int64)
    M = np.array(ob.matrix_world, np.float64)
    R = P[first].astype(np.float64)
    return R @ M[:3, :3].T + M[:3, 3]


def strand_roots(sess):
    out = {}
    if sess.hair:
        for name, o in sorted(sess.hair['objs'].items()):
            out[f'hair_{name}'] = curve_roots(o)
    if sess.brows and sess.brows.get('obj') is not None:
        out['brows'] = curve_roots(sess.brows['obj'])
    if sess.beard and sess.beard.get('obj') is not None:
        out['beard'] = curve_roots(sess.beard['obj'])
    return out


def head_state(hd):
    import numpy as np
    c, s, e = hd.frame
    frame = {'ctr': [float(x) for x in c], 'span': float(s), 'eyes': [[float(x) for x in v] for v in e]}
    lm = {k: (None if v is None else [float(x) for x in np.asarray(v, np.float64).ravel()])
          for k, v in sorted(hd.landmarks.items())}
    return frame, lm


def world_meshes(hd):
    import mh_head
    return {n: mh_head.eval_world_verts(hd.meshes[n]) for n in MESHES}


def run_path(argv):
    import numpy as np
    path, face, tpl = arg(argv, '--path'), arg(argv, '--face'), arg(argv, '--template', 'p052')
    out = arg(argv, '--out')
    os.makedirs(out, exist_ok=True)
    if path not in ('A', 'B', 'C'):
        raise SystemExit('--path A|B|C')
    if not os.path.isfile(os.path.join(ROOT, 'mh_character', 'mhc_tools.py')):
        raise SystemExit('needs mh_character/mhc_tools.py (the older character generator), which this repository does '
                         'not ship')
    W = load_worker()
    sys.path.insert(0, os.path.join(ROOT, 'mh_character'))
    import bpy
    import mhc_tools
    import mh_head
    import mh_groom
    import mh_manifest
    trace = json.load(open(arg(argv, '--trace')))
    calls = trace['calls']
    k = next(i for i, c in enumerate(calls) if c['tool'].startswith('env.'))
    build = [{'tool': c['tool'], 'args': c['args']} for c in calls[:k]]
    if build[0]['tool'] != 'head.import' or build[0]['args'].get('head') != face:
        raise SystemExit(f'the trace does not start with head.import of {face}')
    cam = next(c['args'] for c in calls[k:] if c['tool'] == 'camera.set')          # the s1 shot's camera
    rest = None
    if path == 'B':
        rest = np.fromfile(arg(argv, '--rest'), '<f4')
        if rest.size != 33845 * 3:
            raise SystemExit('--rest is not one float32 rest of 33,845 x 3')
        rest = rest.reshape(-1, 3)
    rec = {'path': path, 'face': face, 'template': tpl if path == 'B' else None, 'blender': bpy.app.version_string,
           'calls': [], 'checks': {}, 'timing': {}, 'code': None}
    try:
        rec['code'] = json.load(open(os.path.join(ROOT, 'mhc_version.json')))
    except (OSError, ValueError):
        pass
    if rest is not None:
        rec['rest_sha256'] = hashlib.sha256(np.ascontiguousarray(rest, '<f4').tobytes()).hexdigest()
    geo = {}

    class GateSession(mhc_tools.Session):
        def t_head_import(self, head, skin=None):
            if path != 'B':
                return super().t_head_import(head, skin)
            t0 = time.time()
            mfst = mh_manifest.load(os.path.join(self.chars_root, head))
            mfst_t = mh_manifest.load(os.path.join(self.chars_root, tpl))
            sk = (mfst.get('spec') or {}).get('skin', {})
            skin_params = dict({'roughness_mult': float(sk.get('roughness', 1.0))}, **(skin or {}))
            hd = mh_head.import_dna_head(mfst_t, shape_keys=True)            # the template, as the worker loads it
            hd.cid = mfst.get('id', hd.cid)
            t1 = time.time()
            written = W.write_rest(hd.meshes, rest)                         # THE scene-server face write
            t_write = time.time() - t1
            mh_head.finish(hd, mfst, skin_params, {})                        # the face's maps; geometry from the write
            fin = head_state(hd)
            neutral_fin = {n: np.array(v) for n, v in hd.neutral_co.items()}
            W.refresh_head(hd)                                              # the worker's refresh (C5.12)
            ref = head_state(hd)
            rec['checks']['refresh_equals_finish'] = {
                'frame_equal': fin[0] == ref[0], 'landmarks_equal': fin[1] == ref[1],
                'neutral_co_equal': all(np.array_equal(neutral_fin[n], hd.neutral_co[n]) for n in neutral_fin)}
            # exit 4 on the real rig: armature off = the written bytes; armature on within 1 um
            off, n_off = W.eval_local(hd.meshes, armature=False)
            on, _ = W.eval_local(hd.meshes, armature=True)
            def on_max(n):
                if on[n].shape != written[n].shape:
                    return float('inf')                                     # a modifier changed the vertex count
                return float(np.abs(on[n].astype(np.float64) - written[n].astype(np.float64)).max())
            rec['checks']['exit4'] = {
                'armature_modifiers': n_off,
                'modifiers': {n: [m.type for m in hd.meshes[n].modifiers] for n in MESHES},
                'off_bytes_equal': {n: off[n].tobytes() == written[n].tobytes() for n in MESHES},
                'on_max_m': {n: on_max(n) for n in MESHES},
                'shape_keys': {n: (len(hd.meshes[n].data.shape_keys.key_blocks)
                                   if hd.meshes[n].data.shape_keys else 0) for n in MESHES},
                'identity_world': {n: bool(np.allclose(np.array(hd.meshes[n].matrix_world), np.eye(4), rtol=0,
                                                       atol=1e-12)) for n in MESHES}}
            rec['timing']['face_write_s'] = round(t_write, 4)
            hd.info['load_s'] = round(time.time() - t0, 1)
            hd.pose({})
            bpy.context.view_layer.update()
            t2 = time.time()
            ctx = mh_groom.HeadContext(hd.head, V=mh_head.eval_world_verts(hd.head))
            if not ctx.topo.is_metahuman_head():
                raise RuntimeError('the written head is not the MetaHuman LOD0 topology')
            self.mfst, self.head, self.ctx, self.V = mfst, hd, ctx, ctx.V0
            import mh_run
            return {'id': mfst.get('id'), 'head_import_s': round(t1 - t0, 1), 'context_s': round(time.time() - t2, 2),
                    'vertices': int(ctx.topo.nv), 'faces': int(ctx.topo.nf), 'vertex_hash': mh_run.vhash(ctx.V0),
                    'backend': hd.info.get('backend'), 'interocular_m': hd.info.get('interocular_m'),
                    'face_span_m': hd.info.get('face_span_m'), 'template_path': True, 'template': mfst_t.get('id'),
                    'animated_maps': (hd.info.get('animated') or {}).get('status'), 'meshes': sorted(hd.meshes)}

    a = {'chars': arg(argv, '--chars'), 'store': arg(argv, '--store-dir'), 'patterns': arg(argv, '--patterns-dir'),
         'cache': arg(argv, '--cache-dir')}
    sess = GateSession(a['chars'], a['store'], out, a['cache'] or None, patterns_dir=a['patterns'] or None)
    T0 = time.time()

    def call(tool, args):
        r = sess.call(tool, args)
        rec['calls'].append({'tool': tool, 'args': args, 'result': r})
        return r

    lash = None
    for i, c in enumerate(build):
        if c['tool'] == 'lashes.apply':
            before = world_meshes(sess.head)['eyelashes_lod0_mesh']
            r = call(c['tool'], c['args'])
            after = world_meshes(sess.head)['eyelashes_lod0_mesh']
            lash = {'cards_scaled': r.get('cards_scaled'), 'evaluated_moved_max_m': float(np.abs(after - before).max())}
        else:
            call(c['tool'], c['args'])
        if i == 0:
            m = world_meshes(sess.head)
            geo.update({f'import_{n}': v for n, v in m.items()})
            geo['import_ctx_V0'] = np.asarray(sess.ctx.V0, np.float64)
            rec['import_frame'], rec['import_landmarks'] = head_state(sess.head)
    rec['checks']['lashes_scaling'] = lash
    m = world_meshes(sess.head)
    geo.update({f'build_{n}': v for n, v in m.items()})
    roots = strand_roots(sess)
    geo.update({f'root_{n}': v for n, v in roots.items()})
    rec['roots'] = {n: int(len(v)) for n, v in roots.items()}
    rec['build_frame'], rec['build_landmarks'] = head_state(sess.head)
    rec['timing']['build_s'] = round(time.time() - T0, 1)
    r = call('stage.meter', dict(METER))
    rec['ev_metered'] = repr(float(sess.stage.ev))
    if path in ('B', 'C'):
        ev_a = float(arg(argv, '--ev'))
        sess.stage.ev = ev_a
    rec['ev_used'] = repr(float(sess.stage.ev))
    call('light.set', dict(LIGHT))
    call('camera.set', dict(cam))
    c = sess.stage.env.cycles
    rec['render_settings'] = {'seed': int(c.seed), 'animated_seed': bool(c.use_animated_seed), 'device': c.device,
                              'samples': int(c.samples), 'adaptive': bool(c.use_adaptive_sampling),
                              'adaptive_threshold': float(c.adaptive_threshold)}
    r = call('render.frame', {'tag': f'gate_{path}'})
    png = os.path.join(out, f'gate_{path}.png')
    rec['png'] = {'file': os.path.basename(png), 'sha256': sha256_file(png), 'res': r.get('res'),
                  'render_s': r.get('render_s'), 'spp': r.get('spp'), 'denoiser': r.get('denoiser')}
    rec['timing']['total_s'] = round(time.time() - T0, 1)
    np.savez(os.path.join(out, f'{path}_geom.npz'), **geo)
    with open(os.path.join(out, f'{path}.json'), 'w') as f:
        json.dump(json.loads(json.dumps(rec, default=str)), f, indent=1)
    print('@@M0_GATE_PATH_DONE@@', path, face, rec['ev_used'], rec['png']['sha256'][:16], flush=True)


# ============================================================================================ the comparison
def decode_png(path):
    """8-bit RGB / RGBA, non-interlaced PNG -> uint8 [h, w, c] (Pillow when present; else numpy)."""
    import numpy as np
    try:
        from PIL import Image
        with Image.open(path) as im:
            return np.asarray(im.convert('RGB'), np.uint8)
    except ImportError:
        pass
    data = open(path, 'rb').read()
    if data[:8] != b'\x89PNG\r\n\x1a\n':
        raise ValueError(f'{path}: not a PNG')
    i, idat, hdr = 8, [], None
    while i < len(data):
        n = int.from_bytes(data[i:i + 4], 'big')
        t = data[i + 4:i + 8]
        if t == b'IHDR':
            hdr = data[i + 8:i + 8 + n]
        elif t == b'IDAT':
            idat.append(data[i + 8:i + 8 + n])
        i += 12 + n
    w, h = int.from_bytes(hdr[0:4], 'big'), int.from_bytes(hdr[4:8], 'big')
    depth, ctype, inter = hdr[8], hdr[9], hdr[12]
    if depth != 8 or ctype not in (2, 6) or inter != 0:
        raise ValueError(f'{path}: PNG depth {depth} colour type {ctype} interlace {inter} not supported')
    ch = 3 if ctype == 2 else 4
    raw = np.frombuffer(zlib.decompress(b''.join(idat)), np.uint8).reshape(h, 1 + w * ch)
    out = np.zeros((h, w * ch), np.int64)
    prev = np.zeros(w * ch, np.int64)
    for y in range(h):
        f, x = raw[y, 0], raw[y, 1:].astype(np.int64)
        if f == 0:
            r = x
        elif f == 1:
            r = x.reshape(w, ch).cumsum(0).ravel() % 256
        elif f == 2:
            r = (x + prev) % 256
        else:
            r = np.zeros(w * ch, np.int64)
            for p in range(w):
                s = slice(p * ch, p * ch + ch)
                a = r[(p - 1) * ch:p * ch] if p else np.zeros(ch, np.int64)
                b = prev[s]
                if f == 3:
                    r[s] = (x[s] + (a + b) // 2) % 256
                else:
                    cc = prev[(p - 1) * ch:p * ch] if p else np.zeros(ch, np.int64)
                    pa, pb, pc = np.abs(b - cc), np.abs(a - cc), np.abs(a + b - 2 * cc)
                    pr = np.where((pa <= pb) & (pa <= pc), a, np.where(pb <= pc, b, cc))
                    r[s] = (x[s] + pr) % 256
        out[y], prev = r, r
    return out.reshape(h, w, ch)[:, :, :3].astype(np.uint8)


def psnr(a, b):
    import numpy as np
    if a.shape != b.shape:
        return {'db': None, 'why': f'shapes {a.shape} vs {b.shape}'}
    d = a.astype(np.float64) - b.astype(np.float64)
    mse = float((d * d).mean())
    return {'db': None if mse == 0 else round(10.0 * np.log10(255.0 ** 2 / mse), 3), 'identical': mse == 0,
            'mse': mse, 'max_abs': int(np.abs(d).max()), 'share_diff': round(float((d != 0).any(-1).mean()), 6)}


def maxdiff(a, b):
    import numpy as np
    if a is None or b is None:
        return {'ok': a is None and b is None, 'max_m': None}
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape:
        return {'ok': False, 'max_m': None, 'why': f'shapes {a.shape} vs {b.shape}'}
    m = float(np.abs(a - b).max()) if a.size else 0.0
    return {'ok': m <= TOL_M, 'max_m': m}


def compare_face(d):
    import numpy as np
    R = {p: json.load(open(os.path.join(d, f'{p}.json'))) for p in 'ABC'}
    G = {p: np.load(os.path.join(d, f'{p}_geom.npz')) for p in 'AB'}
    out = {'face': R['A']['face']}
    meshes = {}
    for stage in ('import', 'build'):
        for n in MESHES:
            meshes[f'{stage}_{n}'] = maxdiff(G['A'][f'{stage}_{n}'], G['B'][f'{stage}_{n}'])
    meshes['import_ctx_V0'] = maxdiff(G['A']['import_ctx_V0'], G['B']['import_ctx_V0'])
    out['G1_meshes'] = {'ok': all(v['ok'] for v in meshes.values()),
                        'max_m': max((float('inf') if v['max_m'] is None else v['max_m']) for v in meshes.values()),
                        'per': meshes}
    fr = {}
    for stage in ('import', 'build'):
        fa, fb = R['A'][f'{stage}_frame'], R['B'][f'{stage}_frame']
        fr[f'{stage}_frame'] = maxdiff([fa['ctr'], [fa['span']] * 3] + fa['eyes'],
                                       [fb['ctr'], [fb['span']] * 3] + fb['eyes'])
        la, lb = R['A'][f'{stage}_landmarks'], R['B'][f'{stage}_landmarks']
        if sorted(la) != sorted(lb) or any((la[k] is None) != (lb[k] is None) for k in la):
            fr[f'{stage}_landmarks'] = {'ok': False, 'max_m': None, 'why': 'landmark keys differ'}
        else:
            ks = [k for k in sorted(la) if la[k] is not None]
            fr[f'{stage}_landmarks'] = maxdiff(np.concatenate([la[k] for k in ks]), np.concatenate([lb[k] for k in ks]))
    out['G2_frame_landmarks'] = {'ok': all(v['ok'] for v in fr.values()),
                                 'max_m': max((float('inf') if v['max_m'] is None else v['max_m']) for v in fr.values()),
                                 'per': fr}
    roots = {}
    names = sorted(set(R['A']['roots']) | set(R['B']['roots']))
    for n in names:
        a = G['A'][f'root_{n}'] if f'root_{n}' in G['A'] else None
        b = G['B'][f'root_{n}'] if f'root_{n}' in G['B'] else None
        r = maxdiff(a, b)
        r['count_A'], r['count_B'] = (None if a is None else len(a)), (None if b is None else len(b))
        if a is not None and b is not None and a.shape == b.shape and len(a):
            dd = np.linalg.norm(np.asarray(a, np.float64) - np.asarray(b, np.float64), axis=1)
            r['p99_m'], r['n_over_tol'] = float(np.percentile(dd, 99)), int((np.abs(a - b) > TOL_M).any(1).sum())
        roots[n] = r
    out['G3_roots'] = {'ok': bool(roots) and all(v['ok'] for v in roots.values()), 'per': roots}
    ims = {p: decode_png(os.path.join(d, R[p]['png']['file'])) for p in 'ABC'}
    ab, ac = psnr(ims['A'], ims['B']), psnr(ims['A'], ims['C'])
    out['G4_psnr_AB'] = dict(ab, ok=bool(ab.get('identical') or (ab['db'] is not None and ab['db'] >= PSNR_MIN_DB)))
    out['control_psnr_AC'] = ac
    e4 = R['B']['checks'].get('exit4') or {}
    off_all = bool(e4) and all(e4['off_bytes_equal'].values())
    on_max = max(e4['on_max_m'].values()) if e4 else float('inf')
    out['exit4'] = {'ok': off_all and on_max <= EXIT4_ON_M, 'off_bytes_equal_all': off_all, 'on_max_m': on_max,
                    'armature_modifiers': e4.get('armature_modifiers'),
                    'basis_written_into_shape_keyed_meshes': sum(1 for v in (e4.get('shape_keys') or {}).values() if v)}
    out['refresh_equals_finish'] = R['B']['checks'].get('refresh_equals_finish')
    out['report'] = {'ev_A': R['A']['ev_metered'], 'ev_B_metered': R['B']['ev_metered'],
                     'ev_B_minus_A': float(R['B']['ev_metered']) - float(R['A']['ev_metered']),
                     'ev_used': {p: R[p]['ev_used'] for p in 'ABC'},
                     'lashes_scaling_A': R['A']['checks'].get('lashes_scaling'),
                     'render': {p: R[p]['png'] for p in 'ABC'}, 'render_settings': R['A'].get('render_settings'),
                     'timing': {p: R[p]['timing'] for p in 'ABC'}, 'rest_sha256_B': R['B'].get('rest_sha256')}
    out['pass'] = all(out[k]['ok'] for k in ('G1_meshes', 'G2_frame_landmarks', 'G3_roots', 'G4_psnr_AB', 'exit4'))
    return out


def compare(argv):
    root = arg(argv, '--compare')
    faces = arg(argv, '--faces').split(',')
    res = {'prereg': 'scene_server/tests/PREREG_m0.md', 'faces': {}, 'errors': {}}
    for f in faces:
        try:
            res['faces'][f] = compare_face(os.path.join(root, f))
        except Exception as e:  # noqa: BLE001  (a missing path is a failed face, reported)
            res['errors'][f] = f'{type(e).__name__}: {str(e)[:300]}'
    res['pass'] = not res['errors'] and len(res['faces']) == len(faces) and all(v['pass'] for v in res['faces'].values())
    with open(os.path.join(root, 'gate_result.json'), 'w') as fh:
        json.dump(res, fh, indent=1, default=str)
    for f, v in res['faces'].items():
        print(f, 'PASS' if v['pass'] else 'FAIL', 'G1 %.3g m' % v['G1_meshes']['max_m'],
              'G2 %.3g m' % v['G2_frame_landmarks']['max_m'], 'G3', v['G3_roots']['ok'],
              'PSNR AB', v['G4_psnr_AB'].get('db'), 'identical' if v['G4_psnr_AB'].get('identical') else '',
              'AC', v['control_psnr_AC'].get('db'), 'exit4', v['exit4']['ok'], flush=True)
    for f, e in res['errors'].items():
        print(f, 'ERROR', e, flush=True)
    print('@@M0_GATE@@', 'PASS' if res['pass'] else 'FAIL', flush=True)
    return 0 if res['pass'] else 1


if __name__ == '__main__':
    av = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
    if '--compare' in av:
        sys.exit(compare(av))
    run_path(av)
