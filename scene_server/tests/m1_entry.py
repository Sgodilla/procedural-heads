"""M1 entry gate (a): the groom-free P2 check (the coordinator's 4b ruling). WP1. Numbers and rules:
scene_server/tests/PREREG_m1_entry.md (written and hashed before any run; nothing here changes them).

The Blender side is scene_server/tests/m0_gate.py exactly as committed in b532623 (paths A, B and C of PREREG_m0),
run in one fresh Blender process per face, camera and path on a DERIVED trace: the pilot v2 trace's build calls minus
the groom, makeup and garment calls, then one camera.set. This file only derives those traces and compares the
results.

  python3 -I scene_server/tests/m1_entry.py derive --trace <pilot v2 trace.json> --face p001 --out <dir>/p001
      -> <dir>/p001/{s1,s2,s3,s4}.json (laptop, at staging; the box checks their sha256)
  python3 -I scene_server/tests/m1_entry.py compare --root <entry dir> --faces p001,p021,p108,p112,p163 [--out <json>]
      -> <entry dir>/entry_result.json (or --out); logs its own md5 and m0_gate.py's to analysis_md5.log in the same
      folder BEFORE it reads any result
"""
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(HERE)
ROOT = os.path.dirname(SS)
PREREG = os.path.join(HERE, 'PREREG_m1_entry.md')
# PREREG_m1_entry.md section 3 (copied, not re-derived)
KEEP = ('head.import', 'stage.setup', 'look.iris', 'look.eye_occlusion', 'look.eye_wet', 'look.bust_match',
        'look.skin_dark')
DROP = ('lashes.', 'hair.', 'brows.', 'beard.', 'makeup.', 'garment.')
_FRAME = {'focal_mm': 85.0, 'fstop': 5.6, 'offset_x': 0.0, 'roll': 0.0}
CAMS = {'s1': dict(_FRAME, yaw=0.0, pitch=3.0, face_frac=0.36, face_y=0.45, dof=True),
        's2': dict(_FRAME, yaw=35.0, pitch=5.0, face_frac=0.36, face_y=0.45, dof=True),
        's3': dict(_FRAME, yaw=-35.0, pitch=4.0, face_frac=0.36, face_y=0.45, dof=True),
        's4': dict(_FRAME, yaw=78.0, pitch=2.0, face_frac=0.33, face_y=0.44, dof=False)}
PSNR_MIN_DB = 60.0
FACES = ('p001', 'p021', 'p108', 'p112', 'p163')
TEMPLATE = 'p052'


def arg(argv, name, default=None):
    return argv[argv.index(name) + 1] if name in argv and argv.index(name) + 1 < len(argv) else default


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def log_md5(files, log_path):
    """Batch-1 rule: the analysis code's md5s go to a log BEFORE any detection."""
    t = time.strftime('%Y-%m-%d %H:%M:%S %Z')
    lines = []
    for f in files:
        with open(f, 'rb') as fh:
            lines.append(f'{t}  {hashlib.md5(fh.read()).hexdigest()}  {os.path.basename(f)}')
    with open(log_path, 'a') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)


# ============================================================================================ derive (laptop)
def derive_calls(trace, face):
    """{cam: [calls]} for one pilot v2 trace: the build calls (before the first env.* call) minus DROP, which must
    leave exactly KEEP in order, then an env.* marker (m0_gate.run_path ends the build at the first env.* call) and the
    camera. Anything else in the build is an error, never silently kept or dropped."""
    calls = trace['calls']
    k = next(i for i, c in enumerate(calls) if c['tool'].startswith('env.'))
    build, dropped = [], []
    for c in calls[:k]:
        if c['tool'] in KEEP:
            build.append({'tool': c['tool'], 'args': c['args']})
        elif c['tool'].startswith(DROP):
            dropped.append(c['tool'])
        else:
            raise ValueError(f'{face}: build call {c["tool"]} is neither kept nor dropped by the PREREG')
    if tuple(c['tool'] for c in build) != KEEP:
        raise ValueError(f'{face}: kept calls {[c["tool"] for c in build]} are not {list(KEEP)}')
    if build[0]['args'].get('head') != face:
        raise ValueError(f'{face}: the trace imports {build[0]["args"].get("head")}')
    out = {}
    for cam, a in CAMS.items():
        out[cam] = {'calls': build + [{'tool': 'env.lights_clear', 'args': {}}, {'tool': 'camera.set', 'args': dict(a)}],
                    'dropped': dropped}
    return out


def derive(argv):
    tp, face, od = arg(argv, '--trace'), arg(argv, '--face'), arg(argv, '--out')
    with open(tp) as f:
        trace = json.load(f)
    os.makedirs(od, exist_ok=True)
    src = {'file': os.path.basename(tp), 'sha256': sha256_file(tp)}
    for cam, d in derive_calls(trace, face).items():
        doc = {'what': 'M1 entry gate (a): a derived trace (PREREG_m1_entry.md section 3)', 'face': face,
               'camera': cam, 'derived_from': src, 'dropped': d['dropped'], 'calls': d['calls']}
        p = os.path.join(od, f'{cam}.json')
        with open(p, 'w') as f:
            json.dump(doc, f, sort_keys=True, indent=1)
        print(face, cam, 'kept', len(d['calls']) - 2, 'dropped', d['dropped'], sha256_file(p)[:16])


# ============================================================================================ compare
def compare(argv):
    root = arg(argv, '--root')
    faces = (arg(argv, '--faces') or ','.join(FACES)).split(',')
    out = arg(argv, '--out') or os.path.join(root, 'entry_result.json')     # the laptop's recompute writes elsewhere
    od = os.path.dirname(os.path.abspath(out))
    os.makedirs(od, exist_ok=True)
    gate_py = os.path.join(HERE, 'm0_gate.py')
    log_md5([os.path.abspath(__file__), gate_py], os.path.join(od, 'analysis_md5.log'))
    sys.path.insert(0, HERE)
    import m0_gate as G                                   # decode_png, psnr, compare_face: PREREG_m0's analysis code
    if G.PSNR_MIN_DB != PSNR_MIN_DB:
        raise SystemExit('m0_gate.PSNR_MIN_DB differs from the pre-registered 60 dB')
    res = {'prereg': 'scene_server/tests/PREREG_m1_entry.md',
           'prereg_sha256': sha256_file(PREREG) if os.path.isfile(PREREG) else None,
           'rule': f'every face and camera: PSNR(A, B) >= {PSNR_MIN_DB} dB and PSNR(A, C) >= {PSNR_MIN_DB} dB (8-bit RGB, '
                   'whole frame; identical counts as a pass)', 'faces': {}, 'errors': {}}
    n_pairs = n_pass = 0
    lo = {'AB': None, 'AC': None}
    for f in faces:
        res['faces'][f] = {}
        for cam in CAMS:
            d = os.path.join(root, f, cam)
            n_pairs += 1
            try:
                v = G.compare_face(d)
                R = {p: json.load(open(os.path.join(d, f'{p}.json'))) for p in 'BC'}
                bc = G.psnr(G.decode_png(os.path.join(d, R['B']['png']['file'])),
                            G.decode_png(os.path.join(d, R['C']['png']['file'])))
            except Exception as e:  # noqa: BLE001  (a missing or broken result is a failed pair, reported)
                res['errors'][f'{f}/{cam}'] = f'{type(e).__name__}: {str(e)[:300]}'
                continue
            ab, ac = v['G4_psnr_AB'], v['control_psnr_AC']
            ok_ab = bool(ab.get('identical') or (ab.get('db') is not None and ab['db'] >= PSNR_MIN_DB))
            ok_ac = bool(ac.get('identical') or (ac.get('db') is not None and ac['db'] >= PSNR_MIN_DB))
            for k, x in (('AB', ab), ('AC', ac)):
                db = float('inf') if x.get('identical') else x.get('db')
                if db is not None and (lo[k] is None or db < lo[k][0]):
                    lo[k] = (db, f'{f}/{cam}')
            rep = v['report']
            res['faces'][f][cam] = {
                'pass': ok_ab and ok_ac, 'psnr_AB': {k: ab.get(k) for k in ('db', 'identical', 'mse', 'max_abs', 'share_diff')},
                'psnr_AC': {k: ac.get(k) for k in ('db', 'identical', 'mse', 'max_abs', 'share_diff')},
                'report_psnr_BC': bc,
                'report_G1_max_m': v['G1_meshes']['max_m'], 'report_G1_ok_1um': v['G1_meshes']['ok'],
                'report_G2_max_m': v['G2_frame_landmarks']['max_m'], 'report_exit4': v['exit4'],
                'report_refresh_equals_finish': v['refresh_equals_finish'],
                'report_ev': {'A': rep['ev_A'], 'B_metered': rep['ev_B_metered'], 'B_minus_A': rep['ev_B_minus_A'],
                              'used': rep['ev_used']},
                'report_render': {p: {k: rep['render'][p].get(k) for k in ('sha256', 'res', 'render_s', 'spp', 'denoiser')}
                                  for p in 'ABC'},
                'report_timing': rep['timing'], 'report_rest_sha256_B': rep['rest_sha256_B']}
            n_pass += ok_ab and ok_ac
    res.update(n_pairs=n_pairs, n_pass=n_pass, lowest_db=lo)
    res['pass'] = not res['errors'] and n_pairs == len(faces) * len(CAMS) and n_pass == n_pairs
    with open(out, 'w') as fh:
        json.dump(res, fh, indent=1, default=str)
    for f in faces:
        for cam, v in res['faces'][f].items():
            print(f, cam, 'PASS' if v['pass'] else 'FAIL', 'AB', v['psnr_AB']['db'], 'AC', v['psnr_AC']['db'],
                  'BC', v['report_psnr_BC'].get('db'), 'G1 %.3g m' % v['report_G1_max_m'], flush=True)
    for k, e in res['errors'].items():
        print(k, 'ERROR', e, flush=True)
    print('@@M1_ENTRY@@', 'PASS' if res['pass'] else 'FAIL', f'{n_pass}/{n_pairs}', 'lowest', lo, flush=True)
    return 0 if res['pass'] else 1


if __name__ == '__main__':
    av = sys.argv[1:]
    what = av[0] if av else ''
    if what == 'derive':
        derive(av)
    elif what == 'compare':
        sys.exit(compare(av))
    else:
        print(__doc__)
        sys.exit(1)
