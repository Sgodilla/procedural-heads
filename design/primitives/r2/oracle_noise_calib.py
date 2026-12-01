"""The calibration-residual run that pins oracle_r2's printed-noise constants (package R2h-a; re-ruled at 11:38,
review SHOULD 12: the worker never varies the Cycles seed, so repeat renders of one state are identical and a repeat
sd is not the noise; this script replaces oracle_repeat_sd.py).

oracle_r2's C5 gates for light, camera and colour compare a printed difference with K x a noise, because those
measures print no noise of their own. Here the noise is the residual sd of each measure against KNOWN set values, on
DEV faces only (never eval_people, never the test people gen000-gen049): each face gets a fresh generator episode
(the trusted control driver, no kernel), the fixed env, and these sweeps, each from the face's start state:
  camera.set_view yaw_deg -10 -5 0 +5 +10        -> camera_pose(front).yaw_deg       linear model (fix1b: the
                                                     slope is measured, not assumed 1)
  env.set_hdri rotation_deg 0 15 30 330 345        -> light(front).key_az_deg          linear model on the circle
                                                     (known value: the rotation, signed: 330 = -30)
  skin.set_tone_offset lighter_share -0.05 0 +0.05 -> compare_colour(cheeks).dL       linear model
  eyes.set_sclera_brightness gain 0.95 1.0 1.05    -> compare_colour(sclera).dL       linear model
  face.adjust_nose_length / adjust_jaw_width -1.5 0 +1.5 mm -> compare_shape current_mm   linear model
                                                     (report-only: compare_shape prints its own se_mm; the residual
                                                     sd is set beside the printed se_mm as a check)
The noise constant of each gate is the pooled residual sd (oracle_calib.pooled_sd) of its sweep:
  noise: measure.camera_pose.yaw_deg            <- the yaw sweep
  noise: measure.light.key_az_deg               <- the rotation sweep
  noise: measure.compare_colour.de2000.cheeks   <- the lighter_share sweep's dL residual (de2000 near the reference
                                                   is |dLab|; its noise is taken as the dL residual's: a proxy, named)
  noise: measure.compare_colour.dL.sclera       <- the sclera sweep
A degenerate (0) or missing sd gives no constant: the result's 'constants' then lacks the name, and oracle_tables
refuses the pin (it must provide exactly the four names). Never a Claude read or estimate: the numbers are the
measures' own. Renders and sessions stay on D:; the result JSON holds summary numbers. fix1d (N-c): the provenance is
taken at the run's start and at its end; if anything differs the result has no constants (refused) and the exit
code is 1. Every cell fails closed (oracle_calib.ended): a refused cell or a 'clamped to' note stops the run.
The sclera sweep is also fitted with the cube-root model (16 Nov ruling; oracle_calib.sclera_models): both fits and
their residuals are recorded; the noise constant stays the linear model's residual sd.

    CHARGEN_LAPTOP=1 nice -n 19 ~/venvs/chargen-model/bin/python -I -B \\
        design/primitives/r2/oracle_noise_calib.py --out /data/chargen_data/agent_tmp/r2h_oracle/noise/<run> \\
        --faces L2_xxxx,... --refs-json REFS.json --hdri <id> [--device GPU]
REFS.json: {face_id: [ref records as the runner gives them]} (P4: a match render needs the reference's records).
Needs P3 (env), P4 (match:), P5 and P6 (sclera, tone offset), P12 and P13 (measures) on the real server.
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
try:
    from . import oracle_calib as CB
except ImportError:
    sys.path.insert(0, HERE)
    import oracle_calib as CB

PRIM = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(PRIM))
SS = os.path.join(ROOT, 'scene_server')
AGENT_VIEW, MATCH = 'front', 'match:ref1'
FACE_SWEEP = ('nose_length', 'jaw_width')
SWEEPS = {   # name -> (set call, arg, known values, measure, region, key, image, model, known(x))
    'noise: measure.camera_pose.yaw_deg': ('camera.set_view', 'yaw_deg', (-10.0, -5.0, 0.0, 5.0, 10.0),
                                           'measure.camera_pose', None, 'yaw_deg', AGENT_VIEW, 'linear'),
    'noise: measure.light.key_az_deg': ('env.set_hdri', 'rotation_deg', (0.0, 15.0, 30.0, 330.0, 345.0),
                                        'measure.light', None, 'key_az_deg', AGENT_VIEW, 'linear_circular'),
    'noise: measure.compare_colour.de2000.cheeks': ('skin.set_tone_offset', 'lighter_share', (-0.05, 0.0, 0.05),
                                                    'measure.compare_colour', 'cheeks', 'dL', MATCH, 'linear'),
    'noise: measure.compare_colour.dL.sclera': ('eyes.set_sclera_brightness', 'gain', (0.95, 1.0, 1.05),
                                                'measure.compare_colour', 'sclera', 'dL', MATCH, 'linear'),
}
FACE_DELTAS = (-1.5, 0.0, 1.5)
UNITS = 5 + 5 + 3 + 4 * 3 + 4 * len(FACE_SWEEP) * len(FACE_DELTAS)


def known(name, v):
    """The known value a sweep's set value means for its measure (a rotation of 330 is a turn of -30)."""
    return CB.fold(v) if SWEEPS[name][1] == 'rotation_deg' else v


def stats(values):
    """values: {face: {name: {'x': [...], 'y': [...]}}} (names: SWEEPS and 'face: <feature>'). Returns {name: pooled
    stats}; face rows are report-only."""
    names = list(SWEEPS) + [f'face: {f}' for f in FACE_SWEEP]
    out = {}
    for n in names:
        model = SWEEPS[n][7] if n in SWEEPS else 'linear'
        per = {face: (d[n]['x'], d[n]['y']) for face, d in values.items() if n in d}
        out[n] = CB.pooled_sd(per, model)
    return out


def constants(st):
    """The oracle_tables 'noise' block the run supports: {name: pooled sd}, without degenerate or missing ones."""
    return {n: st[n]['pooled_sd'] for n in SWEEPS if st.get(n) and st[n]['pooled_sd'] and not st[n]['degenerate']}


def result(values, ses, prov0, prov1):
    """The result's numbers: the stats and the constants, none if the provenance changed during the run (fix1d,
    N-c: oracle_tables refuses a result without exactly the four names and an empty provenance_changes)."""
    st = stats(values)
    changes = CB.provenance_changes(prov0, prov1)
    n = 'noise: measure.compare_colour.dL.sclera'
    sclera = {face: (d[n]['x'], d[n]['y']) for face, d in values.items() if n in d}
    return {'not_for_training': True, 'what': 'oracle_r2 printed-noise calibration residuals (SHOULD 12)',
            'values': values, 'printed_se_mm': ses, 'stats': st, 'constants': {} if changes else constants(st),
            'sclera_models': CB.sclera_models(sclera), 'provenance': prov0, 'provenance_end': prov1,
            'provenance_changes': changes}


def measure_face(EP, face, refs, hdri, device, library, template='topo:L2_1048', built=None, r3a_stage=None):
    auth, sha, char_calls = None, None, []
    if r3a_stage is not None:
        auth, sha, stage_refs, char_calls = CB.r3a_stage_face(ROOT, r3a_stage, face)
        if refs is None:
            refs = stage_refs
    ek = {}
    if auth is not None:
        ek['face'] = auth
    if built is not None:
        ek['built'] = built
    ep = EP.Episode(template, mode='generator', budget=UNITS + 4, threads=2, device=device, kernel=False,
                    label=f'r2h-noise-{face}', nice=19, refs=refs,
                    worker_env={'LD_LIBRARY_PATH': '/usr/lib/wsl/lib', 'OMP_NUM_THREADS': '2'}, **ek)
    vals, se = {}, {}
    try:
        if sha is not None:
            ep.load_face(face, library=library, sha256=sha)
        else:
            ep.load_face(face, library=library)

        def cell(label, calls):
            ep.begin(label)
            out = [CB.ok(ep.call(n, **kw), n) for n, kw in calls]
            CB.ended(ep.end(True), label)
            return out
        if char_calls:
            cell('char_setup', char_calls)
        setup_calls = [('env.set_hdri', {'hdri_id': hdri, 'rotation_deg': 0.0})]
        if built and 'eyes' in built:
            setup_calls.append(('eyes.set_sclera_brightness', {'gain': 1.0}))
        if built and 'skin' in built:
            setup_calls.append(('skin.set_tone_offset', {'lighter_share': 0.0, 'warmer_share': 0.0}))
        cell('setup', setup_calls)
        for name, (call, arg, xs, meas, region, key, view, _model) in SWEEPS.items():
            ys = []
            for v in xs:
                kw = {arg: v} if call != 'env.set_hdri' else {'hdri_id': hdri, arg: v}
                tier = 'P2' if region == 'sclera' else 'P1'
                img = cell(f'{name} {v}', [(call, kw), ('render', {'views': [view], 'tier': tier})])[1]
                iid = img[0]['image_id']
                mk = {'image': iid} if region is None else {'ref': 'ref1', 'render': iid, 'region': region}
                ys.append((cell(f'measure {v}', [(meas, mk)])[0].get('value') or {}).get(key))
            reset = {arg: (0.0 if call != 'eyes.set_sclera_brightness' else 1.0)}
            if call == 'env.set_hdri':
                reset['hdri_id'] = hdri
            cell(f'reset {call}', [(call, reset)])
            vals[name] = {'x': [known(name, v) for v in xs], 'y': ys}
        for f in FACE_SWEEP:
            ys, done = [], 0.0
            for d in FACE_DELTAS:
                calls = [(f'face.adjust_{f}', {'delta_mm': d - done})] if d != done else []
                done = d
                img = cell(f'face {f} {d}', calls + [('render', {'views': [MATCH], 'tier': 'P2'})])[-1]
                v = (cell('compare_shape', [('measure.compare_shape', {'refs': ['ref1'],
                                                                      'renders': [img[0]['image_id']]})])[0]
                     .get('value') or {}).get(f) or {}
                ys.append(v.get('current_mm'))
                se.setdefault(f, []).append(v.get('se_mm'))
            vals[f'face: {f}'] = {'x': list(FACE_DELTAS), 'y': ys}
    finally:
        ep.close()
    return vals, se


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--faces', required=True)
    ap.add_argument('--refs-json', required=True)
    ap.add_argument('--hdri', required=True)
    ap.add_argument('--device', default='GPU', choices=('GPU', 'CPU'))
    ap.add_argument('--library', default='identity_v21')
    ap.add_argument('--template', default='topo:L2_1048')
    ap.add_argument('--r3a-stage', default=None)
    a = ap.parse_args(argv)
    faces = [f for f in a.faces.split(',') if f]
    bad = CB.refused_ids(faces)
    if bad:
        raise SystemExit(f'refused: {bad} (dev faces only: never eval_people, never gen000-gen049)')
    out = CB.out_dir(a.out)
    import json
    refs = None
    if a.refs_json != 'stage':
        with open(a.refs_json) as f:
            refs = json.load(f)
    os.makedirs(out, exist_ok=True)
    os.environ['CHARGEN_SESSION_BASE'] = os.path.join(out, 'sessions')
    os.makedirs(os.environ['CHARGEN_SESSION_BASE'], mode=0o700, exist_ok=True)
    sys.path.insert(0, SS)
    import episode as EP
    import backend as B
    built = B.R3A_BUILT if str(a.template).startswith('mh:') else None
    t0 = time.time()
    got, prov0, prov1 = CB.collect(
        faces,
        lambda face: measure_face(EP, face, None if refs is None else refs[face], a.hdri, a.device, a.library,
                                  template=a.template, built=built, r3a_stage=a.r3a_stage),
        lambda: CB.provenance(ROOT, B.BLENDER))
    values, ses = {f: v for f, (v, _) in got.items()}, {f: s for f, (_, s) in got.items()}
    payload = result(values, ses, prov0, prov1)
    payload.update({'faces': faces, 'library': a.library, 'hdri_given': True, 'device': a.device,
                    'wall_s': round(time.time() - t0, 1)})
    path, sha = CB.write_result(out, 'noise_calib.json', payload)
    print(json.dumps({'path': path, 'sha256': sha, 'constants': payload['constants'],
                      'provenance_changes': payload['provenance_changes'],
                      'complete': sorted(payload['constants']) == sorted(SWEEPS)}, indent=1))
    return 1 if payload['provenance_changes'] else 0


if __name__ == '__main__':
    sys.exit(main())
