"""The conventions preflight oracle_r2's corrections rest on (package R2h-a; review MUST 2, ruled 11:38; fix1b of
12:58 and 13:0x: every step size is measured here). It runs on the real server once P3-P6, P12 and P13 are in, on DEV
faces only, and writes a JSON whose sha256 is pinned as oracle_tables.SOURCES['conventions'] (None until a run passes;
frozen mode refuses None). The JSON's 'constants' are the measured slopes (every oracle_tables 'slope:' name) and
'se' their standard errors; oracle_r2 divides each correction by its slope. A failing run is written too (passed
false); it cannot be pinned. The JSON records its provenance (oracle_calib.provenance: HEAD, dirty flag, api.json and
measure-module sha256, Blender version) for the PREREG_R3a pin step to compare with the running tree (S2), taken at
the run's start and at its end (fix1d, N-c): if anything differs the run fails (check provenance_steady).
Run it after P5 (the sclera row in the start carry) and P6b (the tone-offset start row) are on main: this run is
where the real slope path (P5: the sclera about 34 dL per unit gain) is checked; the dev holds' stand-in measures
have slope 100 and do not test it.

Each face: a fresh generator episode with a kernel, the fixed env. Every slope is a pooled fit over the faces (one
slope, per-face intercepts; se from the residuals), and every face's own slope must be > 0.
  Gated to 1 (conventions; 13:0x item 3: |slope - 1| <= max(K_CONV x se, MIN_TOL), and se <= SE_MAX (fix1c, S1:
  the tolerance must not widen with a noisy fit)):
    view_follows_set_view   set_view yaw -10 / 0 / +10 -> camera_pose(front).yaw_deg ('front' must follow set_view:
                            P4 composes the rendered view as the set_view slot's yaw + the view's offset)
    rotation_moves_key_az   set_hdri rotation 0 / +30 / 330 (-30) -> light(front).key_az_deg, folded about the
                            rotation-0 value (P3: +t moves every direction to azimuth + t)
  Sign-gated only (measured, recorded and used; not gated to 1): slope > K_CONV x se (fix1c, S1: a slope that is
  only noise would make every step huge) and > 0 on every face:
    sclera_slope            sclera gain 0.8 / 0.9 / 1.0 / 1.1 -> compare_colour(ref1, match:ref1, sclera).dL (P5: not
                            linear in L*, about 34 per unit gain near L* 85; the residuals show the curvature)
    tone_lighter_slope      lighter_share -0.05 / 0 / +0.05 -> compare_colour(cheeks).dL
    tone_warmer_slope       warmer_share -0.05 / 0 / +0.05 -> compare_colour(cheeks).db
    face_slopes             face.adjust_<f> summed delta -d / 0 / +d mm -> compare_shape(P2 match:ref1)[f].current_mm,
                            each feature alone, for every feature compare_shape prints (a feature it never prints on
                            any dev face gets no slope: the result then lacks that name and cannot be pinned).
                            d = 3 mm, or the feature's api bound where 3 would clip (fix1d, S-a: face_deltas(),
                            recorded in the result); the calls run -d, +d, +d, -d, so no call and no sum is ever
                            clamped (fix1c's -1.5, +3.0, -1.5 was clamped on eye_height, eye_width and
                            upper_lip_height; it never ran on a real server). The target must stay put: fix1c (S3)
                            |target_mm(d) - target_mm(0)| <= K_CONV x max(se_mm(0), se_mm(d)) at every point, and
                            fix1d (S-a, two-sided by ruling) the pooled slope b_t of target_mm on the delta has
                            |b_t| + K_CONV x se(b_t) < TARGET_SLOPE_MAX: a stale render passes the per-point bound
                            once se_mm >= d / K_CONV, never this one
  printed_features          compare_shape printed in a kernel cell: oracle_r2's printed_features() reads exactly the
                            feature keys of the result (its non-weak features), and at least one.
Every cell fails closed (oracle_calib.ended): a refused cell or a 'clamped to' note stops the run.
The sclera (ruling of 16 Nov on P13's finding, and its rule (d)): the sweep is also fitted with the cube-root model
(oracle_calib.sclera_models: both fits, their residuals, the better fit), report-only. The result's 'choices' record
the oracle's sclera step: 'linear' is the only one R3a has (no measure prints an absolute sclera L*), and oracle_tables
refuses a pin without it or with any other. 'sclera_step_report' (report-only, for full R3) takes the oracle's single
linear step from each sweep point and gives how often the C5 gate fires and the |dL| left (the cube-root fit's
prediction after a step).
"""
import argparse
import ast
import math
import os
import statistics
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
K_CONV = 2.0                       # the gated-to-1 checks: |slope - 1| <= max(K_CONV x se, MIN_TOL) (13:0x item 3)
MIN_TOL = 0.03
SE_MAX = 0.1                       # fix1c (S1): the gated-to-1 checks also need se <= SE_MAX
YAWS = (-10.0, 0.0, 10.0)
ROTS = (0.0, 30.0, 330.0)
SCLERA = (0.8, 0.9, 1.0, 1.1)      # fix1c (S1): wider than 0.9-1.1
SCLERA_STEP = 'linear'             # 16 Nov rule (d): the oracle's only sclera step in R3a (recorded in 'choices')
LIGHTER = WARMER = (-0.05, 0.0, 0.05)
FACE_DELTA_MM = 3.0                # fix1d (S-a): the face sweep's half-width, cut per feature to its api bound
TARGET_SLOPE_MAX = 0.75            # fix1d (S-a), 19 Nov MH calib: |b_t| + K_CONV x se < this (rejects stale 1.0; E9 cross-person eye_height cal_slope=1.68 gives b_t~0.61)
KEYS_LABEL = 'keys'
SLOPES = {   # check -> (oracle_tables slope name, gated to 1)
    'view_follows_set_view': ('slope: camera.set_view.yaw_deg yaw_deg', True),
    'rotation_moves_key_az': ('slope: env.set_hdri.rotation_deg key_az_deg', True),
    'sclera_slope': ('slope: eyes.set_sclera_brightness.gain dL', False),
    'tone_lighter_slope': ('slope: skin.set_tone_offset.lighter_share dL', False),
    'tone_warmer_slope': ('slope: skin.set_tone_offset.warmer_share db', False),
}
CHECKS = tuple(SLOPES) + ('face_slopes', 'printed_features')


def face_slope_name(f):
    return f'slope: face.adjust_{f}.delta_mm current_mm'


def face_deltas(features, api_range):
    """fix1d (S-a): {feature: d}, its sweep's half-width: FACE_DELTA_MM, or the largest delta inside
    face.adjust_<f>.delta_mm's api range from the reset sum 0 where FACE_DELTA_MM would clip (the summed delta since
    the start stays within +-R and each call within the range, SPEC Y-11; d = R itself is not clamped). api_range:
    oracle_cells.api_range (read from api.json when called)."""
    out = {}
    for f in features:
        lo, hi = api_range(f'face.adjust_{f}', 'delta_mm')
        d = min(FACE_DELTA_MM, hi, -lo)
        if not d > 0:
            raise ValueError(f'face.adjust_{f}.delta_mm: range [{lo}, {hi}] leaves no sweep about 0')
        out[f] = d
    return out


def face_sweep(d):
    """fix1d (S-a): one feature's sweep as ('adjust', delta) and ('shape', summed delta) steps: -d, shape, +d (back to
    0), +d, shape, -d (back to 0). Every call is d in size, every sum is -d, 0 or +d: nothing is clamped."""
    return [('adjust', -d), ('shape', -d), ('adjust', d), ('adjust', d), ('shape', d), ('adjust', -d)]


def slope_check(per_face, to_one):
    """The pooled slope (per-face intercepts) and its se; every face's own slope > 0; to_one: also |slope - 1| <=
    max(K_CONV x se, MIN_TOL)."""
    f = CB.pooled_slope(per_face)
    b, se = f['slope'], f['se']
    each = CB.face_slopes(per_face)
    passed = (b is not None and se is not None and b > 0 and bool(each)
              and all(v is not None and v > 0 for v in each.values()))
    if to_one:
        passed = passed and abs(b - 1.0) <= max(K_CONV * se, MIN_TOL) and se <= SE_MAX
    else:
        passed = passed and b > K_CONV * se
    gate = (f'|slope - 1| <= max({K_CONV} x se, {MIN_TOL}) and se <= {SE_MAX}' if to_one
            else f'slope > {K_CONV} x se') + ', slope > 0 on every face'
    return dict(f, face_slopes=each, passed=bool(passed), gate=gate)


def features_check(printed_text, keys, printed_features, face_features):
    """printed_features(printed_text) must equal the result's feature keys (non-weak), and be non-empty."""
    want = sorted(k for k in keys if k in face_features)
    got = sorted(printed_features(printed_text))
    return {'want': want, 'got': got, 'passed': bool(want) and got == want}


def split_keys(text):
    """(the compare_shape print, the keys list) of the check cell's text: its last `keys [...]` line is the keys."""
    lines = (text or '').splitlines()
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].startswith(KEYS_LABEL + ' ['):
            return '\n'.join(lines[:i]), ast.literal_eval(lines[i][len(KEYS_LABEL) + 1:])
    return text or '', []


def target_check(per_face):
    """compare_shape's target_mm must not follow the face's own edits. S3 (fix1c): per face, the target at every
    sweep point stays within K_CONV x the larger se_mm of that point and the 0 point. S-a (fix1d, two-sided by
    ruling): over the faces, the pooled slope b_t of target_mm on the delta (per-face intercepts) has |b_t| + K_CONV x
    se(b_t) < TARGET_SLOPE_MAX, whichever its sign. per_face: {face: (xs, current, targets, ses)}; a missing value
    fails."""
    worst, ok = 0.0, bool(per_face)
    none = {'passed': False, 'worst_ratio': None, 'target_slope': None, 'target_slope_se': None, 'slope_passed': False}
    for face, (xs, _, targets, ses) in per_face.items():
        if 0.0 not in xs:
            return none
        j = list(xs).index(0.0)
        t0, s0 = targets[j], ses[j]
        for x, t, se in zip(xs, targets, ses):
            if not all(isinstance(v, (int, float)) and v == v for v in (t, se, t0, s0)):
                return none
            lim = K_CONV * max(se, s0)
            r = abs(t - t0) / lim if lim > 0 else (0.0 if t == t0 else math.inf)
            worst = max(worst, r)
            ok = ok and r <= 1.0
    f = CB.pooled_slope({face: (xs, targets) for face, (xs, _, targets, _) in per_face.items()})
    b, se = f['slope'], f['se']
    slope_ok = b is not None and se is not None and abs(b) + K_CONV * se < TARGET_SLOPE_MAX
    return {'passed': ok and slope_ok, 'worst_ratio': worst, 'target_slope': b, 'target_slope_se': se,
            'slope_passed': slope_ok}


def sclera_step_report(per_face, slope, gate, lo, hi):
    """Report-only (rule (d) of 16 Nov, data for full R3): the oracle's single linear sclera step from each sweep point
    (gain g, printed dL): the C5 gate fires when |dL| > gate, and then g_new = clip(g - dL / slope, lo, hi); the dL
    left is the face's cube-root fit at g_new (a prediction), or dL itself when the gate does not fire.
    per_face: {face: (gains, dL)}."""
    fits = CB.sclera_models(per_face)['cuberoot_gain']['fits']
    rows = []
    for face, (xs, ys) in sorted(per_face.items()):
        fit = fits.get(face)
        for g, d in CB.finite_pairs(xs, ys):
            fires = abs(d) > gate
            g_new = min(hi, max(lo, g - d / slope)) if fires and slope else g
            left = (fit['A'] * g_new ** (1.0 / 3.0) + fit['C'] if fit is not None else None) if fires else d
            rows.append({'face': face, 'gain': g, 'dL': d, 'gate_fires': fires, 'gain_new': g_new, 'dL_left': left})
    left = sorted(abs(r['dL_left']) for r in rows if r['dL_left'] is not None)
    return {'what': 'report-only: the single linear step from each sweep point; dL left = the cube-root fit at the '
                    'new gain', 'slope': slope, 'gate': gate, 'n': len(rows),
            'gate_fires': sum(1 for r in rows if r['gate_fires']), 'rows': rows,
            'abs_dL_left': {'n': len(left), 'median': statistics.median(left) if left else None,
                            'max': max(left) if left else None, 'sorted': left}}


def sclera_record(per_face, slope, O):
    """The result's sclera entries (16 Nov ruling): both model fits, the report-only single-step report (the gate =
    the oracle's K x noise, its sources named) and the pinned choice of the oracle's sclera step."""
    names = ('k: eyes.sclera', 'noise: measure.compare_colour.dL.sclera')
    report = sclera_step_report(per_face, slope, O.TB.CONSTANTS[names[0]] * O.TB.CONSTANTS[names[1]],
                                *O.api_range('eyes.set_sclera_brightness', 'gain'))
    report['gate_sources'] = {n: O.TB.PROVENANCE.get(n) for n in names}
    return {'sclera_models': CB.sclera_models(per_face), 'sclera_step_report': report,
            'choices': {'sclera_step': SCLERA_STEP}}


def steady(passed, checks, start, end):
    """fix1d (N-c): (passed, checks with 'provenance_steady'): a run whose provenance changed between its start and
    its end fails."""
    changes = CB.provenance_changes(start, end)
    return passed and not changes, dict(checks, provenance_steady={'passed': not changes, 'changes': changes})


def evaluate(faces, printed_features, face_features):
    """faces: {face: {'yaw', 'rot', 'sclera', 'lighter', 'warmer': (xs, ys); 'face': {feature: (xs, current,
    targets, ses)}; 'shape_text': str}}. Returns (passed, checks, constants {slope name: pooled slope}, se {slope
    name: se})."""
    rot = {}
    for face, d in faces.items():
        xs, ys = d['rot']
        y0 = ys[0] if ys and isinstance(ys[0], (int, float)) else None
        rot[face] = ([CB.fold(x) for x in xs],
                     [CB.fold(y - y0) if y0 is not None and isinstance(y, (int, float)) else None for y in ys])
    data = {'view_follows_set_view': {f: d['yaw'] for f, d in faces.items()}, 'rotation_moves_key_az': rot,
            'sclera_slope': {f: d['sclera'] for f, d in faces.items()},
            'tone_lighter_slope': {f: d['lighter'] for f, d in faces.items()},
            'tone_warmer_slope': {f: d['warmer'] for f, d in faces.items()}}
    checks = {c: slope_check(data[c], SLOPES[c][1]) for c in SLOPES}
    constants = {SLOPES[c][0]: checks[c]['slope'] for c in SLOPES if checks[c]['passed']}
    se = {SLOPES[c][0]: checks[c]['se'] for c in SLOPES}
    per_feature = {}
    for feat in face_features:
        per = {face: d['face'][feat] for face, d in faces.items() if feat in (d.get('face') or {})}
        if per:
            per_feature[feat] = slope_check({face: v[:2] for face, v in per.items()}, False)
            per_feature[feat]['target_steady'] = target_check(per)
            per_feature[feat]['passed'] = per_feature[feat]['passed'] and per_feature[feat]['target_steady']['passed']
            se[face_slope_name(feat)] = per_feature[feat]['se']
            if per_feature[feat]['passed']:
                constants[face_slope_name(feat)] = per_feature[feat]['slope']
    checks['face_slopes'] = {'per_feature': per_feature,
                             'unmeasured': [f for f in face_features if f not in per_feature],
                             'passed': bool(per_feature) and all(v['passed'] for v in per_feature.values())}
    per = {}
    for face, d in faces.items():
        text, keys = split_keys(d.get('shape_text', ''))
        per[face] = features_check(text, keys, printed_features, face_features)
    checks['printed_features'] = {'per_face': per, 'passed': bool(per) and all(v['passed'] for v in per.values())}
    complete = sorted(constants) == sorted([SLOPES[c][0] for c in SLOPES] + [face_slope_name(f) for f in face_features])
    passed = all(c['passed'] for c in checks.values()) and complete
    return passed, checks, constants, se


def measure_face(EP, face, refs, hdri, device, library, features, deltas, template='topo:L2_1048', built=None,
                 r3a_stage=None):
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
    ep = EP.Episode(template, mode='generator', budget=400, threads=2, device=device, kernel=True,
                    label=f'r2h-conv-{face}', nice=19, refs=refs,
                    worker_env={'LD_LIBRARY_PATH': '/usr/lib/wsl/lib', 'OMP_NUM_THREADS': '2'}, **ek)
    out = {}
    try:
        if sha is not None:
            ep.load_face(face, library=library, sha256=sha)
        else:
            ep.load_face(face, library=library)

        def cell(label, calls):
            ep.begin(label)
            r = [CB.ok(ep.call(n, **kw), n) for n, kw in calls]
            CB.ended(ep.end(True), label)
            return r

        def measured(meas, kw, key):
            return (cell(meas, [(meas, kw)])[0].get('value') or {}).get(key)

        def sweep(call, arg, vals, view, meas, mk, key, extra=None, reset=None, tier='P1'):
            ys = []
            for v in vals:
                img = cell(f'{call} {v}', [(call, dict(extra or {}, **{arg: v})),
                                           ('render', {'views': [view], 'tier': tier})])[1]
                ys.append(measured(meas, mk(img[0]['image_id']), key))
            cell(f'{call} reset', [(call, dict(extra or {}, **{arg: reset}))])
            return list(vals), ys
        if char_calls:
            cell('char_setup', char_calls)
        cell('setup', [('env.set_hdri', {'hdri_id': hdri, 'rotation_deg': 0.0}),
                       ('eyes.set_sclera_brightness', {'gain': 1.0}),
                       ('skin.set_tone_offset', {'lighter_share': 0.0, 'warmer_share': 0.0})])
        own = lambda iid: {'image': iid}                                                    # noqa: E731
        out['yaw'] = sweep('camera.set_view', 'yaw_deg', YAWS, 'front', 'measure.camera_pose', own, 'yaw_deg',
                           reset=0.0)
        out['rot'] = sweep('env.set_hdri', 'rotation_deg', ROTS, 'front', 'measure.light', own, 'key_az_deg',
                           extra={'hdri_id': hdri}, reset=0.0)
        for key, call, arg, vals, region, mkey, reset in (
                ('sclera', 'eyes.set_sclera_brightness', 'gain', SCLERA, 'sclera', 'dL', 1.0),
                ('lighter', 'skin.set_tone_offset', 'lighter_share', LIGHTER, 'cheeks', 'dL', 0.0),
                ('warmer', 'skin.set_tone_offset', 'warmer_share', WARMER, 'cheeks', 'db', 0.0)):
            out[key] = sweep(call, arg, vals, 'match:ref1', 'measure.compare_colour',
                             lambda iid, region=region: {'ref': 'ref1', 'render': iid, 'region': region}, mkey,
                             reset=reset, tier='P2' if region == 'sclera' else 'P1')

        def shape():
            img = cell('shape render', [('render', {'views': ['match:ref1'], 'tier': 'P2'})])[0]
            return cell('compare_shape', [('measure.compare_shape', {'refs': ['ref1'],
                                                                      'renders': [img[0]['image_id']]})])[0] \
                .get('value') or {}
        s0 = shape()
        out['face'] = {}
        for f in features:
            if f not in s0:
                continue                           # not printed (weak) on this face: no slope from it
            d = deltas[f]
            rows = {0.0: s0[f]}
            for kind, v in face_sweep(d):
                if kind == 'adjust':
                    cell(f'adjust {f} {v:+g}', [(f'face.adjust_{f}', {'delta_mm': v})])
                else:
                    rows[v] = shape().get(f) or {}
            xs = (-d, 0.0, d)
            out['face'][f] = (list(xs), [rows[x].get('current_mm') for x in xs],
                              [rows[x].get('target_mm') for x in xs], [rows[x].get('se_mm') for x in xs])
        r = ep.run_cell('r = cg.render(views=["match:ref1"], tier="P2")\n'
                        's = cg.measure.compare_shape(refs=["ref1"], renders=r)\n'
                        f'print(s)\nprint({KEYS_LABEL!r}, sorted(k for k in s if k != "fit_args"))')
        out['shape_text'] = r['text'] if r.get('ok') else ''
        out['shape_cell_ok'] = bool(r.get('ok'))
    finally:
        ep.close()
    return out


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
    if len(faces) < 2:
        raise SystemExit('--faces: at least 2 dev faces (the slope fits need residual dof)')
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
    O = CB.load_r2(HERE)('r2.oracle_r2')
    deltas = face_deltas(O.FACE_FEATURES, O.api_range)
    t0 = time.time()
    data, prov0, prov1 = CB.collect(
        faces,
        lambda face: measure_face(EP, face, None if refs is None else refs[face], a.hdri, a.device, a.library,
                                  O.FACE_FEATURES, deltas, template=a.template, built=built, r3a_stage=a.r3a_stage),
        lambda: CB.provenance(ROOT, B.BLENDER))
    passed, checks, constants, se = evaluate(data, O.printed_features, O.FACE_FEATURES)
    passed, checks = steady(passed, checks, prov0, prov1)
    payload = {'not_for_training': True, 'what': 'oracle_r2 conventions preflight and measured slopes (MUST 2, fix1b)',
               'passed': passed, 'checks': checks, 'constants': constants, 'se': se, 'faces': faces,
               'library': a.library, 'hdri_given': True, 'device': a.device, 'oracle': O.VERSION,
               'face_deltas': deltas, 'wall_s': round(time.time() - t0, 1), 'provenance': prov0,
               'provenance_end': prov1, 'provenance_changes': checks['provenance_steady']['changes'],
               **sclera_record({face: d['sclera'] for face, d in data.items()}, checks['sclera_slope']['slope'], O)}
    path, sha = CB.write_result(out, 'conventions.json', payload)
    print(json.dumps({'path': path, 'sha256': sha, 'passed': passed,
                      'failed': [k for k, c in checks.items() if not c['passed']]}, indent=1))
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
