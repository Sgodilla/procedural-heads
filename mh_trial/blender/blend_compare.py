"""Is Epic's rig close to linear in face shape? Score locally built rigs against the cloud's own. numpy only.
chargen mh_trial, cost at scale, 2026-11-10.

  python3 -I mh_trial/blender/blend_compare.py poses --spec mh_trial/trial_spec.json --out poses.json
  python3 -I mh_trial/blender/blend_compare.py score --ref M_eval.npz --cand blend=M2_eval.npz --cand floor=F_eval.npz
          [--cand local_rig=C_eval.npz] [--a A_eval.npz --b B_eval.npz] --out <dir>
(the *_eval.npz files come from blender/rig_eval.py: the SAME poses evaluated on each DNA through the converter's
RigLogic rig; V = skin vertices per pose in metres, one topology.)

The experiment (trial_spec 'blend_test'): A and B are two Creator characters, M has the 50/50 mix of their face-model
coefficients; Epic's cloud rigged all three. Candidates for M, all built with no cloud call:
  blend      dna_blend.py mix: neutral mesh, joints, blend-shape deltas, joint behaviour of A and B averaged
  floor      dna_blend.py floor: A's rig unchanged on M's neutral mesh (what "no rig adaptation" costs)
  local_rig  the converter's own convert_to_dna() of a base rig onto M's neutral mesh (rig_local_convert.py)
Measures, per face region, in millimetres, against Epic's M:
  neutral        |V_cand - V_ref| in the neutral: does mixing coefficients equal mixing vertices (shape linearity)?
  posed          |V_cand - V_ref| in every pose: what a user of the rig would see
  displacement   |(V_cand - V_cand_neutral) - (V_ref - V_ref_neutral)|: the rig's own error with the neutral
                 difference taken out (rig linearity); also as a share of the reference motion in that region
  for three pose groups: the neutral, the trial's expression poses, and N random control poses.
Regions come from the reference neutral and its eye centres, in units of the interocular distance (IOD), so no
vertex list of anyone's topology is needed: eyes and lids, brows and forehead, nose, cheeks, mouth and lips, jaw and
chin, ears, and the rest (scalp, neck, bust) which is reported but kept out of the verdict.
Verdict bars (mine, inference): 'close to linear' when, in every face region and both posed groups, the blend's
displacement error p95 is at most max(0.3 mm, 10 % of the reference motion p95) and its neutral p95 is at most 0.5 mm;
'not linear' when any of them is over three times its bar; 'partly' in between. The floor shows the scale of doing
nothing; a blend that is not clearly under the floor is no gain whatever the bars say.
"""
import argparse
import json
import os
import sys

import numpy as np

FACE_REGIONS = ['eyes_lids', 'brows_forehead', 'nose', 'cheeks', 'mouth_lips', 'jaw_chin']
ALL_REGIONS = FACE_REGIONS + ['ears', 'rest']
BAR_DISP_MM, BAR_DISP_REL, BAR_NEUTRAL_MM, NOT_FACTOR = 0.3, 0.10, 0.5, 3.0


def make_poses(spec, n_random=None, seed=None):
    """[{name, group, controls}]: neutral, the spec's expressions, then random poses over the spec's control set."""
    ex = spec['expressions']
    bt = spec.get('blend_test', {})
    n_random = bt.get('random_poses', 50) if n_random is None else n_random
    seed = bt.get('pose_seed', 0) if seed is None else seed
    poses = [{'name': 'neutral', 'group': 'neutral', 'controls': {}}]
    poses += [{'name': e, 'group': 'expressions', 'controls': dict(ex['poses'][e]['mh'])} for e in ex['order'] if e != 'neutral']
    pre = ex.get('mh_control_prefix', 'CTRL_expressions_')
    names = sorted({pre + c for m in ex['arkit_to_mh'].values() for c in m})
    rng = np.random.default_rng(seed)
    for k in range(n_random):
        pick = rng.choice(len(names), size=int(rng.integers(2, 9)), replace=False)
        poses.append({'name': f'random{k:02d}', 'group': 'random',
                      'controls': {names[i]: round(float(rng.uniform(0.2, 1.0)), 3) for i in sorted(pick.tolist())}})
    return poses


def regions(V0, eyes):
    """{region: boolean mask} on the neutral skin (metres, Z up, face towards -Y), from the two eye centres."""
    eyes = np.asarray(eyes, np.float64)
    em = eyes.mean(0)
    iod = float(np.linalg.norm(eyes[0] - eyes[1]))
    x, y, z = (V0[:, 0] - em[0]) / iod, (V0[:, 1] - em[1]) / iod, (V0[:, 2] - em[2]) / iod
    front = y < 0.75                                           # ahead of a plane 0.75 IOD behind the eyes
    r_eye = np.minimum(np.hypot((V0[:, 0] - eyes[0, 0]) / iod, (V0[:, 2] - eyes[0, 2]) / iod),
                       np.hypot((V0[:, 0] - eyes[1, 0]) / iod, (V0[:, 2] - eyes[1, 2]) / iod))
    m = {}
    m['eyes_lids'] = front & (r_eye < 0.38) & (y < 0.45)
    m['brows_forehead'] = front & (z >= 0.22) & (z < 1.25) & (np.abs(x) < 1.15) & ~m['eyes_lids'] & (y < 0.6)
    m['nose'] = front & (np.abs(x) < 0.36) & (z < 0.22) & (z > -0.80) & (y < 0.35) & ~m['eyes_lids']
    m['mouth_lips'] = front & (np.abs(x) < 0.62) & (z <= -0.80) & (z > -1.48) & (y < 0.45)
    m['jaw_chin'] = front & (np.abs(x) < 1.05) & (z <= -1.48) & (z > -2.25) & (y < 0.75)
    taken = m['eyes_lids'] | m['brows_forehead'] | m['nose'] | m['mouth_lips'] | m['jaw_chin']
    m['cheeks'] = front & ~taken & (np.abs(x) < 1.15) & (z < 0.22) & (z > -1.48) & (y < 0.75)
    m['ears'] = ~taken & ~m['cheeks'] & (np.abs(x) >= 1.0) & (np.abs(x) < 1.6) & (z < 0.6) & (z > -1.1) & (y > 0.5) & (y < 2.2)
    m['rest'] = ~(taken | m['cheeks'] | m['ears'])
    return m, iod


def stats(d):
    d = np.asarray(d, np.float64).ravel()
    if not d.size:
        return {'n': 0}
    return {'n': int(d.size), 'mean': round(float(d.mean()), 4), 'p95': round(float(np.percentile(d, 95)), 4), 'max': round(float(d.max()), 4)}


def score_one(ref, cand, masks, groups):
    """Region x group statistics of one candidate against the reference. ref / cand: [P, N, 3] metres."""
    if ref.shape != cand.shape:
        raise ValueError(f'shapes differ: reference {ref.shape}, candidate {cand.shape}')
    e_pos = np.linalg.norm(cand - ref, axis=2) * 1000.0                                   # [P, N] mm
    d_ref = ref - ref[0:1]
    e_disp = np.linalg.norm((cand - cand[0:1]) - d_ref, axis=2) * 1000.0
    mot = np.linalg.norm(d_ref, axis=2) * 1000.0
    out = {}
    for g in sorted(set(groups)):
        rows = np.array([k for k, x in enumerate(groups) if x == g])
        out[g] = {}
        for r in list(masks) + ['face']:
            mk = masks[r] if r != 'face' else np.any([masks[x] for x in FACE_REGIONS], axis=0)
            if not mk.any():
                out[g][r] = {'vertices': 0}
                continue
            mo = stats(mot[np.ix_(rows, mk)])
            dd = stats(e_disp[np.ix_(rows, mk)])
            out[g][r] = {'vertices': int(mk.sum()), 'posed': stats(e_pos[np.ix_(rows, mk)]), 'displacement': dd, 'motion': mo,
                         'displacement_share_of_motion_p95': round(dd['p95'] / mo['p95'], 4) if mo.get('p95', 0) > 1e-6 else None}
    return out


def verdict(sc):
    """'close to linear' / 'partly' / 'not linear' for one candidate's scores, with the worst ratio to its bar."""
    worst, where = 0.0, None
    for r in FACE_REGIONS:
        n = sc.get('neutral', {}).get(r, {})
        if n.get('vertices'):
            k = n['posed']['p95'] / BAR_NEUTRAL_MM
            if k > worst:
                worst, where = k, f"neutral {r}: p95 {n['posed']['p95']} mm (bar {BAR_NEUTRAL_MM})"
        for g in ('expressions', 'random'):
            x = sc.get(g, {}).get(r, {})
            if not x.get('vertices'):
                continue
            bar = max(BAR_DISP_MM, BAR_DISP_REL * x['motion']['p95'])
            k = x['displacement']['p95'] / bar
            if k > worst:
                worst, where = k, f"{g} {r}: displacement p95 {x['displacement']['p95']} mm (bar {round(bar, 3)})"
    word = 'close to linear' if worst <= 1.0 else ('not linear' if worst > NOT_FACTOR else 'partly linear')
    return {'verdict': word, 'worst_ratio_to_bar': round(worst, 3), 'worst': where}


def load(path):
    z = np.load(path, allow_pickle=False)
    return {'V': z['V'].astype(np.float64), 'names': [str(x) for x in z['names']], 'groups': [str(x) for x in z['groups']],
            'eyes': z['eyes'].astype(np.float64), 'meta': json.loads(str(z['meta'])) if 'meta' in z.files else {}}


def score(ref, cands, a=None, b=None):
    masks, iod = regions(ref['V'][0], ref['eyes'])
    R = {'reference': ref.get('meta', {}), 'poses': {g: ref['groups'].count(g) for g in sorted(set(ref['groups']))},
         'vertices': int(ref['V'].shape[1]), 'interocular_mm': round(iod * 1000.0, 2),
         'regions': {r: int(m.sum()) for r, m in masks.items()},
         'bars': {'displacement_mm': BAR_DISP_MM, 'displacement_share_of_motion': BAR_DISP_REL, 'neutral_mm': BAR_NEUTRAL_MM,
                  'not_linear_factor': NOT_FACTOR}, 'candidates': {}}
    if a is not None and b is not None:
        d = np.linalg.norm(a['V'][0] - b['V'][0], axis=1) * 1000.0
        mid = np.linalg.norm(0.5 * (a['V'][0] + b['V'][0]) - ref['V'][0], axis=1) * 1000.0
        R['a_b'] = {r: {'a_to_b_neutral': stats(d[m]), 'vertex_midpoint_to_reference': stats(mid[m])} for r, m in masks.items() if m.any()}
    for name, c in cands.items():
        if c['names'] != ref['names']:
            raise ValueError(f'{name}: pose list differs from the reference')
        sc = score_one(ref['V'], c['V'], masks, ref['groups'])
        R['candidates'][name] = {'meta': c.get('meta', {}), 'scores': sc, **verdict(sc)}
    if 'blend' in R['candidates'] and 'floor' in R['candidates']:
        bl, fl = R['candidates']['blend']['scores'], R['candidates']['floor']['scores']
        R['blend_vs_floor'] = {g: round(bl[g]['face']['displacement']['p95'] / max(fl[g]['face']['displacement']['p95'], 1e-9), 4)
                               for g in ('expressions', 'random') if g in bl and bl[g]['face'].get('vertices')}
    return R


def to_md(R):
    L = ['# Blend test: locally built rigs against the cloud rig of M', '',
         f"{R['vertices']} skin vertices, interocular {R['interocular_mm']} mm; poses: {R['poses']}.", '']
    for name, c in R['candidates'].items():
        L += [f"## {name}: {c['verdict']} (worst ratio to its bar {c['worst_ratio_to_bar']}; {c['worst']})", '',
              '| group | region | vertices | posed error mean / p95 / max mm | displacement error mean / p95 / max mm | reference motion p95 mm | displacement p95 / motion p95 |',
              '|---|---|---|---|---|---|---|']
        for g, rs in c['scores'].items():
            for r in ALL_REGIONS + ['face']:
                x = rs.get(r, {})
                if not x.get('vertices'):
                    continue
                f = lambda s: f"{s['mean']} / {s['p95']} / {s['max']}"                                  # noqa: E731
                L.append(f"| {g} | {r} | {x['vertices']} | {f(x['posed'])} | {f(x['displacement'])} | {x['motion']['p95']} | "
                         f"{x['displacement_share_of_motion_p95'] if x['displacement_share_of_motion_p95'] is not None else '-'} |")
        L.append('')
    if R.get('blend_vs_floor'):
        L += [f"Blend displacement error as a share of the floor's (face, p95): {R['blend_vs_floor']}.", '']
    if R.get('a_b'):
        L += ['| region | A to B neutral distance p95 mm | vertex midpoint of A and B to Epic\'s M p95 mm |', '|---|---|---|']
        L += [f"| {r} | {x['a_to_b_neutral']['p95']} | {x['vertex_midpoint_to_reference']['p95']} |" for r, x in R['a_b'].items()]
    return '\n'.join(L) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(prog='blend_compare.py')
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('poses')
    p.add_argument('--spec', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--n-random', type=int, default=None)
    s = sub.add_parser('score')
    s.add_argument('--ref', required=True)
    s.add_argument('--cand', action='append', default=[], help='name=eval.npz (repeat)')
    s.add_argument('--a', default='')
    s.add_argument('--b', default='')
    s.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    if a.cmd == 'poses':
        poses = make_poses(json.load(open(a.spec)), a.n_random)
        json.dump(poses, open(a.out, 'w'), indent=1)
        print('@@POSES@@', len(poses), a.out)
        return poses
    cands = {}
    for c in a.cand:
        name, _, path = c.partition('=')
        if os.path.exists(path):
            cands[name] = load(path)
        else:
            print('candidate missing, skipped:', c)
    if not cands:
        raise SystemExit('no candidate evaluation found')
    R = score(load(a.ref), cands, load(a.a) if a.a and os.path.exists(a.a) else None, load(a.b) if a.b and os.path.exists(a.b) else None)
    os.makedirs(a.out, exist_ok=True)
    json.dump(R, open(os.path.join(a.out, 'blend_compare.json'), 'w'), indent=1)
    open(os.path.join(a.out, 'blend_compare.md'), 'w').write(to_md(R))
    print('@@BLEND_COMPARE@@', {k: (v['verdict'], v['worst_ratio_to_bar']) for k, v in R['candidates'].items()}, R.get('blend_vs_floor'))
    return R


if __name__ == '__main__':
    main(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else None)
