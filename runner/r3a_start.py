"""T-START (P26a design note section 3): which face R3a episodes start from, the template neutral
or the pooled mean. Pure numpy, no Blender, no render; summary numbers only.

  A, edit-liveness: the start document plus face.adjust_<f> +3 mm (v2: clamped to the feature's api range, as the
     server clamps summed deltas: eye_width 2.46, eye_height 1.8, upper_lip_height 2.88) through the real FaceAuthority (an R3aFaceAuthority
     in screening mode: weight_parts, then e2lib's rest plus Dtr @ T_place, as backend.rest64; the placed guard is not
     run, ruled 16 Nov), for each of compare_shape's 10 NAMED features: e2lib Features(rest)[f] must move by >= 1.5 mm.
     A start that fails is out. The template start has no face part: weight_parts gives W None, so an edit changes
     nothing (0 mm) and it fails A by construction; the test still runs it through the authority.
  B, reach: over the drawn targets x 10 features, gap = feature(target) - feature(start); the share of pairs with
     |gap| within face.adjust_f's api.json range, and the median |gap|.
  Rule: a start that fails A is out; otherwise the higher B share wins; within 5 points the pooled mean wins.
  Also: the label-free mesh guard (r3a_faces.SharedMeshGuard: the shared label-free guard, G1-G3) on each
  edited pooled-mean face, against the pooled mean itself as G3's reference.

Landmarks are resolved on the pooled mean's rest (never on pool_cache, which holds labels). This is its own process
with scene_server on its sys.path (as a scene process); the runner process never imports it.

  python3 -I -B runner/r3a_start.py --manifest DIR/manifest.json --out DIR2 \
      [--pool-doc POOL.json --pool-doc-sha256 H]
      (the pooled-mean state goes to DIR2)

--pool-doc (the 18 Nov fix, S1): T-START again on the v2 pooled mean of an r3a_pool_v2 pool document
(runner/r3a_presets.py pool), with the people of a v2 draw; the result records the pool (pool_ref). The file is read
at --pool-doc-sha256 (r3a_faces.read_pool_doc: O_NOFOLLOW, that sha256, canonical bytes; review S1). Without it, the
sampler's default: the pinned pool (r3a_markers.SAMPLER is r3a_pool_v2 since the pin patch).
(Before it, r3a_pool_v1.)

--start-person PID:SEED:K:SHA256 (S2, amendment 2026-11-18c): T-START's A and B on an S2 start candidate instead of a
pooled mean: start_of that r3a_trn person, redrawn under the pinned pool with the mesh guard at that state sha256
(r3a_faces.start_state), in a screening authority holding the candidate (r3a_start_person). Not with --pool-doc.
"""
import argparse
import json
import os
import statistics
import sys

BLAS1 = {'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
for _k, _v in BLAS1.items():           # one BLAS thread before numpy loads (numpy is imported lazily here; SHOULD 3)
    os.environ[_k] = _v

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCENE = os.path.join(ROOT, 'scene_server')
STEP_MM = 3.0
LIVE_MM = 1.5
TIE_POINTS = 5.0
API = os.path.join(ROOT, 'design', 'primitives', 'api.json')


def _imports():
    if SCENE not in sys.path:
        sys.path.insert(0, SCENE)
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    import backend as B                                    # noqa: F401  (the scene process's backend)
    import runner.r3a_faces as F
    from measure import shape as SH
    return B, F, SH


def api_ranges(names):
    """{feature: (lo, hi)} of face.adjust_<f>'s delta_mm range in api.json."""
    with open(API) as f:
        api = json.load(f)
    out = {}

    def walk(o):
        if isinstance(o, dict):
            n = o.get('name')
            if isinstance(n, str) and n.startswith('face.adjust_') and n[len('face.adjust_'):] in names:
                arg = next(a for a in o['args'] if a['name'] == 'delta_mm')
                out[n[len('face.adjust_'):]] = tuple(float(x) for x in arg['range'])
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(api)
    missing = sorted(set(names) - set(out))
    if missing:
        raise RuntimeError(f'api.json has no face.adjust range for {missing}')
    return out


def fs_of(ref, sums=None):
    return {'load': ref, 'start': None, 'fit': None, 'mix': {}, 'sum': dict(sums or {})}


class Measure:
    """Features of canonical face states through one authority: rest = Model.rest(W) + Dtr @ T_place."""

    def __init__(self, fa, E, names, V0):
        import numpy as np
        self.np, self.fa, self.E = np, fa, E
        self.feat = E.Features(E.resolve_landmarks(V0, E.topology()))
        self.idx = [E.FNAMES.index(n) for n in names]
        self.names = list(names)

    def rest(self, fs):
        """(rest cm [V, 3], W) or (None, None) when the document has no face part (the template)."""
        kind, lf = self.fa.base_of(fs)
        Wb, Wm, W = self.fa.weight_parts(fs)
        if W is None:
            return None, None
        r = self.fa.model.rest(W)
        if kind == 'load' and lf.t_place is not None:
            r = r + self.fa.model.Dtr @ lf.t_place
        return r, W

    def features(self, rest):
        v = self.feat.of_mesh(rest)
        return {n: float(v[i]) for n, i in zip(self.names, self.idx)}


def step_of(n, ranges):
    """The A step of feature n: +STEP_MM, clamped to face.adjust_n's api range (the server clamps summed deltas)."""
    return min(STEP_MM, ranges[n][1])


def liveness(m, ref, names, ranges):
    """{feature: moved mm} of +step_of(f) on each feature from the start document with face part ref (None: the
    template)."""
    r0, _ = m.rest(fs_of(ref))
    f0 = m.features(r0) if r0 is not None else None
    out, edited = {}, {}
    for n in names:
        r1, W1 = m.rest(fs_of(ref, {f'face.adjust_{n}': step_of(n, ranges)}))
        if r1 is None or f0 is None:
            out[n] = 0.0                                   # no face part: the edit changes nothing
            continue
        out[n] = round(m.features(r1)[n] - f0[n], 4)
        edited[n] = W1
    return out, edited, f0


def reach(f_start, f_targets, ranges):
    gaps = [t[n] - f_start[n] for t in f_targets for n in ranges]
    within = sum(ranges[n][0] <= t[n] - f_start[n] <= ranges[n][1] for t in f_targets for n in ranges)
    return {'pairs': len(gaps), 'within': within, 'share_pct': round(100.0 * within / len(gaps), 2),
            'median_abs_gap_mm': round(statistics.median(abs(g) for g in gaps), 3),
            'max_abs_gap_mm': round(max(abs(g) for g in gaps), 3)}


def decide(a_pool, a_tmpl, b_pool, b_tmpl):
    if not a_pool and not a_tmpl:
        return 'none: both starts fail A (stop and report)'
    if not a_tmpl:
        return 'pooled mean (the template fails A)'
    if not a_pool:
        return 'template (the pooled mean fails A)'
    if b_tmpl['share_pct'] > b_pool['share_pct'] + TIE_POINTS:
        return 'template (B share more than 5 points higher)'
    return 'pooled mean (B share higher, or within 5 points)'


def run(manifest_path, out_dir, pool_doc=None, person=None):
    import numpy as np
    B, F, SH = _imports()
    import e2lib as E
    names = list(SH.NAMED)
    ranges = api_ranges(names)
    with open(manifest_path, 'rb') as f:
        mfst = json.loads(f.read())
    base = os.path.dirname(os.path.abspath(manifest_path))
    inputs = F.Inputs()
    sampler = F.PoolSampler(inputs, F.SharedMeshGuard(inputs), pool_doc=pool_doc)
    if person is not None and pool_doc is not None:
        raise SystemExit('an S2 start candidate is drawn under the pinned pool: no --pool-doc with --start-person')
    pool = F.start_state(sampler, person)          # S2 (amendment 2026-11-18c): a start candidate's start_of
    os.makedirs(out_dir, exist_ok=True)
    pool_path = os.path.join(out_dir, 'pool_mean_state.json')
    data = F.canonical_bytes(pool)
    if os.path.exists(pool_path):
        with open(pool_path, 'rb') as f:
            if f.read() != data:
                raise RuntimeError('pool_mean_state.json exists with other bytes')
    else:
        with open(pool_path + '.tmp', 'wb') as f:
            f.write(data)
        os.replace(pool_path + '.tmp', pool_path)
    pool_sha = F.state_sha256(pool)
    faces = {F.POOL_MEAN_FACE: {'path': pool_path, 'sha256': pool_sha}}
    for row in mfst['people']:
        faces[row['person_id']] = {'path': os.path.join(base, row['dir'], 'state.json'),
                                   'sha256': row['face_state_sha256'], 'block': mfst['block']}
    fa = (F.authority_class()(faces, screening=True, r3a_start_person=person) if person is not None else
          F.authority_class()(faces, screening=True, r3a_pool=sampler.pool_doc))
    pref = {'library': F.LIBRARY_NAME, 'id': F.POOL_MEAN_FACE, 'sha256': pool_sha}
    fa.load(F.LIBRARY_NAME, F.POOL_MEAN_FACE, sha256=pool_sha)
    V0 = fa.model.rest(fa.library_weights(fa.face_of(pref)))
    m = Measure(fa, E, names, V0)
    a_pool, edited, f_pool = liveness(m, pref, names, ranges)
    a_tmpl, _e, _f = liveness(m, None, names, ranges)
    f_targets, gap_cm = [], 0.0
    for row in mfst['people']:
        ref = {'library': F.LIBRARY_NAME, 'id': row['person_id'], 'sha256': row['face_state_sha256']}
        fa.load(F.LIBRARY_NAME, row['person_id'], sha256=row['face_state_sha256'])
        r, _W = m.rest(fs_of(ref))
        f_targets.append(m.features(r))
        # Measure's rest against the scene's own (evaluate, then rest64: no edit, so no edit guard runs)
        gap_cm = max(gap_cm, float(np.abs(r - fa.rest64(fa.evaluate(fs_of(ref)))).max()))
    b_pool = reach(f_pool, f_targets, ranges)
    pass_pool = all(v >= LIVE_MM for v in a_pool.values())
    pass_tmpl = all(v >= LIVE_MM for v in a_tmpl.values())
    # the label-free guard on the edited pooled-mean faces (G3's reference: the pooled mean itself)
    g = sampler.guard
    ref_num = g.numbers(pool)
    guard = {}
    for n, W in edited.items():
        st, _Wx = fa.model.face_dict(W, 'scene_server')
        st = {'id': 'edited', 'coeffs': st['coeffs'], 'patch_weights': st['patch_weights'],
              'n_patches': st.get('n_patches', 22)}
        num = g.numbers(st)
        why = g.G.verdict(num, ref_num)
        guard[n] = {'ok': why == '', 'G1_edge_min_ratio': round(num['edge_min_ratio_to_preset_min'], 4),
                    'G2_blink_pred': round(num['blink_pred'], 4), 'refused_by': why}
    res = {'version': 't_start_v2', 'n_targets': len(f_targets), 'features': names, 'step_mm': STEP_MM,
           'steps_mm': {n: step_of(n, ranges) for n in names},
           'live_mm': LIVE_MM,
           'A': {'pooled_mean': {'pass': pass_pool, 'moved_mm': a_pool},
                 'template': {'pass': pass_tmpl, 'moved_mm': a_tmpl,
                              'why': 'no face part: weight_parts gives W None, edits change nothing'}},
           'B': {'pooled_mean': b_pool,
                 'template': 'not scored: fails A (no face part to measure through the authority)'},
           'per_feature_within_pct': {n: round(100.0 * sum(ranges[n][0] <= t[n] - f_pool[n] <= ranges[n][1]
                                                            for t in f_targets) / len(f_targets), 1) for n in names},
           'guard_on_edited_pool_mean': {'all_ok': all(v['ok'] for v in guard.values()),
                                         'refused': sorted(n for n, v in guard.items() if not v['ok']),
                                         'G2_blink_pred_range': [min(v['G2_blink_pred'] for v in guard.values()),
                                                                 max(v['G2_blink_pred'] for v in guard.values())]
                                         if guard else None,
                                         'per_feature': guard},
           'pool_mean_state_sha256': pool_sha, 'sampler': sampler.name, 'pool': sampler.pool_ref,
           'start_person': None if person is None else {'person_id': person[0], 'face_state_sha256': person[3]},
           'measure_vs_scene_rest_max_mm': gap_cm * 10.0,
           'decision': (decide(pass_pool, pass_tmpl, b_pool, None) if not pass_tmpl else
                        'undecided: the template passes A, and its B needs the template rest (report)')}
    F.no_labels(res, 't_start')
    return res


def load_pool_doc(path, sha256):
    """--pool-doc read at --pool-doc-sha256 (r3a_faces.read_pool_doc), or None without --pool-doc; SystemExit on a
    sha256 without a document, or a document that is not at its sha256, not canonical or a link."""
    if path is None:
        if sha256 is not None:
            raise SystemExit('--pool-doc-sha256 without --pool-doc')
        return None
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    import runner.r3a_faces as F                           # no scene backend: only the reader
    try:
        return F.read_pool_doc(path, sha256)
    except F.R3aFaceError as e:
        raise SystemExit(f'--pool-doc: {e}') from None


def main(argv=None):
    ap = argparse.ArgumentParser(prog='r3a_start.py')
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--pool-doc', default=None, help='an r3a_pool_v2 pool document (r3a_presets.py pool)')
    ap.add_argument('--pool-doc-sha256', default=None, help="the pool document's sha256 (required with --pool-doc)")
    ap.add_argument('--start-person', default=None, metavar='PID:SEED:K:SHA256',
                    help='S2: T-START A/B on a start candidate (start_of that person under the pinned pool)')
    a = ap.parse_args(argv)
    person = None
    if a.start_person is not None:
        parts = a.start_person.split(':')
        if len(parts) != 4 or not parts[1].isdigit() or not parts[2].isdigit():
            raise SystemExit('--start-person is PID:SEED:K:SHA256')
        person = (parts[0], int(parts[1]), int(parts[2]), parts[3])
    if os.path.realpath(a.out).startswith(os.path.realpath(ROOT) + os.sep):
        raise SystemExit('--out must lie outside the repository')
    print(json.dumps(run(a.manifest, a.out, pool_doc=load_pool_doc(a.pool_doc, a.pool_doc_sha256), person=person),
                     sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
