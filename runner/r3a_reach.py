"""R3a reachability (coordinator ruling): for one block's targets, count those whose per-feature gap from
the start face would need an edit the server refuses on the start face (the shared label-free guard). It
flags; it never drops or replaces a target (that would be an unregistered selection). A block with any flag stops; the
coordinator rules.

Edges (cached once per start face, not per target): for each of compare_shape's 10 named features and each sign,
face.adjust_<f> steps on the start face (moves: weight_parts, then e2lib's rest + Dtr @ T_place, T-START's
measurement) on a grid of GRID_MM out to the api range end (the end itself included); the first refused step is
bisected to FINE_MM. edge_mm = the largest step that passes with every smaller grid step passing (None: the whole
range passes); move_mm = the feature's move at edge_mm. A step that passes again past a refusal is reported
(passes_again), never used. Refused (v2, main b01f414): R3aFaceAuthority.evaluate of the edited face raises, i.e. the
server's own rule for an edited placed face with the shared label-free guard (placed_guard.label_free_guard's
docstring: head geometry, T19, the base's G3 counts, unplaced() v1 guards, then check(): v1 guards, G1, G2, G3);
refused_by names the failing guards ('v1_<why>', 'edge', 'blink', 'eye_edges', 'flips', 'geometry', 'anchor').

Flags: per target and feature, the edit it needs is its gap, feature(target) - feature(start), clamped to the api
range (face.adjust_<f> moves the feature by about its delta: T-START A); flagged when the guard refuses that edit on
the start face, i.e. the side has an edge and |edit| > |edge_mm| (past the first refusal counts as refused, even where
a larger step passes again). Also counted, never flagged here: gaps outside the api range.

Cache (review SHOULD 1): <cache-dir>/key_<sha16>/edges.json, one folder per key; the caller gives one cache folder
per start face (ReachRunner: start_<sha16>/). The key: the version, the start's sha256, the guard and its pins, the
api ranges, the grid, and the code shas (this file, r3a_start.py (Measure), r3a_faces.py (the authority),
backend.py (evaluate), placed_guard.py (the shared guard), e2lib.py, controls_anchored.npz). A changed key reads
another folder; a cache file whose own key is not the key is refused.

Its own process (scene_server on its path, as a scene process), with an audit hook: any open of a label file
(presets_meta, u9_labels, the PR states, pool_cache, the quarantine, a library state file under /identities/) is
counted and reported; the builder refuses a result with any. Counts and person ids only, no image.

  python3 -I -B runner/r3a_reach.py --people DIR/reach_people.json --start START/state.json --cache-dir START
"""
import argparse
import hashlib
import json
import os
import re
import sys

BLAS1 = {'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
for _k, _v in BLAS1.items():           # one BLAS thread before numpy loads (numpy is imported lazily here; SHOULD 3)
    os.environ[_k] = _v

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
VERSION = 'r3a_reach_v2'
GRID_MM = 0.25
FINE_MM = 0.01
GUARD_NAME = 'R3aFaceAuthority.evaluate: placed_guard.label_free_guard, the server rule (R1-LF, main b01f414)'
LABEL_PATHS = ('presets_meta', 'u9_labels', '/identities/PR', 'pool_cache', 'quarantine')


def label_open(path):
    """True for an open the count must never make (the label files, any library state file)."""
    return any(x in path for x in LABEL_PATHS) or ('/identities/' in path and path.endswith('state.json'))


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def code_shas(paths):
    """{name: sha256} of the code and data the edges depend on (review SHOULD 1)."""
    return {name: file_sha256(p) for name, p in sorted(paths.items())}


def edge_key(start_sha256, guard_pins, ranges, step, fine, code):
    """(key, its sha256) of one start face's edge cache: every input of the edges."""
    key = {'version': VERSION, 'start_sha256': start_sha256, 'guard': GUARD_NAME,
           'guard_pins_sha256': hashlib.sha256(canon(guard_pins)).hexdigest(),
           'ranges': {f: list(r) for f, r in ranges.items()}, 'grid_mm': step, 'fine_mm': fine, 'code': dict(code)}
    return key, hashlib.sha256(canon(key)).hexdigest()


def read_cache(cache_dir, key, ksha):
    """(edges or None, the file's path): the key's own folder; a file there holding another key is refused."""
    path = os.path.join(cache_dir, f'key_{ksha[:16]}', 'edges.json')
    if not os.path.exists(path):
        return None, path
    with open(path, 'rb') as fh:
        c = json.loads(fh.read())
    if c.get('key') != key:
        raise SystemExit('the edge cache does not hold this key')
    return c['edges'], path


def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def grid(bound, step):
    """|steps| from step to bound (bound itself included), rounded to 1e-6 mm."""
    out, d = [], step
    while d < bound - 1e-9:
        out.append(round(d, 6))
        d += step
    out.append(round(bound, 6))
    return out


def refused_by(text):
    """The failing guards named in a PlacedFaceRefusal's text, as short codes ('+'-joined; no number kept)."""
    codes = []
    m = re.search(r'v1 guard (\w+)', text)
    if m:
        codes.append('v1_' + m.group(1))
    for pat, code in ((r'\bG1 \d', 'edge'), (r'\bG2 predicted blink', 'blink'), (r'eye-region edges', 'eye_edges'),
                      (r'flipped triangles', 'flips')):
        if re.search(pat, text):
            codes.append(code)
    return '+'.join(codes) or 'other'


class Probe:
    """The server's verdict on one single-feature edit of the start face ('' = served; else refused_by's codes) and
    the feature's move."""

    def __init__(self, m, fa, pref, B, FL):
        self.m, self.fa, self.pref, self.B, self.FL = m, fa, pref, B, FL
        self.f0 = m.features(m.rest(fs_of(pref))[0])
        self.n = 0

    def verdict(self, fs):
        try:
            self.fa.evaluate(fs)
        except self.B.PlacedFaceRefusal as e:
            return refused_by(str(e))
        except self.B.FaceGeometryError:
            return 'geometry'
        except self.FL.FaceLibraryError as e:
            if 'anchor patch' in str(e):
                return 'anchor'
            raise
        return ''

    def __call__(self, f, delta):
        self.n += 1
        fs = fs_of(self.pref, {f'face.adjust_{f}': delta})
        why = self.verdict(fs)
        r, _W = self.m.rest(fs)
        return why, self.m.features(r)[f] - self.f0[f]


def side_edge(probe, f, sign, bound, step=GRID_MM, fine=FINE_MM):
    last_ok, first_bad, why_bad, again = 0.0, None, None, False
    for d in grid(abs(bound), step):
        why, _mv = probe(f, sign * d)
        if why == '':
            if first_bad is None:
                last_ok = d
            else:
                again = True
        elif first_bad is None:
            first_bad, why_bad = d, why
    if first_bad is None:
        return {'edge_mm': None, 'move_mm': None, 'refused_by': None, 'passes_again': False}
    lo, hi = last_ok, first_bad
    while hi - lo > fine + 1e-9:
        mid = round(0.5 * (lo + hi), 6)
        if probe(f, sign * mid)[0] == '':
            lo = mid
        else:
            hi = mid
    move = probe(f, sign * lo)[1] if lo > 0 else 0.0
    return {'edge_mm': round(sign * lo, 4), 'move_mm': round(move, 4), 'refused_by': why_bad,
            'first_refused_mm': round(sign * hi, 4), 'passes_again': again}


def edges(probe, ranges, step=GRID_MM, fine=FINE_MM):
    return {f: {'+': side_edge(probe, f, +1, hi, step, fine), '-': side_edge(probe, f, -1, lo, step, fine)}
            for f, (lo, hi) in ranges.items()}


def flags(f_start, f_targets, ranges, edge):
    """[(index, feature, sign, edit)] of the flagged (target, feature) pairs, and the outside-range count."""
    out, outside = [], 0
    for i, t in enumerate(f_targets):
        for f, (lo, hi) in ranges.items():
            g = t[f] - f_start[f]
            if not lo <= g <= hi:
                outside += 1
            c = min(max(g, lo), hi)
            if c == 0:
                continue
            e = edge[f]['+' if c > 0 else '-']
            if e['edge_mm'] is not None and abs(c) > abs(e['edge_mm']):
                out.append((i, f, '+' if c > 0 else '-', round(c, 4)))
    return out, outside


def run(people_path, start_path, cache_dir, step=GRID_MM, fine=FINE_MM):
    sys.path.insert(0, HERE)
    import r3a_start as S
    B, F, SH = S._imports()
    import e2lib as E
    names = list(SH.NAMED)
    ranges = S.api_ranges(names)
    with open(people_path, 'rb') as fh:
        mfst = json.loads(fh.read())
    base = os.path.dirname(os.path.abspath(people_path))
    inputs = F.Inputs()
    sampler = F.PoolSampler(inputs, None)              # the pooled mean only: no draw, so no draw guard
    with open(start_path, 'rb') as fh:
        data = fh.read()
    start = json.loads(data)
    if start.get('id') != F.POOL_MEAN_FACE or data != F.canonical_bytes(F.start_state(sampler)):
        raise SystemExit('the start state is not the pooled mean (the start slot: r3a_faces.start_state)')
    ssha = hashlib.sha256(data).hexdigest()
    faces = {F.POOL_MEAN_FACE: {'path': start_path, 'sha256': ssha}}
    for row in mfst['people']:
        faces[row['person_id']] = {'path': os.path.join(base, row['dir'], 'state.json'),
                                   'sha256': row['face_state_sha256']}
    fa = F.authority_class()(faces, screening=True)
    pref = {'library': F.LIBRARY_NAME, 'id': F.POOL_MEAN_FACE, 'sha256': ssha}
    fa.load(F.LIBRARY_NAME, F.POOL_MEAN_FACE, sha256=ssha)
    V0 = fa.model.rest(fa.library_weights(fa.face_of(pref)))
    m = S.Measure(fa, E, names, V0)
    import placed_guard as PG
    FLm = F.facelib()
    probe = Probe(m, fa, pref, B, FLm)
    if probe.verdict(fs_of(pref)) != '':
        raise SystemExit('the unedited start face is refused')
    code = code_shas({'r3a_reach.py': os.path.abspath(__file__), 'r3a_start.py': os.path.abspath(S.__file__),
                      'r3a_faces.py': os.path.abspath(F.__file__), 'backend.py': os.path.abspath(B.__file__),
                      'placed_guard.py': os.path.abspath(PG.__file__),
                      'e2lib.py': os.path.abspath(E.__file__),
                      'controls_anchored.npz': os.path.join(fa.e2out, 'controls_anchored.npz')})
    key, ksha = edge_key(ssha, F.guard_pins(PG, fa.libs.root('identity_v1')), ranges, step, fine, code)
    edge, cache = read_cache(cache_dir, key, ksha)
    cached = edge is not None
    if not cached:
        edge = edges(probe, ranges, step, fine)
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        with open(cache + '.tmp', 'wb') as fh:
            fh.write(canon({'key': key, 'edges': edge, 'probes': probe.n}))
        os.replace(cache + '.tmp', cache)
    f_targets = []
    for row in mfst['people']:
        ref = {'library': F.LIBRARY_NAME, 'id': row['person_id'], 'sha256': row['face_state_sha256']}
        fa.load(F.LIBRARY_NAME, row['person_id'], sha256=row['face_state_sha256'])
        f_targets.append(m.features(m.rest(fs_of(ref))[0]))
    fl, outside = flags(probe.f0, f_targets, ranges, edge)
    pids = [row['person_id'] for row in mfst['people']]
    flagged = sorted({pids[i] for i, *_ in fl})
    res = {'version': VERSION, 'guard': GUARD_NAME, 'start_sha256': ssha, 'edges_key_sha256': ksha,
           'edges_cached': cached, 'grid_mm': step, 'fine_mm': fine, 'n_targets': len(pids),
           'n_flagged': len(flagged), 'flagged': [{'person_id': pids[i], 'feature': f, 'sign': sg, 'edit_mm': c}
                                                 for i, f, sg, c in fl],
           'gaps_outside_api_range': outside,
           'edges': {f: {s: {k: v for k, v in e.items() if k in ('edge_mm', 'move_mm', 'refused_by', 'passes_again')}
                         for s, e in d.items()} for f, d in edge.items()}}
    F.no_labels(res, 'reach')
    return res


def fs_of(ref, sums=None):
    return {'load': ref, 'start': None, 'fit': None, 'mix': {}, 'sum': dict(sums or {})}


def main(argv=None):
    hits = []

    def hook(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes)):
            if label_open(os.fsdecode(args[0])):          # the library state files too
                hits.append(1)
    sys.addaudithook(hook)
    ap = argparse.ArgumentParser(prog='r3a_reach.py')
    ap.add_argument('--people', required=True)
    ap.add_argument('--start', required=True)
    ap.add_argument('--cache-dir', required=True)
    ap.add_argument('--grid', type=float, default=GRID_MM)
    a = ap.parse_args(argv)
    for p in (a.people, a.start, a.cache_dir):
        if os.path.realpath(p).startswith(os.path.realpath(ROOT) + os.sep):
            raise SystemExit(f'{p}: outside the repository only')
    res = run(a.people, a.start, a.cache_dir, step=a.grid)
    res['flagged_opens'] = len(hits)
    print(json.dumps(res, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
