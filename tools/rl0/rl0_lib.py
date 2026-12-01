"""RL step 0: the laptop / box side of reward v3 (runner/reward_v3.py): the numeric face model (no
Blender), the truth pack of a task list, and the scoring of written records against it.

The face model is the authority's own (runner/r3a_start.Measure over the pooled-mean start, as r3a_facefit and
tools/r3b/laptop/round_b/mesh_feats.py set it up): rest = Model.rest(W) + Dtr @ t_place. It runs on one BLAS thread
(the authority refuses any other build). The shape term is paid on the project's ONE visible-face region ('seen',
ruled 25 Nov: seen_rule, which runs the repo's one definition in tools/r3b/laptop/round_b/mesh_feats_seen.py;
12,851 points); the old points of the hidden fit ('fit') are logged beside it. Nothing here
reads a grouping of the base heads or any label of a face.

A truth pack is two files, MetaHuman-derived: they stay on D: or on the box, never in git.
  NAME.npz   pids, region_names, fv [2], and per point set S in ('seen', 'fit') (FaceModel.point_sets):
             idx_S [N], region_S [N] (index into region_names), rt_S [P, N, 3] (each person's true points, cm,
             float64), r0_S [N, 3] (the start head's)
  NAME.json  {version, start_sha256, ranges {face.adjust_*: [lo, hi]}, tables {skin, hdri_class},
              people {pid: {task_id, truth: [[call, args]], main_pose: [[call, args]] (photo 1's expression),
                            fit_seen: {face.adjust_*: mm} (the visible-face fit of the 23 controls: the level 1 of
                            the shape term), fit_seen_from: 'file' | 'here', fit_list: the list's own truth.face}}}
"""
import ast
import builtins
import dis
import hashlib
import json
import os
import sys

PACK_VERSION = 'rl0_truth_pack_v2'
SEEN_POINTS = 12851                  # the visible-face region's size on the pooled-mean start head (asserted)
POINT_SETS = ('seen', 'fit')
STEP_MM = 0.5                        # mesh_feats.py's step of the edit Jacobian that picks the face points


class FaceModel:
    """The start head with summed face.adjust_* edits, and drawn people's true heads, as rest meshes (cm)."""

    def __init__(self, tree, start_path, people=None):
        """people: {pid: (state.json path, face_state_sha256)} of drawn people whose true mesh is wanted."""
        for p in (os.path.join(tree, 'runner'),):
            if p not in sys.path:
                sys.path.insert(0, p)
        import r3a_start as S                    # sets one BLAS thread before numpy loads
        import r3a_reach as R
        import r3a_facefit as FF
        import numpy as np
        B, F, _SH = S._imports()
        import e2lib as E
        self.np, self.S, self.R, self.FF, self.B, self.F, self.E, self.tree = np, S, R, FF, B, F, E, tree
        with open(start_path, 'rb') as f:
            self.start_sha256 = hashlib.sha256(f.read()).hexdigest()
        faces = {F.POOL_MEAN_FACE: {'path': start_path, 'sha256': self.start_sha256}}
        self.people = dict(people or {})
        for pid, (path, sha) in self.people.items():
            faces[pid] = {'path': path, 'sha256': sha}
        self.fa = F.authority_class()(faces, screening=True)
        self.pref = {'library': F.LIBRARY_NAME, 'id': F.POOL_MEAN_FACE, 'sha256': self.start_sha256}
        self.fa.load(F.LIBRARY_NAME, F.POOL_MEAN_FACE, sha256=self.start_sha256)
        self.V0 = self.fa.model.rest(self.fa.library_weights(self.fa.face_of(self.pref)))
        names = FF.feature_names(E)
        ranges = S.api_ranges(names)
        self.names = [n for n in names if n in ranges]                 # the 23 fitted controls
        self.m = S.Measure(self.fa, E, self.names, self.V0)
        self.ranges = {k: v for k, v in all_ranges(S.API).items() if k[len('face.adjust_'):] in self.names}

    def built(self, sums, shape=None):
        """The start head with {face.adjust_<f>: summed mm} (each sum clamped to its api range, as the server does),
        on top of face.set_shape's weights when shape is given (the fitter round, 29 Nov: the backend's own path)."""
        s = {}
        for k, v in (sums or {}).items():
            if k not in self.ranges:
                raise ValueError(f'{k}: not one of the fitted face controls')
            lo, hi = self.ranges[k]
            v = min(hi, max(lo, float(v)))
            if v != 0.0:
                s[k] = v
        fs = self.R.fs_of(self.pref, s)
        if shape is not None:
            fs['shape'] = [float(x) for x in shape]
        return self.m.rest(fs)[0]

    def person(self, pid):
        path, sha = self.people[pid]
        ref = {'library': self.F.LIBRARY_NAME, 'id': pid, 'sha256': sha}
        self.fa.load(self.F.LIBRARY_NAME, pid, sha256=sha)
        return self.m.rest(self.R.fs_of(ref))[0]

    def point_sets(self):
        """{'seen': idx, 'fit': idx}, region ids per set, region names.
        seen: the project's visible-face region (seen_rule, the committed rule, on the start head): head-skin vertices in one of the six
              face regions that are the front-most surface in at least one of five views. SEEN_POINTS of them.
        fit:  mesh_feats.py's old face points, the set the hidden 3-D fit minimised its gap on: the 30 % of ALL
              vertices (head skin, teeth, saliva, eyes, lashes) that the 23 fitted controls move most at the start.
        A point's region: its head region, or the mesh it is on when it is not head skin."""
        np, E = self.np, self.E
        r0 = self.built({})
        J = np.stack([(self.built({f'face.adjust_{n}': STEP_MM}) - r0) / STEP_MM for n in self.names], -1)
        moved = np.abs(J).sum((1, 2))
        fit = np.where(moved > np.percentile(moved, 100.0 * (1.0 - self.FF.FACE_SHARE)))[0]
        regs, _iod = E.head_regions(r0)
        head = sorted(k for k in regs if k != 'face')
        names = head + list(OTHER_MESHES)
        rid_all = np.full(len(r0), -1, np.int16)
        for i, k in enumerate(head):
            rid_all[:E.NHEAD][regs[k]] = i
        offs = [int(x) for x in E.OFFS]
        assert len(offs) - 2 == len(OTHER_MESHES) and offs[1] == E.NHEAD, 'the mesh list changed'
        for j in range(1, len(offs) - 1):
            rid_all[offs[j]:offs[j + 1]] = len(head) + j - 1
        assert (rid_all >= 0).all()
        mask, rid_seen, face_regions = seen_rule(self.tree, E, r0)
        seen = np.where(mask)[0]
        if len(seen) != SEEN_POINTS:
            raise ValueError(f'the visible-face region has {len(seen)} points on this start head, not {SEEN_POINTS}')
        assert [names[i] for i in rid_all[seen]] == [face_regions[i] for i in rid_seen]
        return {'seen': seen, 'fit': fit}, {'seen': rid_all[seen], 'fit': rid_all[fit]}, names


SEEN_RULE_FILE = ('tools', 'r3b', 'laptop', 'round_b', 'mesh_feats_seen.py')
SEEN_RULE_NAME = 'region_rule'
SEEN_RULE_GLOBALS = ('E', 'NH', 'REG', 'np')       # what the committed function reads from its file's top level


def _global_names(code):
    out = {i.argval for i in dis.get_instructions(code) if i.opname in ('LOAD_GLOBAL', 'LOAD_NAME')}
    for c in code.co_consts:
        if hasattr(c, 'co_code'):
            out |= _global_names(c)
    return out


def committed_seen_rule(tree):
    """The repo's ONE definition of the visible-face region: the function region_rule(v) of
    tools/r3b/laptop/round_b/mesh_feats_seen.py (commit 80b7f96). That file is a command-line script (importing it
    would run a whole fit), so the function alone is taken from its source: parsed, compiled and returned as
    (code of a module holding only that function, the top-level names it reads). No copy of the rule is kept here.
    ValueError when the file no longer holds exactly one such function or it reads other names than
    SEEN_RULE_GLOBALS (then this loader must be looked at again, never guessed around)."""
    path = os.path.join(tree, *SEEN_RULE_FILE)
    with open(path) as f:
        mod = ast.parse(f.read())
    fns = [n for n in mod.body if isinstance(n, ast.FunctionDef) and n.name == SEEN_RULE_NAME]
    if len(fns) != 1 or [a.arg for a in fns[0].args.args] != ['v']:
        raise ValueError(f'{"/".join(SEEN_RULE_FILE)}: not exactly one {SEEN_RULE_NAME}(v)')
    code = compile(ast.Module(body=fns, type_ignores=[]), path, 'exec')
    fcode = next(c for c in code.co_consts if hasattr(c, 'co_code'))
    reads = sorted(n for n in _global_names(fcode) if not hasattr(builtins, n))
    if reads != sorted(SEEN_RULE_GLOBALS):
        raise ValueError(f'{SEEN_RULE_NAME} reads {reads} from its file, not {sorted(SEEN_RULE_GLOBALS)}')
    return code, reads


def seen_rule(tree, E, v):
    """The project's ONE visible-face region on the mesh v [V, 3] (cm, DNA axes), by the committed
    rule (committed_seen_rule): head-skin vertices in one of the tree's six face regions (e2lib.head_regions; no
    ears, no 'rest') that are the front-most surface in at least one of five views (front, 30 degrees left and
    right, 20 degrees up and down; a depth buffer of head skin, teeth and eyeballs, 2 mm tolerance).
    Returns (mask over all vertices, region id per masked vertex, region names)."""
    import numpy as np
    import blend_compare as BC
    code, _reads = committed_seen_rule(tree)
    reg_names = list(BC.FACE_REGIONS)
    ns = {'np': np, 'E': E, 'NH': int(E.NHEAD), 'REG': reg_names}
    exec(code, ns)                                   # defines the one function; nothing else of the script runs
    mask, rid, _counts = ns[SEEN_RULE_NAME](v)
    return mask, rid, reg_names


OTHER_MESHES = ('teeth', 'saliva', 'eye_left', 'eye_right', 'eyeshell', 'eyelashes', 'eye_edge', 'cartilage')


def all_ranges(api_path):
    """{face.adjust_<f>: (lo, hi)} of every face control in api.json."""
    with open(api_path) as f:
        api = json.load(f)
    out = {}
    for p in api['primitives']:
        if p['name'].startswith('face.adjust_'):
            a = next(x for x in p['args'] if x['name'] == 'delta_mm')
            out[p['name']] = (float(a['range'][0]), float(a['range'][1]))
    return out


def skin_table(B):
    """prim/skin_find's table as reward_v3.texture_distance reads it: per index [wrinkles, stubble, marks], Epic's
    level of each texture attribute scaled to 0..1 (the fields find(kind='skin') shows; no other field is read)."""
    from prim import skin_find as SF
    rows = SF.load_table(B.SKIN_ROOT)
    out = []
    for field in ('wrinkles', 'stubble', 'marks'):
        top = max(r[f'{field}_level'] for r in rows) or 1
        out.append([r[f'{field}_level'] / top for r in rows])
    return [list(x) for x in zip(*out)]


def hdri_classes(manifest_path):
    with open(manifest_path) as f:
        rows = json.load(f)['rows']
    return {r['id']: r['class'] for r in rows}


def truth_calls(row):
    """The true record of a full task as api calls, from its list row (oracle.truth and oracle.looks): env and
    camera of the main photo, skin, eyes, hair. The face is the true mesh, not calls."""
    o = row['oracle']
    t = o['truth']
    return [list(c) for part in (t.get('env') or [], t.get('camera') or [], t.get('skin') or [], o.get('looks') or [])
            for c in part]


def load_pack(prefix):
    import numpy as np
    with open(prefix + '.json') as f:
        doc = json.load(f)
    if doc.get('version') != PACK_VERSION:
        raise ValueError('not a truth pack of this version')
    z = np.load(prefix + '.npz', allow_pickle=False)
    return doc, {k: z[k] for k in z.files}


class Scorer:
    """Scores written records against a truth pack. model: a FaceModel on the pack's start head. points: the point
    set the shape term is paid on ('seen', the ruled one; 'fit' = the old points, for comparison only)."""

    def __init__(self, tree, pack_prefix, model, points='seen'):
        import numpy as np
        if tree not in sys.path:
            sys.path.insert(0, tree)
        from runner import reward_v3 as RW
        self.np, self.RW, self.model, self.points_set = np, RW, model, points
        self.doc, z = load_pack(pack_prefix)
        if model.start_sha256 != self.doc['start_sha256']:
            raise ValueError('the face model is not on the truth pack\'s start head')
        if points not in RW.SHAPE_SCALES:
            raise ValueError(f'points: one of {sorted(RW.SHAPE_SCALES)}')
        self.fv = [int(x) for x in z['fv']]
        names = [str(n) for n in z['region_names']]
        self.sets = {}
        for s in POINT_SETS:
            self.sets[s] = {'idx': z[f'idx_{s}'], 'rt': {str(p): z[f'rt_{s}'][i] for i, p in enumerate(z['pids'])},
                            'regions': {n: z[f'region_{s}'] == i for i, n in enumerate(names)}}
        self.tables = self.doc.get('tables') or {}
        self._rest = {}

    def rest(self, sums):
        """The built head of a face state (reward_v3's: {face.adjust_*: mm}, and face.set_shape's weights under
        reward_v3.SHAPE_CALL when the log set a shape)."""
        sums = dict(sums or {})
        shape = sums.pop(self.RW.SHAPE_CALL, None)
        key = json.dumps([sorted((k, round(float(v), 6)) for k, v in sums.items()),
                          None if shape is None else [round(float(x), 6) for x in shape]])
        if key not in self._rest:
            if len(self._rest) > 256:
                self._rest.clear()
            self._rest[key] = self.model.built(sums, shape=shape)
        return self._rest[key]

    def shape_numbers(self, pid, sums, s):
        ps = self.sets[s]
        pts = self.np.ascontiguousarray(self.rest(sums)[ps['idx']], self.np.float64)
        return self.RW.shape_numbers(pts, ps['rt'][pid], self.fv, ps['regions'])

    def shape_of(self, pid, s=None):
        return lambda sums: self.shape_numbers(pid, sums, s or self.points_set)

    def truth_state(self, pid, start_rows):
        """The true record as a state: the episode's own start rows, then the true calls and the main photo's
        expression (none: at rest)."""
        who = self.doc['people'][pid]
        calls = [dict(c) for c in start_rows] + [{'turn': 0, 'name': n, 'args': a}
                                                  for n, a in list(who['truth']) + list(who.get('main_pose') or [])]
        return self.RW.state_of_log(calls)[1]

    def score(self, rec, tokens, weights=None):
        """(reward block, private numbers) of one written record; the private part also holds the build's gap on
        the other point set ('shape_other': start and final), when the episode was scored."""
        pid = rec['meta']['person_id']
        if pid not in self.doc['people']:
            raise KeyError(f'{pid}: not in the truth pack')
        sf = ((rec['meta'].get('runner') or {}).get('start_face') or {}).get('sha256')
        if sf != self.doc['start_sha256']:
            raise ValueError(f'{pid}: the record started from another head than the truth pack\'s')
        start_rows = [c for c in rec['server_calls'] if c['turn'] < 0]
        s3, s2 = self.RW.SHAPE_SCALES[self.points_set]
        out, priv = self.RW.score_record(rec, self.truth_state(pid, start_rows), self.shape_of(pid), tokens,
                                         self.tables, weights, s3, s2)
        priv['points'] = self.points_set
        if 'shape' in priv:
            try:
                st0, st1 = self.RW.state_of_log(rec['server_calls'])
                priv['shape_other'] = {s: {'start': self.shape_numbers(pid, st0['face'], s),
                                           'final': self.shape_numbers(pid, st1['face'], s)}
                                       for s in POINT_SETS if s != self.points_set}
            except self.RW.LogError:
                pass
        return out, priv


def count_tokens(tree, tokenizer_json, system_text):
    """A function record -> token count, the trainer's count as the export makes it (tools/r3b/export: the whole
    episode as one training sequence, pictures at their token cost)."""
    ex = os.path.join(tree, 'tools', 'r3b', 'export')
    if ex not in sys.path:
        sys.path.insert(0, ex)
    import common as CM
    import chat as C
    from tokenizers import Tokenizer
    tok = C.Tok(Tokenizer.from_file(tokenizer_json))

    def n(rec):
        row = {'id': rec['meta']['runner']['task_id'], 'kind': rec['task']['kind'], 'family': rec['task']['family'],
               'recovery': rec['task'].get('recovery'), 'person_id': rec['meta'].get('person_id'),
               'turns': rec['turns']}
        tagged = CM.messages(row, system_text)
        ids, _labels, _imgs, _ = CM.encode(tok, [m for m, _, _ in tagged], [f for _, f, _ in tagged], False)
        return len(ids)
    return n


def fit_controls(model, idx, target, rounds=3, ridge=None):
    """{face.adjust_<f>: mm}: the fitted controls' edits from the start head that bring the points idx nearest to
    target [N, 3] (cm), by the linear estimate start_head_study.py uses (the edit Jacobian at the start head, ridge
    least squares, a rigid fit of the target onto the current head each round, each edit kept in its api range).
    The yardstick of what the controls can reach on a point set; the hidden 3-D fit (r3a_facefit) is the same idea
    on the 'fit' points with the exact mesh in the loop."""
    np = model.np
    ridge = model.FF.RIDGE if ridge is None else ridge
    names = [f'face.adjust_{n}' for n in model.names]
    key = ('J', idx.tobytes())
    cache = model.__dict__.setdefault('_fit_cache', {})
    if key not in cache:
        r0 = model.built({})[idx]
        J = np.stack([(model.built({n: STEP_MM})[idx] - r0) / STEP_MM for n in names], -1)        # [N, 3, F]
        cache[key] = (r0, J, (J - J.mean(0, keepdims=True)).reshape(-1, len(names)))
    r0, J, Jc = cache[key]
    lo = np.array([model.ranges[n][0] for n in names])
    hi = np.array([model.ranges[n][1] for n in names])
    eye = np.eye(len(names))

    def onto(a, b):
        ca, cb = a.mean(0), b.mean(0)
        U, _s, Vt = np.linalg.svd((a - ca).T @ (b - cb))
        D = np.diag([1.0, 1.0, float(np.sign(np.linalg.det(U @ Vt)))])
        return (a - ca) @ (U @ D @ Vt) + cb

    d, cur = np.zeros(len(names)), r0
    for _ in range(rounds):
        res = onto(target, cur) - cur
        step = np.linalg.lstsq(np.vstack([Jc, ridge * eye]),
                               np.concatenate([(res - res.mean(0)).ravel(), np.zeros(len(names))]), rcond=None)[0]
        d = np.clip(d + step, lo, hi)
        cur = r0 + J @ d
    return {n: round(float(x), 2) for n, x in zip(names, d) if round(float(x), 2) != 0.0}
