"""Identity faces for the dataset: seeded draws of plausible people from Epic's presets, as a ladder of sampler
settings. chargen mh_trial, 2026-11-10. Pure Python (no numpy): runs on the box and in the stub tests.

  python3 -I identity_spec.py --presets /home/user/mh_lib/presets/preset_coeffs.json --pool pool.json \
          --out /home/user/mh_lib/identities [--levels L0,L1,L2,L3,L4,PR] [--first 1] [--count 200] [--count-l4 50]

Why not anchors: an anchor (anchors_spec.py) is deliberately wide: every patch of Epic's face model takes its own mix of
any presets plus noise of one spread, so that the anchors span the model for the rig blend. A dataset identity must
look like one plausible person: left and right matching.

Sampler v1 (one person = number k; every level of the ladder is the SAME person k with more variation)
  pool     ONE pool: the presets named in the pool file (--pool: a JSON list of preset names, the 28 free presets;
           a preset the presets model misses is left out). Every pick is uniform over the pool.
  base     a whole-face mix of 3-5 presets of the pool, flat Dirichlet weights that sum to exactly 1.              [L0]
  patches  Epic's face model has 22 patches: 7 mirrored pairs (found from the fixed patch weights: centroids mirrored
           in x; scale/identity_stats.py checks them), 7 central face patches and patch 19, the anchor the head is
           placed against. Each pair and each central patch is one GROUP. With probability P_PATCH (0.5) a group takes
           a different mix of 2-4 presets of the same pool: with probability 0.5 it replaces the base mix, otherwise it
           is blended into it with a share drawn from 0.3-0.8. Both patches of a mirrored pair always take the same
           presets and weights. Patch 19 keeps the base mix (its rotation, scale and translation are the same in every
           preset and are copied exactly).                                                                          [L1]
  noise    in WEIGHT space, not on the coefficients: each group's weights move by sigma x d, where d is one random
           direction over the presets of the pool (zero sum, so the weights still sum to exactly 1; scaled so that an
           entry moves by about sigma x its spread over the pool). The face stays inside what the presets span and
           the two patches of a pair move together. Weights slightly outside 0..1 are allowed (the rig blend held at
           1.3 / -0.3). Coefficient noise is not used: it cannot be tied across a mirrored pair unless the two patches'
           coefficients correspond, and three pairs do not even have the same number of coefficients (54 / 53, 54 / 53,
           45 / 44).                                                                         [L2: sigma 0.25, L3: 0.5]
  L4       faces drawn exactly like anchors (anchors_spec.draw_anchor, another seed): the "too wide" reference.
  PR       the presets themselves, for the clay yardstick sheet only (presets are blend ingredients, never characters).

Rules kept from anchors_spec.py: an entry on which all presets of a mix agree is copied exactly (counts and other
structure stay intact); weights sum to exactly 1 in floating point; the result must parse with patch_blocks to the
presets' layout; a face nearer than MIN_PRESET_DIST (0.25) of a preset-to-preset distance to a preset is refused and
drawn again. The guard here is on the WHOLE face, against EVERY preset, in units of the mean distance between two
presets (anchors_spec guards each patch against the presets of its own mix). A refused draw repeats only the step of its
level (base for L0, patch mixes for L1, noise for L2 / L3); the refusals are counted per level in identity_index.json.

The draw of (level, k) depends only on (seed, k): a longer or repeated run gives the same faces, and an existing
state.json with another state is never overwritten.

The weights are the recipe (for a rig blended from the presets' own rigs): state.json holds 'patch_weights', one entry
per group ('0', '1+2', ..., '20+21', and '19' for the anchor patch), each {preset name: weight} summing to exactly 1.
How they follow from the other fields: base = dict(zip(base.presets, base.weights)); a group without its own mix
(patch_mixes[group] is null) and patch 19 take base; a group with its own mix takes patch_mixes[group].mix, which is
(1 - share) x base + share x dict(zip(presets, weights)) with one weight nudged so the sum is exactly 1; at L2 / L3
sigma x the group's noise direction (a zero-sum vector over the pool, from the 'noise' stream of person k) is added
and one weight is nudged again. patch_weights_of(face) gives the 22 per-patch dicts; rebuild(face, presets) gives the
state back entry by entry (`--verify` checks every face on disk).

Arithmetic: every sum here is lr_sum (anchors_spec.lr_sum), a plain left-to-right loop, so a redraw on any Python 3
gives the stored states byte for byte. The builtin sum() of floats is compensated from Python 3.12 on (Neumaier): with
it, 3.12+ drew other weights for most persons (exactify / exact_weights accept a draw on sum(x) == 1.0). math.fsum
stays where it was (exact on every Python).
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import anchors_spec as AS  # noqa: E402

lr_sum = AS.lr_sum              # the left-to-right sum (never the builtin sum(): compensated from Python 3.12 on)
VERSION = 'identity_v1'
SEED = 20261114
PAIRS = ((1, 2), (5, 6), (7, 8), (9, 10), (11, 12), (14, 15), (20, 21))     # mirrored in x (identity_stats.py pairs)
ANCHOR_PATCH = 19
BASE_N = (3, 5)
PATCH_N = (2, 4)
P_PATCH = 0.5
P_REPLACE = 0.5
BLEND_T = (0.3, 0.8)
MIN_PRESET_DIST = AS.MIN_PRESET_DIST
NOISE = {'L0': 0.0, 'L1': 0.0, 'L2': 0.25, 'L3': 0.5}
LADDER = ('L0', 'L1', 'L2', 'L3')
MAX_TRIES = 40


# --------------------------------------------------------------------------------------------- helpers
def stream(seed, k, name, attempt):
    """A random stream of person k: (random.Random, its seed). One stream per step, so that a level adds to the level
    below without changing it."""
    s = int(hashlib.sha256(f'{VERSION}:{seed}:{k}:{name}:{attempt}'.encode()).hexdigest()[:16], 16)
    return random.Random(s), s


def exactify(w):
    """Weights of any sign whose floating-point sum is exactly 1.0: one weight (the largest first) takes the rounding."""
    w = [float(x) for x in w]
    order = sorted(range(len(w)), key=lambda i: -abs(w[i]))
    for strict in (True, False):
        for i in order:
            x = list(w)
            x[i] = 1.0 - math.fsum(x[:i] + x[i + 1:])
            if math.fsum(x) == 1.0 and (lr_sum(x) == 1.0 or not strict):
                return x
    raise RuntimeError('no exact weights')


def load_pool(path):
    """The pool's preset names (basenames) from a JSON list."""
    names = json.load(open(path))
    if not isinstance(names, list) or not all(isinstance(x, str) for x in names):
        raise RuntimeError(f'{path}: the pool file is a JSON list of preset names')
    return names


def make_pool(presets, names):
    """The one pool: the preset keys (sorted) whose basenames are in names."""
    names = set(names)
    pool = [p for p in sorted(presets) if p.split('/')[-1] in names]
    if len(pool) < BASE_N[1]:
        raise RuntimeError(f'the pool has {len(pool)} presets, under {BASE_N[1]}')
    return pool


def groups_of(n_patches, pairs=PAIRS, anchor=ANCHOR_PATCH):
    """Patch groups in patch order: mirrored pairs and single central patches; the anchor patch is in no group."""
    pair_of = {}
    for a, b in pairs:
        pair_of[a] = pair_of[b] = (a, b)
    out, seen = [], set()
    for p in range(n_patches):
        if p == anchor or p in seen:
            continue
        g = pair_of.get(p, (p,))
        out.append(tuple(g))
        seen.update(g)
    return out


def pick(rng, names, weights, n):
    """n different names, each draw with probability proportional to its weight."""
    names, weights, out = list(names), list(weights), []
    for _ in range(n):
        r, acc, i = rng.random() * lr_sum(weights), 0.0, 0
        for i, w in enumerate(weights):
            acc += w
            if r < acc:
                break
        out.append(names.pop(i))
        weights.pop(i)
    return out


def mix_block(presets, wd, s0, s1):
    """One patch block as the mix wd = {preset: weight}; entries on which the presets of the mix agree are copied exactly."""
    names = sorted(wd)
    P = [presets[p] for p in names]
    w = [wd[p] for p in names]
    out = [0.0] * (s1 - s0)
    for i in range(s0, s1):
        c0 = P[0][i]
        if all(p[i] == c0 for p in P):
            out[i - s0] = c0
        else:
            out[i - s0] = lr_sum(w[k] * P[k][i] for k in range(len(P)))
    return out


def dist(a, b):
    return math.sqrt(lr_sum((x - y) ** 2 for x, y in zip(a, b)))


def preset_scale(presets):
    """Mean distance between two presets (whole face state): the unit of the guard and of the diversity numbers."""
    names = sorted(presets)
    d = [dist(presets[a], presets[b]) for i, a in enumerate(names) for b in names[i + 1:]]
    return lr_sum(d) / len(d)


def nearest_preset(v, presets, scale):
    best = min(((dist(v, presets[p]) / scale, p) for p in sorted(presets)), key=lambda x: x[0])
    return round(best[0], 4), best[1]


# --------------------------------------------------------------------------------------------- the draw
class Sampler:
    def __init__(self, presets, pool_names, seed=SEED, pairs=PAIRS):
        self.presets, self.seed = presets, seed
        self.names, self.blocks = AS.check_presets(presets)
        self.pool = make_pool(presets, pool_names)
        self.groups = groups_of(len(self.blocks), pairs)
        self.scale = preset_scale(presets)

    # -- steps
    def person(self, k, attempt):
        """The base mix (uniform picks over the one pool). Returns a dict."""
        rng, s = stream(self.seed, k, 'base', attempt)
        n = rng.randint(*BASE_N)
        pool = self.pool
        chosen = pick(rng, pool, [1.0] * len(pool), n)
        w = AS.exact_weights(rng, n)
        return {'stream_seed': s, 'presets': chosen, 'weights': w, 'pool': list(pool)}

    def patch_mixes(self, k, attempt, base):
        """Per group: None (keeps the base mix) or the new weights {preset: weight} with how they were made."""
        rng, s = stream(self.seed, k, 'patch', attempt)
        pool = base['pool']
        pw = [1.0] * len(pool)
        bw = dict(zip(base['presets'], base['weights']))
        out = {}
        for g in self.groups:
            if rng.random() >= P_PATCH:
                out[g] = None
                continue
            n = rng.randint(*PATCH_N)
            chosen = pick(rng, pool, pw, n)
            w = AS.exact_weights(rng, n)
            t = 1.0 if rng.random() < P_REPLACE else rng.uniform(*BLEND_T)
            comb = {}
            for p, x in bw.items():
                comb[p] = comb.get(p, 0.0) + (1.0 - t) * x
            for p, x in zip(chosen, w):
                comb[p] = comb.get(p, 0.0) + t * x
            comb = {p: x for p, x in comb.items() if x != 0.0}
            names = sorted(comb)
            out[g] = {'presets': chosen, 'weights': w, 'share': t, 'mix': dict(zip(names, exactify([comb[p] for p in names])))}
        return out, s

    def noise_dirs(self, k, attempt, base):
        """Per group one zero-sum direction over the pool; sigma x direction moves an entry by about sigma x its spread."""
        rng, s = stream(self.seed, k, 'noise', attempt)
        pool = base['pool']
        out = {}
        for g in self.groups:
            z = [rng.gauss(0.0, 1.0) for _ in pool]
            m = lr_sum(z) / len(z)
            out[g] = {p: (x - m) / math.sqrt(len(pool) - 1) for p, x in zip(pool, z)}
        return out, s

    # -- a face from its parts
    def build(self, base, pmix, ndir, sigma):
        bw = dict(zip(base['presets'], base['weights']))
        v = list(self.presets[self.names[0]])                    # the patch count and anything outside the blocks
        used = {}
        owner = {ANCHOR_PATCH: None}
        for g in self.groups:
            for p in g:
                owner[p] = g
        for p, (s0, s1) in enumerate(self.blocks):
            g = owner[p]
            wd = dict(bw)
            if g is not None:
                if pmix is not None and pmix.get(g) is not None:
                    wd = dict(pmix[g]['mix'])
                if ndir is not None and sigma > 0.0:
                    for q, d in ndir[g].items():
                        wd[q] = wd.get(q, 0.0) + sigma * d
                    names = sorted(wd)
                    wd = dict(zip(names, exactify([wd[q] for q in names])))
            v[s0:s1] = mix_block(self.presets, wd, s0, s1)
            if g is None or p == g[0]:
                used['19' if g is None else '+'.join(str(x) for x in g)] = wd
        return v, used

    def check(self, v):
        """None when the face passes; otherwise the name of the guard that refuses it."""
        try:
            if AS.patch_blocks(v) != self.blocks:
                return 'layout'
        except RuntimeError:
            return 'layout'
        if not all(math.isfinite(x) for x in v):
            return 'not_finite'
        if nearest_preset(v, self.presets, self.scale)[0] < MIN_PRESET_DIST:
            return 'near_preset'
        return None

    def ladder(self, k):
        """Person k at L0-L3: {level: face dict}. A refusal repeats the step of that level only."""
        out, refused = {}, {lv: {} for lv in LADDER}

        def face(level, base, v, used, attempts, pmix=None):
            near = nearest_preset(v, self.presets, self.scale)
            w_all = [x for wd in used.values() for x in wd.values()]
            groups_new = [] if pmix is None else ['+'.join(str(x) for x in g) for g in self.groups if pmix.get(g) is not None]
            return {'id': f'{level}_{k:04d}', 'version': VERSION, 'level': level, 'k': k, 'seed': self.seed,
                    'base': {'presets': [p.split('/')[-1] for p in base['presets']], 'weights': base['weights']},
                    'groups_with_own_mix': groups_new,
                    'patch_mixes': None if pmix is None else {'+'.join(str(x) for x in g): (None if m is None else {
                        'presets': [p.split('/')[-1] for p in m['presets']], 'weights': m['weights'], 'share': m['share'],
                        'mix': {p.split('/')[-1]: x for p, x in m['mix'].items()}}) for g, m in pmix.items()},
                    'noise_sigma': NOISE[level], 'attempts': dict(attempts),
                    'patch_weights': {g: {p.split('/')[-1]: x for p, x in sorted(wd.items())} for g, wd in used.items()},
                    'weights_min': round(min(w_all), 4), 'weights_max': round(max(w_all), 4),
                    'nearest_preset': near[1].split('/')[-1], 'nearest_preset_in_preset_distances': near[0],
                    'n_patches': len(self.blocks), 'n_entries': len(v), 'coeffs': v}

        att = {}
        for a in range(1, MAX_TRIES + 1):                           # L0: the base
            base = self.person(k, a)
            v, used = self.build(base, None, None, 0.0)
            why = self.check(v)
            if why is None:
                att['base'] = a
                out['L0'] = face('L0', base, v, used, att)
                break
            refused['L0'][why] = refused['L0'].get(why, 0) + 1
        else:
            raise RuntimeError(f'person {k}: no base in {MAX_TRIES} draws')
        for a in range(1, MAX_TRIES + 1):                           # L1: + per-patch mixes
            pmix, _s = self.patch_mixes(k, a, base)
            v, used = self.build(base, pmix, None, 0.0)
            why = self.check(v)
            if why is None:
                att['patch'] = a
                out['L1'] = face('L1', base, v, used, att, pmix)
                break
            refused['L1'][why] = refused['L1'].get(why, 0) + 1
        else:
            raise RuntimeError(f'person {k}: no patch mixes in {MAX_TRIES} draws')
        for level in ('L2', 'L3'):                                  # + weight noise; the same direction unless one is refused
            for a in range(1, MAX_TRIES + 1):
                ndir, _s = self.noise_dirs(k, a, base)
                v, used = self.build(base, pmix, ndir, NOISE[level])
                why = self.check(v)
                if why is None:
                    out[level] = face(level, base, v, used, dict(att, noise=a), pmix)
                    break
                refused[level][why] = refused[level].get(why, 0) + 1
            else:
                raise RuntimeError(f'person {k}: no {level} noise in {MAX_TRIES} draws')
        return out, refused


def patch_weights_of(face):
    """The preset weights of each of the 22 patches of a ladder face (L0-L3): [{preset name: weight}], index = patch.
    They are the face's own drawing weights: 'patch_weights' holds one entry per group ('0', '1+2', ..., and '19' for the
    anchor patch); both patches of a mirrored pair share theirs. Each sums to exactly 1 (math.fsum)."""
    out = [None] * int(face['n_patches'])
    for g, wd in face['patch_weights'].items():
        for p in g.split('+'):
            out[int(p)] = dict(wd)
    if any(w is None for w in out):
        raise RuntimeError(f"{face.get('id')}: patch_weights does not cover every patch")
    return out


def rebuild(face, presets):
    """The face state again from its per-patch preset weights and the presets (the production rule: the same weights mix
    the presets' rigs). Returns the state; equal to face['coeffs'] entry by entry."""
    by_name = {p.split('/')[-1]: p for p in presets}
    names, blocks = AS.check_presets(presets)
    v = list(presets[names[0]])
    for p, wd in enumerate(patch_weights_of(face)):
        s0, s1 = blocks[p]
        v[s0:s1] = mix_block(presets, {by_name[n]: x for n, x in wd.items()}, s0, s1)
    return v


def wide_face(k, presets, seed=SEED):
    """L4: a face drawn exactly like an anchor (every patch its own mix of any presets plus noise of one spread)."""
    a = AS.draw_anchor(800000 + k, presets, seed, AS.SIGMA)
    scale = preset_scale(presets)
    near = nearest_preset(a['coeffs'], presets, scale)
    a.update(id=f'L4_{k:04d}', version=VERSION, level='L4', k=k, kind='drawn like an anchor (the too-wide reference)',
             nearest_preset=near[1].split('/')[-1], nearest_preset_in_preset_distances=near[0])
    return a


def preset_face(path, presets):
    name = path.split('/')[-1]
    safe = ''.join(c if c.isalnum() else '_' for c in name)
    return {'id': f'PR_{safe}', 'version': VERSION, 'level': 'PR', 'preset': name,
            'kind': 'a Creator preset as it is: clay yardstick only, never a character', 'n_entries': len(presets[path]), 'coeffs': list(presets[path])}


def write_face(out, f):
    """<out>/<level>/<id>/state.json; never replaces another state. Returns 'written' / 'kept'."""
    d = os.path.join(out, f['level'], f['id'])
    p = os.path.join(d, 'state.json')
    if os.path.exists(p):
        old = json.load(open(p))
        if old.get('coeffs') != f['coeffs']:
            raise RuntimeError(f'{p} holds another state than this draw (seed, presets or labels changed): not overwritten')
        if all(k in old for k in f):
            return 'kept'
        json.dump(f, open(p + '.tmp', 'w'))                           # the same state with more labels (a newer version of this file)
        os.replace(p + '.tmp', p)
        return 'relabelled'
    os.makedirs(d, exist_ok=True)
    json.dump(f, open(p + '.tmp', 'w'))
    os.replace(p + '.tmp', p)
    return 'written'


def label_of(f):
    return {k: f.get(k) for k in ('level', 'k', 'base', 'groups_with_own_mix', 'noise_sigma', 'attempts', 'patch_weights', 'weights_min',
                                  'weights_max', 'nearest_preset', 'nearest_preset_in_preset_distances', 'preset') if k in f}


def verify(out, presets, levels):
    """Every ladder state on disk again from its per-patch preset weights: {level: {faces, largest difference, weights
    sum to exactly 1 in every patch}}."""
    rep = {}
    for lv in [x for x in levels if x in LADDER]:
        d = os.path.join(out, lv)
        n, worst, exact, missing = 0, 0.0, True, 0
        for cid in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            f = os.path.join(d, cid, 'state.json')
            if not os.path.exists(f):
                continue
            face = json.load(open(f))
            if 'patch_weights' not in face:
                missing += 1
                continue
            n += 1
            worst = max(worst, max(abs(x - y) for x, y in zip(rebuild(face, presets), face['coeffs'])))
            exact &= all(math.fsum(wd.values()) == 1.0 for wd in patch_weights_of(face))
        rep[lv] = {'faces': n, 'without_patch_weights': missing, 'largest_difference_to_the_stored_state': worst, 'weights_sum_to_exactly_1': exact}
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(prog='identity_spec.py')
    ap.add_argument('--presets', required=True, help='{preset path: [face state]} as written by mh_library --mode presets')
    ap.add_argument('--pool', required=True, help='a JSON list of the preset names the draw may use (the 28 free presets)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--levels', default='L0,L1,L2,L3,L4,PR')
    ap.add_argument('--first', type=int, default=1)
    ap.add_argument('--count', type=int, default=200, help='persons k = first .. first + count - 1 for L0-L3')
    ap.add_argument('--count-l4', type=int, default=50)
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--verify', action='store_true', help='draw nothing: rebuild every ladder state on disk from its per-patch preset weights')
    a = ap.parse_args(argv)
    presets = json.load(open(a.presets))
    if a.verify:
        rep = verify(a.out, presets, [x for x in a.levels.split(',') if x])
        print('@@IDENTITY_VERIFY@@', json.dumps(rep))
        return rep
    pool_names = load_pool(a.pool)
    levels = [x for x in a.levels.split(',') if x]
    os.makedirs(a.out, exist_ok=True)
    idx_f = os.path.join(a.out, 'identity_index.json')
    idx = json.load(open(idx_f)) if os.path.exists(idx_f) else {'version': VERSION, 'levels': {}}
    labels = {lv: {} for lv in levels}
    res = {lv: {'written': 0, 'kept': 0, 'relabelled': 0} for lv in levels}
    if any(lv in LADDER for lv in levels):
        S = Sampler(presets, pool_names, a.seed)
        tot = {lv: {} for lv in LADDER}
        for k in range(a.first, a.first + a.count):
            faces, refused = S.ladder(k)
            for lv in LADDER:
                for why, n in refused[lv].items():
                    tot[lv][why] = tot[lv].get(why, 0) + n
                if lv in levels:
                    res[lv][write_face(a.out, faces[lv])] += 1
                    labels[lv][faces[lv]['id']] = label_of(faces[lv])
        for lv in LADDER:
            if lv in levels:
                e = idx['levels'].setdefault(lv, {'runs': []})
                n_ref = lr_sum(tot[lv].values())
                e['runs'] = [r for r in e['runs'] if (r.get('first'), r.get('count'), r.get('seed')) != (a.first, a.count, a.seed)]     # a repeated run counts once
                e['runs'].append({'first': a.first, 'count': a.count, 'seed': a.seed, 'refused': tot[lv], 'refused_draws': n_ref,
                                  'share_refused': round(n_ref / (a.count + n_ref), 4)})
        idx.update(pool=[p.split('/')[-1] for p in S.pool], groups=['+'.join(str(x) for x in g) for g in S.groups],
                   preset_to_preset_distance=round(S.scale, 4), min_preset_dist=MIN_PRESET_DIST,
                   settings={'base_n': BASE_N, 'patch_n': PATCH_N, 'p_patch': P_PATCH,
                             'p_replace': P_REPLACE, 'blend_share': BLEND_T, 'noise_sigma': NOISE})
    if 'L4' in levels:
        for k in range(1, a.count_l4 + 1):
            f = wide_face(k, presets, a.seed)
            res['L4'][write_face(a.out, f)] += 1
            labels['L4'][f['id']] = label_of(f)
        idx['levels']['L4'] = {'runs': [{'first': 1, 'count': a.count_l4, 'seed': a.seed, 'refused': 'anchors_spec redraws a patch near a preset itself'}]}
    if 'PR' in levels:
        for p in sorted(presets):
            f = preset_face(p, presets)
            res['PR'][write_face(a.out, f)] += 1
            labels['PR'][f['id']] = label_of(f)
    for lv in levels:
        lf = os.path.join(a.out, lv, 'labels.json')
        old = json.load(open(lf)) if os.path.exists(lf) else {}
        old.update(labels[lv])
        os.makedirs(os.path.join(a.out, lv), exist_ok=True)
        json.dump(old, open(lf + '.tmp', 'w'), indent=1)
        os.replace(lf + '.tmp', lf)
    json.dump(idx, open(idx_f + '.tmp', 'w'), indent=1)
    os.replace(idx_f + '.tmp', idx_f)
    print('@@IDENTITY_SPEC@@', json.dumps(res), 'refused:', json.dumps({lv: e['runs'][-1].get('refused') for lv, e in idx['levels'].items() if lv in levels and lv in LADDER}),
          '->', a.out)
    return res


if __name__ == '__main__':
    main()
    sys.exit(0)
