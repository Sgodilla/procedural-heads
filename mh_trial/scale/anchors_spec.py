"""Anchor faces for the MetaHuman library: seeded draws of wide face states. chargen mh_trial, 2026-11-10.

An anchor is a face whose rig Epic's cloud makes once; rigs of new faces are then blended locally from anchors, per
face region (out/mh_trial/blend2). Anchors must span every patch of Epic's face model, so each patch of an anchor is
drawn on its own:

  * the face state is Epic's serialised vector (ue/mh_generate.patch_blocks): [number of patches], then per patch
    [scale 1, rotation quaternion 4 (x, y, z, w; used raw, not normalised), translation 3, coefficient count 1,
    N coefficients] (layout checked 2026-11-11, see scale/face_model.py; earlier notes had quaternion 4 then scale 1);
  * every patch takes its own random mix of 3-5 Creator presets (any of them), weights summing to exactly 1, plus Gaussian
    noise of `sigma` (1.0) x the per-entry spread of the presets of that mix;
  * an entry on which all presets of the mix agree is copied exactly (counts and other structure must stay intact, see
    mh_generate.blend_shape), and so is the leading patch count;
  * the result must parse with patch_blocks to the same layout as the presets, or the draw is refused.

Presets are blend ingredients only: a patch that lands within a quarter of a preset-to-preset distance of one of its
own presets is drawn again (same rule as blend_shape, per patch).

Pure Python (no numpy): runs on the box, in the editor's Python and in the stub tests.
Arithmetic: every float sum is lr_sum (below), a plain left-to-right loop. Python 3.12 made the builtin sum() of floats
compensated (Neumaier), which draws other weights and states than the anchors and the v1 library (drawn with the old
left-to-right sum; WP4, 12 Nov 2026). math.fsum stays where it was: it is exact on every Python.
  python3 -I anchors_spec.py --presets /home/user/mh_lib/presets/preset_coeffs.json --out /home/user/mh_lib/anchors \
          --first 1 --count 40 [--seed 20261110] [--sigma 1.0]
Writes <out>/<id>/state.json per anchor ({id, seed, sigma, coeffs, patches: [{presets, weights, ...}]}) and
<out>/anchors_index.json. An existing state.json is never overwritten (the cloud rig beside it belongs to that state):
the draw of an id depends only on (seed, id), so a re-run or a longer run gives the same anchors.
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys

SIGMA = 1.0
N_MIN, N_MAX = 3, 5
SEED = 20261110
MIN_PRESET_DIST = 0.25          # of the mean preset-to-preset distance of the mix, per patch (blend_shape's rule)
VERSION = 'anchors_v1'


def lr_sum(xs, start=0):
    """sum() as Python had it before 3.12: ((start + x0) + x1) + ..., in the order given. Never the builtin sum() (it
    compensates floats from 3.12 on) and never math.fsum (exact): the stored states were drawn with this loop."""
    acc = start
    for x in xs:
        acc = acc + x
    return acc


def patch_blocks(v):
    """Same parse as ue/mh_generate.patch_blocks (kept here so the spec has no Unreal-side import)."""
    n, i, out = int(round(v[0])), 1, []
    for _ in range(n):
        if i + 8 >= len(v):
            raise RuntimeError(f'face state does not parse: patch header beyond the end ({i} of {len(v)})')
        N = int(round(v[i + 8]))
        out.append((i, i + 9 + N))
        i += 9 + N
    if i != len(v):
        raise RuntimeError(f'face state does not parse: {n} patches end at {i}, length {len(v)}')
    return out


def anchor_id(k):
    return f'an{k:04d}'


def exact_weights(rng, n):
    """n positive weights whose floating-point sum is exactly 1.0 (flat Dirichlet, last weight takes the rounding)."""
    for _ in range(200):
        g = [rng.gammavariate(1.0, 1.0) for _ in range(n)]
        t = lr_sum(g)
        w = [x / t for x in g]
        w[-1] = 1.0 - math.fsum(w[:-1])
        if min(w) > 0.02 and math.fsum(w) == 1.0 and lr_sum(w) == 1.0:
            return w
    raise RuntimeError('no exact weight draw in 200 tries')


def check_presets(presets):
    """All presets must share one layout. Returns (names, blocks)."""
    names = sorted(presets)
    if len(names) < N_MAX:
        raise RuntimeError(f'only {len(names)} presets: need at least {N_MAX}')
    blocks = patch_blocks(presets[names[0]])
    for p in names:
        if len(presets[p]) != len(presets[names[0]]) or patch_blocks(presets[p]) != blocks:
            raise RuntimeError(f'preset {p} has another patch layout')
    return names, blocks


def draw_patch(rng, presets, names, s0, s1, sigma):
    """One patch block: (values, info). Mix of 3-5 presets + noise; agreed entries exact."""
    n = rng.randint(N_MIN, N_MAX)
    pick = rng.sample(names, n)
    w = exact_weights(rng, n)
    P = [presets[p][s0:s1] for p in pick]
    L = s1 - s0
    out, moved = [0.0] * L, 0
    for i in range(L):
        col = [P[k][i] for k in range(n)]
        if all(x == col[0] for x in col):
            out[i] = col[0]                                   # structure or a shared value: exact
            continue
        m = lr_sum(col) / n
        sd = math.sqrt(lr_sum((x - m) ** 2 for x in col) / n)
        out[i] = lr_sum(w[k] * col[k] for k in range(n)) + rng.gauss(0.0, sigma) * sd
        moved += 1

    def dist(a, b):
        return math.sqrt(lr_sum((a[i] - b[i]) ** 2 for i in range(L)))
    pair = [dist(P[x], P[y]) for x in range(n) for y in range(x + 1, n)]
    scale = lr_sum(pair) / len(pair)
    near = min(dist(out, p) for p in P) / scale if scale > 0 else None
    return out, {'presets': pick, 'weights': w, 'entries_drawn': moved, 'entries_exact': L - moved,
                 'nearest_preset_in_preset_distances': None if near is None else round(near, 4)}


def draw_anchor(k, presets, seed=SEED, sigma=SIGMA):
    """Anchor number k (1-based): {'id', 'seed', 'sigma', 'coeffs', 'patches'}. Depends on (seed, k) only."""
    names, blocks = check_presets(presets)
    cid = anchor_id(k)
    sub = int(hashlib.sha256(f'{VERSION}:{seed}:{cid}'.encode()).hexdigest()[:16], 16)
    rng = random.Random(sub)
    v = list(presets[names[0]])                               # the patch count and anything outside the blocks
    info = []
    for p, (s0, s1) in enumerate(blocks):
        for attempt in range(1, 21):
            vals, pi = draw_patch(rng, presets, names, s0, s1, sigma)
            near = pi['nearest_preset_in_preset_distances']
            if near is None or near >= MIN_PRESET_DIST:
                break
        else:
            raise RuntimeError(f'{cid} patch {p}: 20 draws all within {MIN_PRESET_DIST} of a preset')
        pi.update(patch=p, start=s0, end=s1, attempts=attempt)
        v[s0:s1] = vals
        info.append(pi)
    if patch_blocks(v) != blocks:
        raise RuntimeError(f'{cid}: the drawn state does not parse to the presets\' layout')
    if not all(math.isfinite(x) for x in v):
        raise RuntimeError(f'{cid}: non-finite entry')
    return {'id': cid, 'version': VERSION, 'seed': seed, 'draw_seed': sub, 'sigma': sigma, 'n_patches': len(blocks),
            'n_entries': len(v), 'coeffs': v, 'patches': info}


def write_anchor(out, a):
    """<out>/<id>/state.json; never replaces an existing state (its rig belongs to it). Returns 'written' / 'kept'."""
    d = os.path.join(out, a['id'])
    f = os.path.join(d, 'state.json')
    if os.path.exists(f):
        old = json.load(open(f))
        if old.get('coeffs') != a['coeffs']:
            raise RuntimeError(f"{f} holds another state than this draw (seed or presets changed): not overwritten")
        return 'kept'
    os.makedirs(d, exist_ok=True)
    tmp = f + '.tmp'
    json.dump(a, open(tmp, 'w'))
    os.replace(tmp, f)
    return 'written'


def main(argv=None):
    ap = argparse.ArgumentParser(prog='anchors_spec.py')
    ap.add_argument('--presets', required=True, help='{preset path: [face state]} as written by mh_library --mode presets')
    ap.add_argument('--out', required=True)
    ap.add_argument('--first', type=int, default=1)
    ap.add_argument('--count', type=int, default=40)
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--sigma', type=float, default=SIGMA)
    a = ap.parse_args(argv)
    presets = json.load(open(a.presets))
    names, blocks = check_presets(presets)
    os.makedirs(a.out, exist_ok=True)
    idx_f = os.path.join(a.out, 'anchors_index.json')
    idx = json.load(open(idx_f)) if os.path.exists(idx_f) else {'version': VERSION, 'anchors': {}}
    res = {'written': 0, 'kept': 0}
    for k in range(a.first, a.first + a.count):
        an = draw_anchor(k, presets, a.seed, a.sigma)
        res[write_anchor(a.out, an)] += 1
        used = sorted({p for pi in an['patches'] for p in pi['presets']})
        idx['anchors'][an['id']] = {'seed': a.seed, 'sigma': a.sigma, 'presets_used': len(used),
                                    'mix_sizes': [len(pi['presets']) for pi in an['patches']]}
    idx.update(presets=len(names), patches=len(blocks), entries=len(presets[names[0]]),
               patch_sizes=[s1 - s0 - 9 for s0, s1 in blocks])
    json.dump(idx, open(idx_f + '.tmp', 'w'), indent=1)
    os.replace(idx_f + '.tmp', idx_f)
    print(f"@@ANCHORS_SPEC@@ {a.first}..{a.first + a.count - 1}: {res['written']} written, {res['kept']} kept; "
          f"{len(names)} presets, {len(blocks)} patches, {len(presets[names[0]])} entries -> {a.out}")
    return res


if __name__ == '__main__':
    main()
    sys.exit(0)
