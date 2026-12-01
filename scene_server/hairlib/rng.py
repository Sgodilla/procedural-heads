"""Per-strand-id random draws (PREREG P16 D1). chargen P16, hairlib core: numpy only.

Every random quantity of strand id i is row i of a FULL-COUNT draw: one numpy Generator per (seed, part tag, group tag)
draws n_full rows of every quantity, in the fixed order of a plan. A strand that a later rule drops still owns its row,
so a count change never shifts another strand's draws. The caller guarantees that n_full depends only on the spec, the
seed, the topology and the reference head (D2), never on the target head's rest.

A tag is zlib.crc32 of a fixed ASCII name: never len(), id() or hash() (legacy hairline_trim seeded with len(group), the
length of the group's NAME: C5.13).
"""
import zlib

import numpy as np

KINDS = ('uniform', 'normal')


def tag(name):
    """The 32-bit tag of a fixed ASCII name (zlib.crc32)."""
    if not isinstance(name, str) or not name or not name.isascii():
        raise ValueError(f'tag name {name!r} is not a non-empty ASCII str')
    return zlib.crc32(name.encode('ascii')) & 0xFFFFFFFF


def _seed(seed):
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or int(seed) < 0:
        raise ValueError(f'seed {seed!r} is not an int >= 0')
    return int(seed)


def stream(seed, part, group):
    """The Generator of one (seed, part, group): numpy.random.default_rng([seed, tag(part), tag(group)])."""
    return np.random.default_rng([_seed(seed), tag(part), tag(group)])


def full_draws(seed, part, group, n_full, plan):
    """Full-count draws. plan: a sequence of (name, kind, width), kind 'uniform' ([0, 1)) or 'normal' (standard
    normal), width >= 1 values per strand. Draws happen in plan order from stream(seed, part, group); returns {name:
    float64 array (n_full,) when width == 1, else (n_full, width)}. Strand id i reads row i of every array."""
    n = int(n_full)
    if n < 0 or n != n_full:
        raise ValueError(f'n_full {n_full!r} is not an int >= 0')
    names = [p[0] for p in plan]
    if len(set(names)) != len(names):
        raise ValueError(f'plan names repeat: {names}')
    rng = stream(seed, part, group)
    out = {}
    for name, kind, width in plan:
        w = int(width)
        if w < 1 or w != width:
            raise ValueError(f'{name}: width {width!r} is not an int >= 1')
        shape = (n,) if w == 1 else (n, w)
        if kind == 'uniform':
            out[name] = rng.random(shape)
        elif kind == 'normal':
            out[name] = rng.standard_normal(shape)
        else:
            raise ValueError(f'{name}: kind {kind!r} is not one of {KINDS}')
    return out
