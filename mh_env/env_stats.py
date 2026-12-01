"""The numbers of the HDRIs (env_meter.stats_from_rgb) and their 256 x 128 luminance maps, in two stores. chargen
mh_env fix2 (2026-11-11, review 2 items B1 and B2: /data/chargen_data/env_2026-11-11/review2/REVIEW2.md). Plain Python
and numpy: no bpy, no network.

FROZEN  a read-only set made ONCE (fix2/precompute_frozen.py) for every classed HDRI of the catalogue and the local test
        files: FROZEN_DIR/hdri_stats_frozen.json ({'meta', 'stats': {'v3|md5:<md5>': stats}}) and FROZEN_DIR/maps/
        <md5>_256x128.npy. Each stats entry carries its map's sha256, and FROZEN_SHA256 (below) pins the JSON file, so
        one hash pins the whole set. environment_draw reads ONLY this file (load_frozen): the same class, seed and
        camera give the same record on every machine, whatever HDRIs it has opened.
CACHE   any other file (a new HDRI, a test's synthetic one): one JSON and one map per md5 in CACHE_DIR
        (<md5>.json, <md5>_256x128.npy). Every write goes to a unique temporary file in the same directory
        (tempfile.mkstemp) and then os.replace, so readers see the old file or the new one, never a half; there is no
        shared file and no read-modify-write, so 8 workers on a box cannot corrupt each other (review 2: the old
        shared JSON and shared '.tmp' names failed 956 / 953 times and left the JSON corrupt 66 / 53 times in a 4 s
        two-process test). Every read catches ValueError (a JSON or .npy decode error) as well as OSError.
STRICT  fix8 (2026-11-15; the scene server's pin): set_strict(fz, sha256) makes ONE frozen set (a
        load_frozen() result and the caller's sha256 pin: the server's drawable-only subset) the only store that
        stats_for_md5 / map_for_md5 / _try_frozen read (env_prims' hdri_stats / hdri_map too: no memo is served). An
        md5 it does not hold, or a map that is not its entry's bytes, raises StrictFrozenError: no fallback to the
        cache and no computing from pixels (env_prims), so a box never reads or writes a number the pinned set does
        not hold. set_strict(None) ends it. Off by default: the generator and its records are unchanged. fix8 also
        stops _try_frozen from swallowing errors: a frozen file that is there but unreadable, changed or unparsable
        raises FrozenStatsError; only NO file at FROZEN_DIR reads as no frozen set (a run on its own cache, as
        e9_observe/e9r_env.py checks). fix8 round 2 (review 8 SHOULD 1): outside strict mode too, an md5 the frozen
        set holds whose map is missing or not its entry's bytes raises FrozenStatsError in map_for_md5 (fix2-fix8
        read the cache's map or None there in silence, so hdri_stats could pair frozen stats with a cached map or
        compute them again).
"""
import hashlib
import json
import math
import os
import tempfile

import numpy as np

import env_meter as M

FROZEN_DIR = os.environ.get('MH_ENV_FROZEN', '/data/chargen_data/env_2026-11-11/hdri_frozen')
FROZEN_NAME = 'hdri_stats_frozen.json'
# sha256 of FROZEN_DIR/hdri_stats_frozen.json (fix2 precompute, 11 Nov 2026: 788 entries, every classed HDRI of the
# catalogue rules v3 and the 36 local test files): environment_draw refuses another file
FROZEN_SHA256 = '84052ee12b11c19049ffe04d252beb99f594eaad04f3c4bf77ea75a56ccd02b6'
CACHE_DIR = os.environ.get('MH_ENV_HDRI_MAPS', '/data/chargen_data/env_2026-11-11/hdri_cache')
READ_ERRORS = (OSError, ValueError, EOFError)


class FrozenStatsError(RuntimeError):
    pass


class StrictFrozenError(FrozenStatsError):
    """fix8: strict frozen mode was asked for something its set does not hold (or holds with other bytes)."""


_STRICT = {'fz': None}


def set_strict(fz, sha256=None):
    """fix8: strict frozen mode on (fz: a load_frozen() result; sha256: the caller's pin, which must be the sha256 of
    the bytes fz was read from) or off (fz None). Raises StrictFrozenError for anything else (fail closed: a half-made
    or unpinned set never becomes the store; strict mode is left as it was)."""
    if fz is not None:
        if not (isinstance(fz, dict) and isinstance(fz.get('stats'), dict) and fz.get('path')
                and isinstance(fz.get('sha256'), str) and len(fz['sha256']) == 64):
            raise StrictFrozenError(f'set_strict needs a load_frozen() result (path, sha256, stats), not '
                                    f'{type(fz).__name__}')
        if not (isinstance(sha256, str) and sha256 == fz['sha256']):
            raise StrictFrozenError(f'set_strict: the set {fz["path"]} has sha256 {fz["sha256"][:16]}.., the pin given '
                                    f'is {str(sha256)[:16]}..')
    _STRICT['fz'] = fz


def strict_active():
    """fix8: whether strict frozen mode is on."""
    return _STRICT['fz'] is not None


def _strict_entry(md5, frozen=None):
    """fix8: (strict set, its entry for md5); raises StrictFrozenError when the set does not hold md5, or when a caller
    hands another frozen set in strict mode."""
    fz = _STRICT['fz']
    if frozen is not None and frozen is not fz:
        raise StrictFrozenError(f'strict frozen mode reads only {fz["path"]} (sha256 {fz["sha256"][:16]}..); another '
                                f'frozen set was given')
    s = fz['stats'].get(M.stats_key(md5))
    if s is None:
        raise StrictFrozenError(f'strict frozen mode: the HDRI file with md5 {md5} is not in {fz["path"]} (sha256 '
                                f'{fz["sha256"][:16]}..); nothing is computed or read from the cache')
    return fz, s


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def frozen_path(frozen_dir=None):
    return os.path.join(frozen_dir or FROZEN_DIR, FROZEN_NAME)


_FROZEN = {}


def load_frozen(path=None, sha256='pinned'):
    """The frozen set: {'path', 'sha256', 'meta', 'stats': {key: stats}, 'by_id': {hdri id: stats}}. sha256='pinned'
    checks the file against FROZEN_SHA256 (the default), a hex string against that, None skips the check (tests
    only). Raises FrozenStatsError when the file is missing, unreadable or not the pinned one."""
    p = path or frozen_path()
    want = FROZEN_SHA256 if sha256 == 'pinned' else sha256
    key = (os.path.abspath(p), want)
    if key in _FROZEN:
        return _FROZEN[key]
    try:
        raw = open(p, 'rb').read()
    except OSError as ex:
        raise FrozenStatsError(f'frozen HDRI stats {p} not readable ({ex}); draws need it (or stats=False, explicitly)')
    got = hashlib.sha256(raw).hexdigest()
    if want and got != want:
        raise FrozenStatsError(f'frozen HDRI stats {p} has sha256 {got}, the module pins {want}')
    try:
        d = json.loads(raw)
        stats = d['stats']
    except (ValueError, KeyError, TypeError) as ex:
        raise FrozenStatsError(f'frozen HDRI stats {p} does not parse ({ex!r})')
    out = {'path': p, 'sha256': got, 'meta': d.get('meta', {}), 'stats': stats,
           'by_id': {k: v for k, v in M.stats_by_id(stats).items() if v is not None}}
    _FROZEN[key] = out
    return out


def frozen_map_path(md5, frozen_dir=None):
    return M.map_path(os.path.join(frozen_dir or FROZEN_DIR, 'maps'), md5)


def check_frozen_catalogue(fz, cat):
    """fix3 (review 3 item 4): a frozen set was made for ONE catalogue, named in its meta (catalogue_rules_version,
    catalogue_listing_sha256); a draw with it must read that catalogue. Raises FrozenStatsError when the catalogue's
    rules_version or listing_sha256 is not the meta's (a rebuilt or edited catalogue, or one without them)."""
    meta = fz.get('meta') or {}
    want = (meta.get('catalogue_rules_version'), meta.get('catalogue_listing_sha256'))
    got = (cat.get('rules_version'), cat.get('listing_sha256'))
    if None in want or want != got:
        raise FrozenStatsError(f"the frozen HDRI stats {fz.get('path')} were made for catalogue {want[0]!r} (listing "
                               f'sha256 {str(want[1])[:16]}..), not this one: {got[0]!r} ({str(got[1])[:16]}..). Draw '
                               f'with the catalogue they were made for, freeze stats for this one, or pass stats=False')


# ------------------------------------------------------------------------------------------------ the per-file cache
def _atomic_write(path, write):
    """write(f) into a unique temporary file beside path, then os.replace it onto path."""
    d = os.path.dirname(path) or '.'
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.' + os.path.basename(path) + '.', suffix='.tmp', dir=d)
    try:
        try:
            os.fchmod(fd, 0o644)                # mkstemp makes 0600; a cache other processes read is 0644
        except OSError:
            pass
        with os.fdopen(fd, 'wb') as f:
            write(f)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def cache_json_path(md5, cache_dir=None):
    return os.path.join(cache_dir or CACHE_DIR, f'{md5}.json')


def cache_map_path(md5, cache_dir=None):
    return M.map_path(cache_dir or CACHE_DIR, md5)


def cache_write(md5, stats, lum_map, cache_dir=None):
    """One file per md5, map first: a stats JSON that exists always has its map beside it."""
    lum_map = np.asarray(lum_map, np.float64)
    _atomic_write(cache_map_path(md5, cache_dir), lambda f: np.save(f, lum_map))
    s = dict(stats, map_sha256=hashlib.sha256(_npy_bytes(lum_map)).hexdigest())
    _atomic_write(cache_json_path(md5, cache_dir),
                  lambda f: f.write(json.dumps(s, indent=1, sort_keys=True).encode()))
    return s


def _npy_bytes(a):
    import io
    b = io.BytesIO()
    np.save(b, np.asarray(a, np.float64))
    return b.getvalue()


def cache_read(md5, cache_dir=None, version=M.STATS_VERSION):
    """The cached stats of the file with this md5 and the current stats version, or None (missing, half-written,
    corrupt, another file's or an older version's: never raises)."""
    try:
        with open(cache_json_path(md5, cache_dir), 'rb') as f:
            s = json.loads(f.read())
        ok = isinstance(s, dict) and s.get('md5') == md5 and (version is None or s.get('version') == version)
        return s if ok else None
    except READ_ERRORS:
        return None


def read_map(path, sha256=None):
    """A 256 x 128 map file, or None when it is missing, corrupt or (sha256 given) not the pinned bytes."""
    try:
        raw = open(path, 'rb').read()
        if sha256 and hashlib.sha256(raw).hexdigest() != sha256:
            return None
        import io
        m = np.load(io.BytesIO(raw), allow_pickle=False)
        return m if m.ndim == 2 and np.isfinite(m).all() else None
    except READ_ERRORS:
        return None


# ------------------------------------------------------------------------------------------------ lookups
def stats_for_md5(md5, frozen=None, cache_dir=None):
    """(stats, 'frozen' | 'cache') of the file with this md5, or (None, None). fix8: in strict mode the strict set's
    entry, or StrictFrozenError."""
    if _STRICT['fz'] is not None:
        return _strict_entry(md5, frozen)[1], 'frozen'
    fz = frozen if frozen is not None else _try_frozen()
    if fz is not None:
        s = fz['stats'].get(M.stats_key(md5))
        if s is not None:
            return s, 'frozen'
    s = cache_read(md5, cache_dir)
    return (s, 'cache') if s is not None else (None, None)


def map_for_md5(md5, frozen=None, cache_dir=None, frozen_dir=None):
    """The map of the file with this md5: the frozen one (checked against its sha256) or the cached one, or None.
    fix8: in strict mode the strict set's map, checked against its entry's sha256, or StrictFrozenError. fix8 round 2
    (review 8 SHOULD 1): an md5 the frozen set holds is read from the frozen set only: its map missing or not its
    entry's bytes raises FrozenStatsError (no cache map, no None: the frozen stats are never paired with another
    map, and nothing is computed again). The cache is read only for an md5 the frozen set does not hold."""
    if _STRICT['fz'] is not None:
        fz, s = _strict_entry(md5, frozen)
        p = frozen_map_path(md5, frozen_dir or os.path.dirname(fz['path']))
        m = read_map(p, s.get('map_sha256'))
        if m is None:
            raise StrictFrozenError(f'strict frozen mode: the map {p} is missing or not its entry\'s bytes (sha256 '
                                    f'{str(s.get("map_sha256"))[:16]}..)')
        return m
    fz = frozen if frozen is not None else _try_frozen()
    if fz is not None:
        s = fz['stats'].get(M.stats_key(md5))
        if s is not None:
            p = frozen_map_path(md5, frozen_dir or os.path.dirname(fz['path']))
            m = read_map(p, s.get('map_sha256'))
            if m is None:                        # fix8 round 2 (review 8 SHOULD 1): no silent fallback
                raise FrozenStatsError(f'the frozen map {p} is missing or not its entry\'s bytes (sha256 '
                                       f'{str(s.get("map_sha256"))[:16]}..): the frozen stats need their own map')
            return m
    s = cache_read(md5, cache_dir)
    return read_map(cache_map_path(md5, cache_dir), (s or {}).get('map_sha256')) if s is not None else None


def _try_frozen():
    """The frozen set the lookups read: the strict set in strict mode (fix8); else the pinned file, or None when there
    is NO file at FROZEN_DIR (a run on its own cache only). fix8: a file that is there but unreadable,
    not the pinned one or unparsable raises FrozenStatsError; fix2-fix7 returned None, and the lookups then read the
    cache or computed in silence."""
    if _STRICT['fz'] is not None:
        return _STRICT['fz']
    if not os.path.lexists(frozen_path()):
        return None
    return load_frozen()


def check_stats(s):
    """Plain sanity of one stats entry (used by the precompute and the tests)."""
    return (isinstance(s, dict) and s.get('version') == M.STATS_VERSION and len(str(s.get('md5', ''))) == 32
            and float(s.get('mean_lum', 0)) > 0 and len(s.get('mean_rgb') or []) == 3
            and all(math.isfinite(float(x)) for x in s['mean_rgb']) and 0.0 <= float(s.get(M.SUN_SHARE_KEY, -1)) <= 1.0)
