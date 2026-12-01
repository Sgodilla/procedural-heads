"""The drawable HDRI manifest and its frozen subset: the only HDRI facts a box holds (P3; BUILD_PLAN M1 env; R2
rulings P3 Q1 and Q4, 15 Nov 2026). chargen scene_server/prim. Pure: hashlib, json, os, re; no bpy, numpy or mh_*.

Q1 (approved): a laptop-built, sha-pinned DRAWABLE manifest plus a drawable-only frozen subset, one code path. The
trusted side (the laptop) builds both from P2's serverlib.hdri_rule.drawable_ids() with
scene_server/tools/build_hdri_manifest.py; a box receives the two files and the subset's maps, never the catalogue, the
people detector's file, the full frozen set or the H3 registration, so nothing it holds names an HDRI it may not draw
(and no set difference can recover one). A box starts only with the manifest at its pin (BUILD_PLAN exit 9).

THE MANIFEST (canonical JSON: sort_keys, separators (',', ':'), UTF-8, no trailing newline)
  {'schema': SCHEMA, 'n': <rows>, 'rows': [row, ...] in id order,
   'subset': {'file': SUBSET_NAME, 'sha256': <the subset file's sha256>},
   'sources': {'frozen_sha256', 'catalogue_sha256', 'hdri_rule_sha256', 'h3_registration_sha256', 'h3_list_sha256',
               'people_detect_sha256'}: the pins the builder read (shas only),
   'builder': {'path', 'sha256'}}
  row = {'id', 'class', 'md5', 'files_hash', 'whitebalance_k', 'map_sha256', 'entry_sha256'}: id and class from
  drawable_ids(); md5, map_sha256 from the frozen set's entry for that id; entry_sha256 = sha256 of that entry in
  canonical JSON; files_hash and whitebalance_k from mh_env's catalogue entry (whitebalance_k a number or None).
THE SUBSET (SUBSET_NAME, beside the manifest; env_stats.load_frozen reads it)
  {'meta': the full set's meta plus 'subset_of' (the full set's sha256) and 'manifest_rows' (n),
   'stats': {stats_key(md5): the full set's entry, unchanged}} for the manifest's rows exactly, in canonical JSON, and
  maps/<md5>_256x128.npy for those md5s only, each byte-equal to the full set's map (its sha256 is the row's
  map_sha256). SHA256SUMS lists the subset and every map.

load(path, sha256) reads the manifest and checks it, fail closed (ManifestError): the bytes' sha256, the schema, the
row form, ids sorted and unique, md5s unique, hex digests, n. check_subset(manifest, dir) checks the subset file's
sha256 against the manifest, that its stats keys are exactly the rows' md5s with each entry's canonical sha256 the row's
entry_sha256 and its map_sha256 the row's, and (maps=True) each map file's sha256. The worker then reads the subset in
env_stats' strict frozen mode (set_strict with the manifest's subset sha256): one code path, no fallback.
"""
import hashlib
import json
import os
import re

SCHEMA = 'p3_hdri_manifest v1'
SUBSET_NAME = 'hdri_stats_subset.json'
MAPS_DIR = 'maps'
SUMS_NAME = 'SHA256SUMS'
STATS_VERSION = 'v3'                    # mh_env env_meter.STATS_VERSION (the frozen entries' key prefix)
MAP_W, MAP_H = 256, 128                 # mh_env env_meter.MAP_W, MAP_H
ROW_KEYS = ('id', 'class', 'md5', 'files_hash', 'whitebalance_k', 'map_sha256', 'entry_sha256')
SOURCE_KEYS = ('frozen_sha256', 'catalogue_sha256', 'hdri_rule_sha256', 'h3_registration_sha256', 'h3_list_sha256',
               'people_detect_sha256')
HEX32 = re.compile(r'[0-9a-f]{32}')
HEX64 = re.compile(r'[0-9a-f]{64}')
ID_RE = re.compile(r'[a-z0-9][a-z0-9_-]{0,95}')        # Poly Haven ids: lower case, digits, '_' and '-'


class ManifestError(ValueError):
    """The manifest or its subset is not the pinned, well-formed file (the server does not start)."""


def canonical(obj):
    """The canonical JSON bytes of obj (the manifest's, the subset's and entry_sha256's form)."""
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8')


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def stats_key(md5):
    """mh_env env_meter.stats_key (the frozen set's key of a file's entry)."""
    return f'{STATS_VERSION}|md5:{md5}'


def map_name(md5):
    """mh_env env_meter.map_path's file name of a file's map."""
    return f'{md5}_{MAP_W}x{MAP_H}.npy'


def _num_or_none(v):
    return v is None or (type(v) in (int, float) and v == v and abs(v) != float('inf'))


def check_row(r):
    """The row's form (ManifestError naming the row's position, never its id: a refusal text may reach a log)."""
    if not isinstance(r, dict) or tuple(sorted(r)) != tuple(sorted(ROW_KEYS)):
        raise ManifestError('a manifest row does not have the row keys')
    if not (isinstance(r['id'], str) and ID_RE.fullmatch(r['id'])):
        raise ManifestError('a manifest row id is not an HDRI id')
    if not (isinstance(r['class'], str) and r['class']):
        raise ManifestError('a manifest row has no class')
    if not (isinstance(r['md5'], str) and HEX32.fullmatch(r['md5'])):
        raise ManifestError('a manifest row md5 is not 32 hex digits')
    for k in ('map_sha256', 'entry_sha256'):
        if not (isinstance(r[k], str) and HEX64.fullmatch(r[k])):
            raise ManifestError(f'a manifest row {k} is not 64 hex digits')
    if not (r['files_hash'] is None or isinstance(r['files_hash'], str)):
        raise ManifestError('a manifest row files_hash is not a str or null')
    if not _num_or_none(r['whitebalance_k']):
        raise ManifestError('a manifest row whitebalance_k is not a finite number or null')


class Manifest:
    """A checked manifest: rows {id: row}, ids (sorted tuple), sha256, subset {'file', 'sha256'}, sources, path."""
    __slots__ = ('rows', 'ids', 'sha256', 'subset', 'sources', 'path', 'by_md5')

    def __init__(self, d, sha256, path):
        self.rows = {r['id']: dict(r) for r in d['rows']}
        self.ids = tuple(r['id'] for r in d['rows'])
        self.by_md5 = {r['md5']: r['id'] for r in d['rows']}
        self.sha256 = sha256
        self.subset = dict(d['subset'])
        self.sources = dict(d['sources'])
        self.path = path

    def row(self, hdri_id):
        """The row of a drawable id, or None (every other id: the same None, whatever the reason)."""
        r = self.rows.get(hdri_id) if isinstance(hdri_id, str) else None
        return dict(r) if r is not None else None

    def __contains__(self, hdri_id):
        return isinstance(hdri_id, str) and hdri_id in self.rows


def parse(raw, sha256, path='<bytes>'):
    """A Manifest from the manifest's bytes, checked against sha256 (a 64-hex pin; None is refused)."""
    if not (isinstance(sha256, str) and HEX64.fullmatch(sha256)):
        raise ManifestError('no manifest pin (a 64-hex sha256) was given')
    got = sha256_bytes(raw)
    if got != sha256:
        raise ManifestError(f'the HDRI manifest {os.path.basename(str(path))} has sha256 {got[:16]}.., the pin is '
                            f'{sha256[:16]}..')
    try:
        d = json.loads(raw.decode('utf-8'))
    except (UnicodeDecodeError, ValueError) as e:
        raise ManifestError(f'the HDRI manifest does not parse ({type(e).__name__})')
    if not isinstance(d, dict) or d.get('schema') != SCHEMA:
        raise ManifestError(f'the HDRI manifest is not {SCHEMA!r}')
    if canonical(d) != raw:
        raise ManifestError('the HDRI manifest is not in canonical JSON')
    if not (isinstance(d.get('rows'), list) and type(d.get('n')) is int and d['n'] == len(d['rows']) and d['n'] > 0):
        raise ManifestError('the HDRI manifest rows and its n differ, or it has no row')
    for r in d['rows']:
        check_row(r)
    ids = [r['id'] for r in d['rows']]
    if ids != sorted(set(ids)):
        raise ManifestError('the HDRI manifest ids are not sorted and unique')
    if len({r['md5'] for r in d['rows']}) != len(ids):
        raise ManifestError('two HDRI manifest rows hold one md5')
    sub, src = d.get('subset'), d.get('sources')
    if not (isinstance(sub, dict) and sub.get('file') == SUBSET_NAME and isinstance(sub.get('sha256'), str)
            and HEX64.fullmatch(sub['sha256'])):
        raise ManifestError('the HDRI manifest does not pin its subset')
    if not (isinstance(src, dict) and sorted(src) == sorted(SOURCE_KEYS)
            and all(isinstance(v, str) and HEX64.fullmatch(v) for v in src.values())):
        raise ManifestError('the HDRI manifest does not name its sources by sha256')
    return Manifest(d, got, path)


def load(path, sha256):
    """The checked Manifest of the file at path, pinned by sha256 (ManifestError: the server does not start)."""
    try:
        with open(path, 'rb') as f:
            raw = f.read()
    except OSError as e:
        raise ManifestError(f'the HDRI manifest {os.path.basename(str(path))} is not readable ({type(e).__name__})')
    return parse(raw, sha256, path)


def check_subset(mfst, folder, maps=True):
    """Check the subset beside the manifest (folder): its bytes' sha256 is the manifest's pin, it parses, its stats
    keys are exactly the rows' stats_key(md5), each entry's canonical sha256 is the row's entry_sha256 and its
    map_sha256 the row's; with maps, each map file's sha256 is the row's map_sha256. Returns the subset's path."""
    p = os.path.join(folder, SUBSET_NAME)
    try:
        with open(p, 'rb') as f:
            raw = f.read()
    except OSError as e:
        raise ManifestError(f'the HDRI stats subset is not readable ({type(e).__name__})')
    if sha256_bytes(raw) != mfst.subset['sha256']:
        raise ManifestError('the HDRI stats subset is not the one the manifest pins')
    try:
        d = json.loads(raw.decode('utf-8'))
        stats = d['stats']
    except (UnicodeDecodeError, ValueError, KeyError, TypeError) as e:
        raise ManifestError(f'the HDRI stats subset does not parse ({type(e).__name__})')
    want = {stats_key(r['md5']): r for r in mfst.rows.values()}
    if not isinstance(stats, dict) or sorted(stats) != sorted(want):
        raise ManifestError("the HDRI stats subset's entries are not the manifest's rows")
    for k, r in want.items():
        e = stats[k]
        if not isinstance(e, dict) or sha256_bytes(canonical(e)) != r['entry_sha256'] or \
                e.get('map_sha256') != r['map_sha256'] or e.get('md5') != r['md5']:
            raise ManifestError("an HDRI stats subset entry is not its manifest row's")
        if maps:
            mp = os.path.join(folder, MAPS_DIR, map_name(r['md5']))
            try:
                ok = sha256_file(mp) == r['map_sha256']
            except OSError:
                ok = False
            if not ok:
                raise ManifestError("an HDRI map of the subset is missing or not its manifest row's bytes")
    return p
