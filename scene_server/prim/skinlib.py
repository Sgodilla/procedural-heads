"""The skin library's 612 sets for the scene server: (index, tone) -> the tier-1 maps, each verified by sha256 once
per process (P6; BUILD_PLAN M1). chargen scene_server/prim.

Plain Python (json, os); no bpy, PIL or mh_*. Both processes use it: the authority puts each set's content sha256s
and roughness into skin's spec (so a library change re-keys skin), and the worker passes the same paths to
mh_skin.build_skin_material.

The library: <MH_LIB>/skins2k (backend.MH_LIB; on a box, the bundle root P8's script sets). Pinned at
PINNED_INDEX_SHA256 (skins_index.json of 10 Nov 2026: 153 indices, 612 of 612 sets ok, 0 bad). A set (i, s) is the
files assemble_character.plan links for the head (assemble_character.py:133-176), tier 1 only:
  basecolor  i###/s#/Face_Basecolor.png    sha256: i###/s#/manifest.json maps.Basecolor.sha256    sRGB
  normal     i###/index/Face_Normal.png     sha256: i###/index.json maps.Normal.sha256            Non-Color
  srmf       i###/srmf_local/Head_SRMF.png  sha256: i###/srmf_local/manifest.json sha256           Non-Color
  roughness  i###/s#/manifest.json skin.roughness (the generator's roughness_mult, mh_hair2/mh_run.py:140)
Colour spaces are assemble_character.COLOUR's (basecolor sRGB, every other key Non-Color); the manifests' own srgb
flags (the exporter writes the strings 'True' / 'False') must agree. plan() takes srmf_local first
(assemble_character.py:146-147); the one Epic DCC SRMF never applies.
Not loaded: Face_Cavity (mh_skin uses its constant, as the generator does), the CM1-3 / WM1-3 animated
maps, record.json, tex4k_check.json, .claim files, labels/ and body/.

Fails closed (SkinLibError) on a missing manifest or file, a set whose manifest is not ok, an index or tone that does
not match its folder, a wrong file name, a wrong colour flag, a non-finite or non-positive roughness, or a sha256
mismatch. Errors name the index, the tone and the file's role, never pixel data. LibraryMissing (a SkinLibError) is
raised ONLY when the library root itself cannot be reached (D: unplugged or unmounted): Q43's one void cause.

Hashing reuses worker.file_sha256 (a memo keyed by realpath, size, mtime_ns, inode and device; a file whose stat
changes is hashed again). Read-only: files are opened for reading only; nothing is created (no STOP, no .claim).
"""
import hashlib
import json
import math
import os

VERSION = 'skinlib_v2'                         # v2: the side table is read once (P6b NIT 3)
PINNED_INDEX_SHA256 = '5dcd6e761aa9db404b17bdb6890f4ffc38c842daa30dc2868fb20e4fcf3ad5e0'   # skins_index.json, 10 Nov
N_INDEX = 153
FOLDERS = ('s0', 's1', 's2', 's3')
# role -> (path inside i###/ ({tone} = the set folder), the manifest holding its sha256 (inside i###/), the sha key
# path in it, the expected file name, colour space, the manifest's srgb flag)
TIER1 = {
    'basecolor': ('{tone}/Face_Basecolor.png', '{tone}/manifest.json', ('maps', 'Basecolor'), 'Face_Basecolor.png',
                  'sRGB', True),
    'normal': ('index/Face_Normal.png', 'index.json', ('maps', 'Normal'), 'Face_Normal.png', 'Non-Color', False),
    'srmf': ('srmf_local/Head_SRMF.png', 'srmf_local/manifest.json', (), 'Head_SRMF.png', 'Non-Color', None),
}
ROLES = tuple(TIER1)


class SkinLibError(RuntimeError):
    """A set (or the library) that fails a check: the build is refused."""


class LibraryMissing(SkinLibError):
    """The library root cannot be reached (Q43: the only cause that voids a run instead of failing it)."""


class LibraryUnreadable(SkinLibError):
    """A library file that must be there cannot be read (an I/O fault on this server, not the agent's doing): the
    build is refused and the fault is counted in infra_faults, but the run is not void (review S2)."""


def _default_sha():
    import worker                      # scene_server/worker.py: pure at import (bpy only inside its functions)
    return worker.file_sha256


class SkinSet:
    """One verified set. maps: mh_skin's {'basecolor' | 'normal' | 'srmf': {'path', 'colorspace'}}; sha256: {role:
    hex}; roughness: the set's skin.roughness. Read-only."""
    __slots__ = ('index', 'tone', 'folder', 'maps', 'sha256', 'roughness')

    def __init__(self, index, tone, folder, maps, sha256, roughness):
        for k, v in zip(self.__slots__, (index, tone, folder, maps, sha256, roughness)):
            object.__setattr__(self, k, v)

    def __setattr__(self, k, v):
        raise AttributeError('SkinSet is read-only')

    def mh_skin_maps(self):
        """A fresh copy of the maps dict for mh_skin.build_skin_material (exactly {'path', 'colorspace'} per key)."""
        return {k: dict(v) for k, v in self.maps.items()}

    def spec_fields(self):
        """What skin's spec carries from the library: the tier-1 maps' content sha256s and the base roughness."""
        return {'set': {r: self.sha256[r] for r in ROLES}, 'roughness_base': self.roughness}

    def __repr__(self):
        return f'SkinSet(i{self.index:03d}/{self.folder}, {self.tone})'


class Library:
    """The skins2k library at `root`. open() checks skins_index.json once (its sha256 against the pin, the counts);
    get(index, tone) verifies one set's three files (hashed once per process through sha_fn's memo)."""

    def __init__(self, root, sha_fn=None, pin=PINNED_INDEX_SHA256, folder_of=None):
        self.root = os.path.abspath(root)
        self._sha = sha_fn
        self.pin = pin
        self._folder_of = folder_of
        self._opened = None

    # ---- access
    def sha(self, path):
        if self._sha is None:
            self._sha = _default_sha()
        return self._sha(path)

    def _reachable(self):
        try:
            return os.path.isdir(self.root) and bool(os.listdir(self.root))
        except OSError:
            return False

    def _missing(self, what):
        """A missing or unreadable file: LibraryMissing when the root itself is gone, else a set failure."""
        if not self._reachable():
            return LibraryMissing(f'skin library: the library root is not reachable ({self.root}); D: unplugged or '
                                  f'unmounted? ({what})')
        return SkinLibError(f'skin library: {what}')

    def _json(self, rel, what):
        p = os.path.join(self.root, rel)
        try:
            with open(p, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            raise self._missing(f'{what}: {rel} is missing') from None
        except OSError as e:
            raise self._missing(f'{what}: {rel} cannot be read ({type(e).__name__})') from None
        except ValueError:
            raise SkinLibError(f'skin library: {what}: {rel} is not valid JSON') from None

    def open(self):
        """Check the library once: skins_index.json's sha256 equals the pin; 153 indices, 612 of 612 sets ok, none
        bad, a row for every i000 .. i152 with its index maps. Returns a summary of counts."""
        if self._opened is not None:
            return self._opened
        if not self._reachable():
            raise LibraryMissing(f'skin library: the library root is not reachable ({self.root})')
        p = os.path.join(self.root, 'skins_index.json')
        try:
            got = self.sha(p)
        except FileNotFoundError:
            raise self._missing('skins_index.json is missing') from None
        if self.pin is not None and got != self.pin:
            raise SkinLibError(f'skin library: skins_index.json sha256 {got[:12]}... is not the pinned '
                               f'{self.pin[:12]}...')
        si = self._json('skins_index.json', 'the library index')
        rows = si.get('rows') or {}
        want = [f'i{i:03d}' for i in range(N_INDEX)]
        probs = []
        if si.get('indices') != N_INDEX:
            probs.append(f'indices {si.get("indices")!r}')
        if si.get('sets_ok') != N_INDEX * len(FOLDERS) or si.get('sets_wanted') != N_INDEX * len(FOLDERS):
            probs.append(f'sets_ok {si.get("sets_ok")!r} of {si.get("sets_wanted")!r}')
        if si.get('bad'):
            probs.append(f'{len(si["bad"])} bad sets')
        if sorted(rows) != want:
            probs.append(f'{len(rows)} rows, not i000 .. i{N_INDEX - 1:03d}')
        else:
            for k in want:
                r = rows[k]
                if not r.get('index_maps') or sorted(r.get('tones') or {}) != list(FOLDERS):
                    probs.append(f'{k}: index maps or tone sets missing')
                    break
        if probs:
            raise SkinLibError('skin library: skins_index.json fails its checks: ' + '; '.join(probs))
        self._opened = {'indices': N_INDEX, 'sets': N_INDEX * len(FOLDERS), 'index_sha256': got}
        return self._opened

    def folder(self, tone):
        if self._folder_of is None:
            from prim import skin as SK
            self._folder_of = SK.tone_folder
        try:
            return self._folder_of(tone)
        except ValueError as e:
            raise SkinLibError(f'skin library: {e}') from None

    def get(self, index, tone):
        """The verified set (index, tone)."""
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < N_INDEX:
            raise SkinLibError(f'skin library: index {index!r} is not one of 0 .. {N_INDEX - 1}')
        self.open()
        folder = self.folder(tone)
        ik = f'i{index:03d}'
        tag = f'set {ik}/{folder} ({tone})'
        mfst = {}
        maps, shas = {}, {}
        for role in ROLES:
            rel, mrel, keys, fname, cs, srgb = TIER1[role]
            rel, mrel = rel.format(tone=folder), mrel.format(tone=folder)
            if mrel not in mfst:
                mfst[mrel] = self._json(os.path.join(ik, mrel), f'{tag} {role}')
            m = mfst[mrel]
            entry = m
            for k in keys:
                entry = (entry or {}).get(k) if isinstance(entry, dict) else None
            if not isinstance(entry, dict):
                raise SkinLibError(f'skin library: {tag} {role}: {mrel} has no {".".join(keys) or "entry"}')
            if entry.get('file') != fname:
                raise SkinLibError(f'skin library: {tag} {role}: {mrel} names file {str(entry.get("file"))[:60]!r}, '
                                   f'not {fname}')
            v = entry.get('srgb')
            if srgb is not None and not (v is srgb or (isinstance(v, str) and v == str(srgb))):
                raise SkinLibError(f'skin library: {tag} {role}: {mrel} says srgb {entry.get("srgb")!r}')
            want = entry.get('sha256')
            if not (isinstance(want, str) and len(want) == 64):
                raise SkinLibError(f'skin library: {tag} {role}: {mrel} has no sha256')
            p = os.path.join(self.root, ik, rel)
            try:
                got = self.sha(p)
            except FileNotFoundError:
                raise self._missing(f'{tag} {role}: {ik}/{rel} is missing') from None
            except OSError as e:
                raise self._missing(f'{tag} {role}: {ik}/{rel} cannot be read ({type(e).__name__})') from None
            if got != want:
                raise SkinLibError(f'skin library: {tag} {role}: {ik}/{rel} sha256 {got[:12]}... is not its '
                                   f'manifest\'s {want[:12]}...')
            maps[role] = {'path': p, 'colorspace': cs}
            shas[role] = got
        tm = mfst[f'{folder}/manifest.json']
        if tm.get('ok') is not True or tm.get('index') != index or tm.get('tone') != folder:
            raise SkinLibError(f'skin library: {tag}: the tone manifest is not ok for this index and tone')
        im = mfst['index.json']
        if im.get('ok') is not True or im.get('index') != index:
            raise SkinLibError(f'skin library: {tag}: index.json is not ok for this index')
        if mfst['srmf_local/manifest.json'].get('index') != index:
            raise SkinLibError(f'skin library: {tag}: srmf_local/manifest.json is for another index')
        r = (tm.get('skin') or {}).get('roughness')
        if isinstance(r, bool) or not isinstance(r, (int, float)) or not math.isfinite(r) or r <= 0:
            raise SkinLibError(f'skin library: {tag}: skin.roughness is not a positive finite number')
        return SkinSet(index, tone, folder, maps, shas, float(r))


# ------------------------------------------------------------------------------------------------- redness regions
LABELS_PY = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'mh_trial',
                         'scale', 'skin_labels.py')
LABEL_REGION_OF = {'cheeks': 'cheek', 'chin': 'chin', 'forehead': 'forehead'}   # api.json region -> skin_labels name
SIDE_REGIONS = ('nose', 'ears')          # Q14 (a): from the D: side table (MetaHuman-derived; never in git)
SIDE_TABLE = os.environ.get('CHARGEN_REDNESS_TABLE') or \
    '/data/chargen_data/metahuman/p6_regions/redness_regions_v1.json'
SIDE_TABLE_SHA256 = 'bf0d0fa53bc146f28ac247cf0d0f58e634b99756c3bd5b0573733399a47a13cf'   # built 15 Nov 18:03 EST
SIDE_VERSION = 'redness_regions_v1'


def _boxes(name, boxes):
    if not isinstance(boxes, list) or not boxes:
        raise SkinLibError(f'redness regions: {name} has no boxes')
    out = []
    for b in boxes:
        if not (isinstance(b, (list, tuple)) and len(b) == 4 and
                all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in b)):
            raise SkinLibError(f'redness regions: {name} has a box that is not 4 finite numbers')
        x0, x1, y0, y1 = (float(x) for x in b)
        if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
            raise SkinLibError(f'redness regions: {name} has a box outside the UV square or reversed')
        out.append([x0, x1, y0, y1])
    return out


def redness_table(labels_py=LABELS_PY, side_table=SIDE_TABLE, side_sha256=SIDE_TABLE_SHA256):
    """The ONE reader of all five redness regions (17:5x): cheeks, chin and forehead from
    skin_labels.REGIONS (read with ast, where they already are), nose and ears from the D: side table when its sha256
    is pinned and matches. Returns ({region: [(u0, u1, v0, v1), ...]} in Blender's UV (v = 1 - y),
    sha256 hex of the canonical table). A region the table lacks is simply absent: skin refuses a slot that needs it.
    The side table is read once, and the bytes checked against the pin are the bytes parsed (P6b NIT 3)."""
    from prim import skin as SK
    if not os.path.isfile(labels_py):
        raise SkinLibError('redness regions: needs mh_trial/scale/skin_labels.py (the skin-labelling script; its REGIONS '
                           'hold the cheek, chin and forehead boxes), which this repository does not ship')
    R = SK.label_regions(labels_py)
    table = {}
    for region, name in LABEL_REGION_OF.items():
        table[region] = _boxes(region, [list(b) for b in R.get(name, [])])
    if side_sha256 is not None:
        if not os.path.isdir(os.path.dirname(os.path.abspath(side_table))):
            raise LibraryMissing('redness regions: the side table\'s folder cannot be reached')
        try:                                     # review S2: an I/O fault is never a raw OSError (nor the agent's)
            with open(side_table, 'rb') as f:
                raw = f.read()
        except OSError as e:
            raise LibraryUnreadable(f'redness regions: the side table cannot be read ({type(e).__name__})') from None
        sha = hashlib.sha256(raw).hexdigest()    # P6b NIT 3: one read; the pinned bytes are the parsed bytes
        if sha != side_sha256:
            raise SkinLibError(f'redness regions: the side table sha256 {sha[:12]}... is not the pinned '
                               f'{side_sha256[:12]}...')
        try:
            side = json.loads(raw.decode('utf-8'))
        except ValueError:
            raise SkinLibError('redness regions: the side table is not valid JSON') from None
        if not isinstance(side, dict):
            raise SkinLibError('redness regions: the side table is not a JSON object')
        if side.get('version') != SIDE_VERSION or sorted(side.get('regions') or {}) != sorted(SIDE_REGIONS):
            raise SkinLibError(f'redness regions: the side table is not {SIDE_VERSION} with {", ".join(SIDE_REGIONS)}')
        for region in SIDE_REGIONS:
            table[region] = _boxes(region, side['regions'][region])
    uv = {r: [tuple(SK.uv_box(b)) for b in table[r]] for r in SK.REDNESS_REGIONS if r in table}
    canon = json.dumps({r: [list(b) for b in v] for r, v in uv.items()}, sort_keys=True, separators=(',', ':'),
                       allow_nan=False)
    return uv, hashlib.sha256(canon.encode('utf-8')).hexdigest()
