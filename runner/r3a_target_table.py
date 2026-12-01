"""R3a's target table for P25's scoring (P26a part 3, coordinator rulings 3 and 4 of 16 Nov).

The table names, for each released full-episode target of one block, the face P25 rebuilds and the rows that rebuild
its character, environment and reference cameras. It is privileged: written once by r3a_target.target_table() into
the block's draw folder as target_table.json (canonical JSON), pinned by its sha256 in the run's privileged inputs
(next to the G14 pins), never in the episode spec and never shown to the model. Small tasks are not in it (ruling 4:
reward_v2 scores full episodes only; a small task's planned edits live in R2g-a's pinned task list).

  {"version": "r3a_target_table_v1", "block", "test": "R3a:v1", "licence_tag", "draw_manifest_sha256",
   "adult_table_sha256", "adult_report_sha256", "code": {path: sha256}, "env_note",
   "rows": [{"person_id",
             "face": {"library": "identity_v21", "face_id", "face_state_sha256"},
             "recipe_sha256",
             "state_file": {"path": "<dir>/state.json", "sha256"},
             "character": [{name, args}],      the skin and eyes calls, in order (one cell after the face load)
             "env": [{name, args}],            the environment calls (PROVISIONAL, Q8: env_note)
             "refs": [{"ref", "shot", "image_sha256", "view", "size", "tier", "camera": [4 x {name, args}]}],
             "refs_sha256"}]}                  sha256 of the canonical JSON list of the refs' image_sha256, ref order

P25's use: TargetTable(path, sha256) (the pin from the run's privileged inputs); row_for_refs(the image sha256s of the
references the episode published, in ref order) finds the row (no person or face id needed from the spec);
check_meta(row, spec meta) cross-checks the face and recipe sha256 against the spec's meta (ruling 3: P24b allowlists
them there, never model-visible); registry(row) is the R3aFaceAuthority registry entry of the row's face. P25
rebuilds in a fresh generator server: R3aFaceAuthority(registry(row), gates={'person': the G14 Gate}), doc.load_face(
face_id, 'identity_v21', sha256=face_state_sha256), the character rows, the env rows, then per ref its camera rows and
a render; the loaded face's sha256 must be face_state_sha256.

TargetTable refuses (TargetTableRefused; the reason names the field, never a value), before parsing: a pin that is
not a sha256, a path that is not a str, a file that cannot be read, bytes whose sha256 is not the pin. Every
file (the table, the manifest beside it, the state files) is opened with O_NOFOLLOW and must be a regular file. After: not JSON,
a duplicated JSON key, NaN or Infinity, another version, a missing or extra key at any level, a wrong type, any label
key at any depth (LABEL_KEYS: R-1), a row that is not its draw manifest's (the folder's manifest.json at the table's
draw_manifest_sha256; the person listed, the face and recipe sha256, the state file's path and bytes), a library
other than identity_v21, a face_id other than the person_id, refs_sha256 not recomputed equal, a person or a
refs_sha256 listed twice. This module imports nothing from the builder (no BLAS setting, no label path) so a scorer
can load it alone.
"""
import copy
import hashlib
import json
import os
import re
import stat

VERSION = 'r3a_target_table_v1'
FILE = 'target_table.json'
LIBRARY = 'identity_v21'                          # r3a_faces.LIBRARY_NAME (a test checks they agree)
TEST = 'R3a:v1'                                   # r3a_markers.TEST
LABEL_KEYS = ('age', 'cell', 'ethnicity', 'race', 'age_band')
SHA_RE = re.compile(r'[0-9a-f]{64}')
TOP_KEYS = ('version', 'block', 'test', 'licence_tag', 'draw_manifest_sha256', 'adult_table_sha256',
            'adult_report_sha256', 'code', 'env_note', 'rows')
ROW_KEYS = ('person_id', 'face', 'recipe_sha256', 'state_file', 'character', 'env', 'refs', 'refs_sha256')
FACE_KEYS = ('library', 'face_id', 'face_state_sha256')
REF_KEYS = ('ref', 'shot', 'image_sha256', 'view', 'size', 'tier', 'camera')
CAMERA_CALLS = ('camera.set_view', 'camera.set_lens', 'camera.set_aperture', 'camera.set_framing')


class TargetTableRefused(RuntimeError):
    """The target table (or a row of it) is refused; fail closed."""


def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def refs_sha256(image_sha256s):
    """The lookup key of a target: sha256 of the canonical JSON list of its refs' image sha256s, in ref order."""
    return hashlib.sha256(canon([str(h) for h in image_sha256s])).hexdigest()


def _no_dup_keys(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError('a duplicated JSON key')
        d[k] = v
    return d


def _no_constant(name):
    raise ValueError(f'{name} is not a number this table takes')


def _loads(data):
    return json.loads(data, object_pairs_hook=_no_dup_keys, parse_constant=_no_constant)


def _sha(v, what):
    if not (isinstance(v, str) and SHA_RE.fullmatch(v)):
        raise TargetTableRefused(f'{what} is not a sha256 (64 lowercase hex digits)')
    return v


def _keys(obj, keys, what):
    if not isinstance(obj, dict) or set(obj) != set(keys):
        raise TargetTableRefused(f'{what} is not an object with exactly the keys {", ".join(keys)}')


def _str(v, what):
    if not (isinstance(v, str) and v):
        raise TargetTableRefused(f'{what} is not a non-empty string')
    return v


def label_keys(obj, acc=None):
    """The LABEL_KEYS found as keys anywhere in obj."""
    acc = set() if acc is None else acc
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in LABEL_KEYS:
                acc.add(k)
            label_keys(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            label_keys(v, acc)
    return acc


def _calls(rows, what):
    if not isinstance(rows, list):
        raise TargetTableRefused(f'{what} is not a list')
    for i, c in enumerate(rows):
        _keys(c, ('name', 'args'), f'{what}[{i}]')
        _str(c['name'], f'{what}[{i}].name')
        if not isinstance(c['args'], dict):
            raise TargetTableRefused(f'{what}[{i}].args is not an object')


def check_table(obj):
    """Structural checks of a parsed table (no file read); raises TargetTableRefused."""
    _keys(obj, TOP_KEYS, 'the table')
    if obj['version'] != VERSION:
        raise TargetTableRefused(f'the table version is not {VERSION}')
    if obj['test'] != TEST:
        raise TargetTableRefused(f'the table test is not {TEST}')
    for k in ('block', 'licence_tag', 'env_note'):
        _str(obj[k], k)
    for k in ('draw_manifest_sha256', 'adult_table_sha256', 'adult_report_sha256'):
        _sha(obj[k], k)
    if not isinstance(obj['code'], dict) or not obj['code']:
        raise TargetTableRefused('code is not a non-empty object of path: sha256')
    for p, h in obj['code'].items():
        _sha(h, 'a code sha256')
    bad = label_keys(obj)
    if bad:
        raise TargetTableRefused(f'the table carries the label keys {sorted(bad)} (R-1)')
    if not isinstance(obj['rows'], list) or not obj['rows']:
        raise TargetTableRefused('rows is not a non-empty list')
    people, keys = set(), set()
    for i, row in enumerate(obj['rows']):
        w = f'rows[{i}]'
        _keys({k: v for k, v in row.items() if k != 'face_fit'} if isinstance(row, dict) else row, ROW_KEYS, w)
        if 'face_fit' in row:                              # R3b: the fitted face.adjust_* deltas (r3a_facefit.py)
            _calls(row['face_fit'], f'{w}.face_fit')
        pid = _str(row['person_id'], f'{w}.person_id')
        _keys(row['face'], FACE_KEYS, f'{w}.face')
        if row['face']['library'] != LIBRARY:
            raise TargetTableRefused(f'{w}.face.library is not {LIBRARY}')
        if row['face']['face_id'] != pid:
            raise TargetTableRefused(f'{w}.face.face_id is not the person_id')
        _sha(row['face']['face_state_sha256'], f'{w}.face.face_state_sha256')
        _sha(row['recipe_sha256'], f'{w}.recipe_sha256')
        _keys(row['state_file'], ('path', 'sha256'), f'{w}.state_file')
        _str(row['state_file']['path'], f'{w}.state_file.path')
        if row['state_file']['sha256'] != row['face']['face_state_sha256']:
            raise TargetTableRefused(f'{w}.state_file.sha256 is not the face_state_sha256')
        _calls(row['character'], f'{w}.character')
        _calls(row['env'], f'{w}.env')
        if not isinstance(row['refs'], list) or not row['refs']:
            raise TargetTableRefused(f'{w}.refs is not a non-empty list')
        for j, r in enumerate(row['refs']):
            _keys(r, REF_KEYS, f'{w}.refs[{j}]')
            for k in ('ref', 'shot', 'view', 'tier'):
                _str(r[k], f'{w}.refs[{j}].{k}')
            _sha(r['image_sha256'], f'{w}.refs[{j}].image_sha256')
            _calls(r['camera'], f'{w}.refs[{j}].camera')
            if tuple(c['name'] for c in r['camera']) != CAMERA_CALLS:
                raise TargetTableRefused(f'{w}.refs[{j}].camera is not the four camera calls in order')
        if _sha(row['refs_sha256'], f'{w}.refs_sha256') != refs_sha256([r['image_sha256'] for r in row['refs']]):
            raise TargetTableRefused(f'{w}.refs_sha256 is not the sha256 of its refs\' image sha256s')
        if pid in people:
            raise TargetTableRefused(f'{w}: its person is listed twice')
        if row['refs_sha256'] in keys:
            raise TargetTableRefused(f'{w}: its refs_sha256 is listed twice')
        people.add(pid)
        keys.add(row['refs_sha256'])


def _read(path):
    """The bytes of a regular file, opened with O_NOFOLLOW (part 3 review M2: never read through a link)."""
    with open(path, 'rb', opener=_nofollow) as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            raise OSError(f'{os.path.basename(path)} is not a regular file')
        return f.read()


def _nofollow(path, flags):
    return os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK)


def _file_sha(path):
    return hashlib.sha256(_read(path)).hexdigest()


class TargetTable:
    """A sha-pinned target table, checked whole when opened (module docstring)."""

    def __init__(self, path, sha256):
        _sha(sha256, 'the table pin')
        if not isinstance(path, str):
            raise TargetTableRefused('the table path is not a str')
        try:
            data = _read(path)
        except OSError as e:
            raise TargetTableRefused(f'the table cannot be read ({type(e).__name__})') from None
        if hashlib.sha256(data).hexdigest() != sha256:              # before any parse
            raise TargetTableRefused('the table\'s sha256 is not its pin')
        try:
            obj = _loads(data)
        except ValueError as e:
            raise TargetTableRefused(f'the table is not JSON this reader takes ({str(e)[:80]})') from None
        check_table(obj)
        self.dir = os.path.dirname(os.path.abspath(path))
        self._check_manifest(obj)
        self.path, self.sha256, self.obj = os.path.abspath(path), sha256, obj
        self.block = obj['block']
        self.by_refs = {r['refs_sha256']: r for r in obj['rows']}
        self.by_person = {r['person_id']: r for r in obj['rows']}

    def _check_manifest(self, obj):
        mp = os.path.join(self.dir, 'manifest.json')
        try:
            mdata = _read(mp)
        except OSError as e:
            raise TargetTableRefused(f'the draw manifest beside the table cannot be read ({type(e).__name__})') \
                from None
        if hashlib.sha256(mdata).hexdigest() != obj['draw_manifest_sha256']:
            raise TargetTableRefused('the draw manifest beside the table is not the one the table names')
        try:
            mfst = _loads(mdata)
        except ValueError:
            raise TargetTableRefused('the draw manifest is not JSON this reader takes') from None
        if mfst.get('block') != obj['block']:
            raise TargetTableRefused('the table\'s block is not its draw manifest\'s')
        rows = {r.get('person_id'): r for r in mfst.get('people') or [] if isinstance(r, dict)}
        for i, row in enumerate(obj['rows']):
            m = rows.get(row['person_id'])
            if m is None:
                raise TargetTableRefused(f'rows[{i}]: its person is not in the draw manifest')
            if m.get('face_state_sha256') != row['face']['face_state_sha256'] or \
                    m.get('recipe_sha256') != row['recipe_sha256']:
                raise TargetTableRefused(f'rows[{i}]: its face or recipe sha256 is not the draw manifest\'s')
            want = f'{m.get("dir")}/state.json'
            if row['state_file']['path'] != want:
                raise TargetTableRefused(f'rows[{i}]: its state file is not the draw manifest\'s')
            try:
                got = _file_sha(os.path.join(self.dir, want))
            except OSError as e:
                raise TargetTableRefused(f'rows[{i}]: its state file cannot be read ({type(e).__name__})') from None
            if got != row['state_file']['sha256']:
                raise TargetTableRefused(f'rows[{i}]: its state file\'s bytes are not its face_state_sha256')

    def row_for_refs(self, image_sha256s):
        """The row (a deep copy) of the target whose refs' image sha256s, in ref order, are these."""
        if not isinstance(image_sha256s, (list, tuple)) or not image_sha256s:
            raise TargetTableRefused('the refs are not a non-empty list of image sha256s')
        for i, h in enumerate(image_sha256s):
            _sha(h, f'image_sha256[{i}]')
        row = self.by_refs.get(refs_sha256(image_sha256s))
        if row is None:
            raise TargetTableRefused('no row of this table has these refs')
        return copy.deepcopy(row)

    def row(self, person_id):
        row = self.by_person.get(person_id)
        if row is None:
            raise TargetTableRefused('no row of this table is that person\'s')
        return copy.deepcopy(row)

    @staticmethod
    def check_meta(row, meta):
        """Ruling 3: the spec meta's face_state_sha256 and recipe_sha256 must be the row's."""
        if not isinstance(meta, dict):
            raise TargetTableRefused('the spec meta is not an object')
        if meta.get('face_state_sha256') != row['face']['face_state_sha256']:
            raise TargetTableRefused('the spec meta\'s face_state_sha256 is not the table row\'s')
        if meta.get('recipe_sha256') != row['recipe_sha256']:
            raise TargetTableRefused('the spec meta\'s recipe_sha256 is not the table row\'s')

    def registry(self, row):
        """{face_id: {path, sha256, block, recipe_sha256}}: the R3aFaceAuthority registry entry of the row's face."""
        return {row['face']['face_id']: {'path': os.path.join(self.dir, row['state_file']['path']),
                                         'sha256': row['face']['face_state_sha256'], 'block': self.block,
                                         'recipe_sha256': row['recipe_sha256']}}
