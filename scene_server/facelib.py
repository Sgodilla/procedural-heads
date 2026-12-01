"""The authority's face libraries: library-qualified faces from a pinned table (M1 item 1). chargen scene_server,
12 Nov 2026. numpy + the standard library. WP4's identity_spec_v2 and identity_spec_v21 are imported read-only,
never edited.

Why (SPEC v3.4 Y-18 (c); BUILD_PLAN, the M1 entry round). WP4's identity_v2 faces keep v1's weights exactly and differ
only in placement: one translation per patch group (placement.delta_cm); identity_v2.1 adds one joint offset per person
(offset.offset_cm, every group, at every level). Anything that rebuilds a face from its weights alone (e2lib.Model.rest(W),
Model.face_dict(W)) silently gives v1's placement, and one id ('L2_0078') names three different faces in the three
libraries. So a face here is {library, id, sha256 of its state.json bytes}; its library comes from the pinned table
below; the loader dispatches on the state's version and refuses any other.

  identity_v1   lib_2026-11-10/mh_lib (root from CHARGEN_MH_LIB); states 'identity_v1'; M0's path (the stored state,
                rest_from_presets with its mix check); every result is flagged "v1 (flag-only)"; never a start face
  identity_v2   lib_2026-11-12_v2 (root from CHARGEN_MH_LIB_V2); states 'identity_v2', drawn by WP4's sampler v2 with
                the placement table 51f032e3... from the v1 library's presets (both pinned); held_back.json (pinned)
                holds six faces back from new work. SUPERSEDED by v2.1 (coordinator, 12 Nov 22:19 EST): loadable by
                explicit library for replay and comparison, every result flagged "identity_v2 (superseded 12 Nov)",
                never a start face. A state is accepted only when identity_spec_v2.rebuild2 (WP4's code, which runs
                inside its own v1_arithmetic) gives back every coefficient and every recomputed delta exactly:
                identity_v2_rest.rest_v2's rule. T_place [22, 3] (state cm) = the delta of each patch's group (zero for
                an unplaced group and for patch 19, the anchor). The rest is linear in the translations, so
                rest_v2 = Model.rest(W) + Dtr @ T_place (what rest_from_presets(state, check_mix=False) computes).
  identity_v21  lib_2026-11-12_v21/s075 (root from CHARGEN_MH_LIB_V21): s = 0.75 only (s050 and s100 are scored
                variants, not libraries); states 'identity_v21'; v2's table, the offset basis (offset_basis.json one
                folder up, file sha256 130fa6ea..., registered basis sha256 5cedbe11..., PREREG_WP4_v21.md :22) and
                held_back.json (7b8daa72...: person 865, L2_0865, has no face at this s), all pinned. The default for
                new work and the start_from source, through its pinned start table (below). A state is accepted only
                through identity_spec_v21.rebuild21 (inside v1_arithmetic):
                every coefficient, every recomputed v2 delta and the offset drawn again from (seed, k, attempt, s) and
                the basis, all exactly; s must be the library's. T_place = the v2 delta of each placed group + the
                offset of every group, per patch (patch 19 never). v2.1 L0 is not v1 L0: the offset moves it. Its
                weights W are read here from the verified state's patch_weights (library_weights): e2lib's readers
                (load_face_weights, load_level) never see a v2.1 state (the adoption's condition 2). Every state's
                bytes must also equal its row in WP4's per-file manifest (manifest_v21_s075.sha256, a166b163...,
                pinned; the items 8+1 review S4): admission alone checks only that a state agrees with itself. The
                manifest's rows name the build's absolute paths and are compared relative to the library root (the
                root can come from the environment); its rows for held_back.json and offset_basis.json must equal
                their pins. v1 and v2 have no manifest.

The v2.1 start (the adoption's condition 6). face.start_from on identity_v21
serves one row of the pinned start table (start_table_v21.json, built by scene_server/start_table_v21.py from the
1,199 L2 faces, L2_0865 absent): W = the pool mean, offset ZERO, T_place = the pool mean of each placed group's v2
delta, the version 'e2_face_start_v21' (never e2_face_edit_v1). One pool, 'all': every one of the 1,199 faces.
The table's sha256 is pinned here (LIBRARIES['identity_v21']['start']); StartTable refuses a changed table, an input pin that is not this
library's, a missing pool and a refused row, each naming the pool.
  NO TRAINING DATA may be generated with face.start_from on identity_v21 followed by face.mix_region: the backend
  refuses it on a v2.1 start (PlacedFaceRefusal) until mixes are built for placed faces with T_place handled
  explicitly (placed edits change 2). face.fit_measured on a v2.1 start is built (placed edits change 1:
  T_place fixed, a T-aware observation, the pinned v2.1 prior LIBRARIES['identity_v21']['fit_prior'], FitPrior), and
  the coordinator's ruling 2 of 13 Nov holds: no training data uses start_from on v2.1 until that fit has been
  reviewed. Summed deltas keep T_place fixed. The table's and the prior's code rows are in pinned sidecars beside
  them (code_sidecar; the revised ruling (a)), so their own sha256 changes only with their content.

Held-back faces (ruling 4): refused for new work with held_back.json's reason; a replay of a record that names one
(with the record's state sha256) is allowed and flagged "held back: <reason>". A v2.1 person held back has no stored
state at all, so no record can name it: its id is refused with the reason, replay or not.

Every refusal raises FaceLibraryError, whose text names only the library, the id, versions and pins (no paths): the
generator endpoint reads it, and it is safe to log.
"""
import hashlib
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCALE = os.path.join(ROOT, 'mh_trial', 'scale')

V1_FLAG = 'v1 (R55, flag-only)'
V2_FLAG = 'identity_v2 (superseded 12 Nov)'
# every result of a v2.1 START carries it (backend.evaluate): C12's interim rule in code.
# R2 uses v22, and until G18 nothing uses v2.1 for kept start_from examples, targets or anything metric.
V21_INTERIM_FLAG = 'identity_v21 interim (C12)'
N_PATCHES = 22
ANCHOR_PATCH = 19
ID_RE = re.compile(r'^(L[0-9]|PR)_[A-Za-z0-9]{1,24}$')
NUM_ID_RE = re.compile(r'^(L[0-9])_([0-9]{4})$')
MANIFEST_RE = re.compile(r'^([0-9a-f]{64})  (/[^\n]+)$')       # sha256sum's text rows: '<sha256>  <absolute path>'

# ---- the pinned library table (ruling 5). A change here is a reviewed change; the sha256 pins refuse a changed file.
# table / presets: (the library whose root holds the file, the file, its sha256). basis: (the file, relative to the
# library's root, its sha256, the registered basis sha256 of identity_spec_v21.basis_sha256).
_TABLE_V2 = ('identity_v2', 'placement_table_v2.json', '51f032e3ce9e8a526d44e00efcbbf3a864d30451a7a3bd3a10daf4ffd05feeee')
_PRESETS_V1 = ('identity_v1', os.path.join('presets', 'preset_coeffs.json'),
               'c3abc3bf5509d929d742b32e7a27c73e47ee74325cbd699f32785ce7c80b6461')
LIBRARIES = {
    'identity_v1': {
        'env': 'CHARGEN_MH_LIB', 'root': '/data/chargen_data/metahuman/lib_2026-11-10/mh_lib',
        'version': 'identity_v1', 'levels': ('L0', 'L1', 'L2', 'L3', 'L4', 'PR'), 'flags': (V1_FLAG,),
        'placed': False, 'start_source': False},
    'identity_v2': {
        'env': 'CHARGEN_MH_LIB_V2', 'root': '/data/chargen_data/metahuman/lib_2026-11-12_v2',
        'version': 'identity_v2', 'levels': ('L0', 'L1', 'L2', 'L3'), 'flags': (V2_FLAG,),
        'placed': True, 'start_source': False,
        'table': _TABLE_V2,
        'held_back': ('held_back.json', '8b9133965a6144ce5e4041eb80f045609888c4e9a42a60eee9f0a6266cee7c10'),
        'presets': _PRESETS_V1},
    'identity_v21': {
        'env': 'CHARGEN_MH_LIB_V21', 'root': '/data/chargen_data/metahuman/lib_2026-11-12_v21/s075',
        'version': 'identity_v21', 'levels': ('L0', 'L1', 'L2', 'L3'), 'flags': (),
        'placed': True, 'start_source': True, 's': 0.75,
        'table': _TABLE_V2,
        'basis': (os.path.join(os.pardir, 'offset_basis.json'),
                  '130fa6ea447026ada8385fb6d36737701ed826592c497adbac4432d931e6321b',
                  '5cedbe1161304084b7a2b22b842b29f55748c4b4b20279b935a4986d06b93636'),
        'held_back': ('held_back.json', '7b8daa729c02a1459f78b0f38767129390f36fe06bd1427b677ebb46aa2057ae'),
        'presets': _PRESETS_V1,
        # WP4's per-file manifest (review S4): (the file in the root, its sha256, the root its absolute rows name)
        'manifest': ('manifest_v21_s075.sha256', 'a166b163ae3724400bf5e8fd6e8ad5794798dbb53960a475d3bc6ede2f0ed603',
                     '/data/chargen_data/metahuman/lib_2026-11-12_v21/s075'),
        # face.start_from's start table: a folder (CHARGEN_START_V21 on the box, from
        # authority.tar). No training data with a v2.1 start followed by mix_region.
        # The one-pool table is not built in this copy: build it with start_table_v21.py build, then pin its sha256
        # (and its code sidecar's) here. Until then (None) face.start_from on identity_v21 is refused.
        'start': {'env': 'CHARGEN_START_V21', 'dir': '/data/chargen_data/primitives_2026-11-13/start_v21',
                  'table': ('start_table_v21.json', None),
                  'format': 'start_table_v21/2', 'version': 'e2_face_start_v21', 'rule': 'start_v21_pool_mean',
                  'offset': 'zero', 'n_faces': 1199, 'held_back_absent': ('L2_0865',),
                  # the code sidecar next to the table (revised ruling (a)): the code rows the table was checked with
                  'code': ('start_table_v21.code.json', None)},
        # face.fit_measured's prior on a v2.1 start (placed edits change 1; review NOTE-5): fit_prior_v21.py's file,
        # the pooled z covariance of the 1,199 v2.1 faces (CHARGEN_FIT_PRIOR_V21 on the box, from authority.tar).
        # Not built in this copy (None): build it with fit_prior_v21.py build and pin it here.
        'fit_prior': {
            'env': 'CHARGEN_FIT_PRIOR_V21', 'dir': '/data/chargen_data/primitives_2026-11-13/fit_prior_v21',
            'code': ('fit_prior_v21.code.json', None),
            'table': ('fit_prior_v21.json', None),
            'format': 'fit_prior_v21/2', 'rule': 'v21_pooled_z_cov', 'shrink': {'keep': 0.95, 'diag_mean': 0.05},
            'n_faces': 1199, 'held_back_absent': ('L2_0865',)}},
}
STATE_VERSIONS = {spec['version']: name for name, spec in LIBRARIES.items()}     # identity_v1 -> its library
# face.start_from's source libraries that are refused (fail closed). identity_v21 left it with its pinned start table
#: a start source without a 'start' entry is refused by start_library anyway.
START_REFUSED = {}
START_POOL = 'all'                # the one start pool: every face of the start table


class FaceLibraryError(ValueError):
    """A face or library the authority refuses. The text names the library, the id, versions and pins only."""


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def library_root(name):
    spec = LIBRARIES[name]
    return os.environ.get(spec['env']) or spec['root']


def start_library():
    """The library face.start_from draws its pools from (M1 item 2): the table's one start source, its held-back faces
    excluded. Refused while START_REFUSED names it or it has no pinned start table."""
    names = [n for n, spec in LIBRARIES.items() if spec.get('start_source')]
    if len(names) != 1:
        raise FaceLibraryError(f'the pinned table names {len(names)} start sources, not one')
    if names[0] in START_REFUSED:
        raise FaceLibraryError(START_REFUSED[names[0]])
    if not LIBRARIES[names[0]].get('start'):
        raise FaceLibraryError(f'face.start_from on {names[0]} is refused: no start table is pinned for it')
    return names[0]


def _scale():
    if SCALE not in sys.path:
        sys.path.insert(0, SCALE)


def _v2():
    _scale()
    import identity_spec_v2 as V2            # WP4's module, read-only (rebuild2 runs inside its v1_arithmetic)
    return V2


def _v21():
    _scale()
    import identity_spec_v21 as V21          # WP4's module, read-only (rebuild21 runs inside v2's v1_arithmetic)
    return V21


def group_patches(key):
    return tuple(int(x) for x in str(key).split('+'))


def t_place_of(state):
    """The v2 part of T_place [22, 3] float64 (state cm): each placed group's delta on each of its patches."""
    pl = state['placement']
    T = np.zeros((N_PATCHES, 3), np.float64)
    for key in pl['groups_placed']:
        d = pl['delta_cm'][key]
        for p in group_patches(key):
            T[p] = [float(x) for x in d]
    return T


def t_offset_of(offset_cm):
    """The v2.1 part of T_place [22, 3] float64 (state cm): each group's offset on each of its patches."""
    T = np.zeros((N_PATCHES, 3), np.float64)
    for key, o in offset_cm.items():
        for p in group_patches(key):
            T[p] = [float(x) for x in o]
    return T


class LoadedFace:
    """One library face as the authority holds it: the stored state (never recomputed), its ref, version, flags,
    the held-back reason (None if not held back) and, for a placed library, T_place and the placement block (v2.1:
    and the offset block: offset_cm, s, attempt, basis_sha256)."""
    __slots__ = ('ref', 'state', 'version', 'flags', 'held_back', 't_place', 'placement', 'library', 'offset')

    def __init__(self, ref, state, version, flags, held_back, t_place, placement, library, offset=None):
        self.ref, self.state, self.version, self.flags = ref, state, version, tuple(flags)
        self.held_back, self.t_place, self.placement, self.library = held_back, t_place, placement, library
        self.offset = offset

    @property
    def placed(self):
        return self.t_place is not None


class Library:
    """One entry of the pinned table, opened on first use: its root, its held-back list and (placed libraries) its
    verifier inputs, each checked against its pin."""

    def __init__(self, name, libs):
        if name not in LIBRARIES:
            raise FaceLibraryError(f'library {str(name)[:40]!r} is not in the pinned table '
                                   f'({", ".join(sorted(LIBRARIES))})')
        self.name, self.spec, self.libs = name, LIBRARIES[name], libs
        self.root = libs.root(name)
        self.held = {}                 # id -> reason
        self.held_file = None
        self.table = self.presets = self.blocks = self._basis = self._manifest = None
        if self.spec.get('held_back'):
            fn, pin = self.spec['held_back']
            p = self._pinned(fn, pin)
            with open(p) as f:
                hb = json.load(f)
            if 'persons' in hb:
                self._held_v21(hb)
            else:
                self._held_v2(hb)
            self.held_file = {'file': fn, 'sha256': pin, 'n': len(self.held),
                              'counted': (hb.get('counts') or {}).get('held_back')}
            if self.held_file['counted'] is not None and self.held_file['counted'] != len(self.held):
                raise FaceLibraryError(f'library {name}: held_back.json lists {len(self.held)} faces but counts '
                                       f'{self.held_file["counted"]}')

    def _held_v2(self, hb):
        """v2's file: {'faces': [{id, predicted_blink_edge_ratio_max_v2, ...}], 'counts': {...}}."""
        lim = 14.85
        for row in hb.get('faces', []):
            x = row.get('predicted_blink_edge_ratio_max_v2')
            self.held[row['id']] = (f'predicted blink edge_ratio_max {x} > {lim} (held_back.json)' if x is not None
                                    else 'held back (held_back.json)')

    def _held_v21(self, hb):
        """v2.1's file: {'s', 'max_tries', 'persons': [{k, levels, ids, refused {why: count}, attempts}]}: a person
        whose every attempt was refused, with no face written at this s."""
        if self.spec.get('s') is None or hb.get('s') != self.spec['s']:
            raise FaceLibraryError(f'library {self.name}: held_back.json is for s {str(hb.get("s"))[:20]}, not this '
                                   f'library\'s {self.spec.get("s")}')
        for row in hb['persons']:
            k, levels, fids = row.get('k'), list(row.get('levels') or ()), list(row.get('ids') or ())
            if not isinstance(k, int) or not fids or fids != [f'{lv}_{k:04d}' for lv in levels]:
                raise FaceLibraryError(f'library {self.name}: a held_back.json row is malformed '
                                       f'(person {str(k)[:12]})')
            why = ', '.join(f'{w} {n}' for w, n in sorted((row.get('refused') or {}).items()))
            for fid in fids:
                self.held[fid] = (f'all {hb.get("max_tries")} attempts of person {k} at s {hb["s"]} were refused '
                                  f'({why}); no face was written (held_back.json)')

    def _pinned(self, rel, pin, root=None):
        p = os.path.join(root or self.root, rel)
        shown = os.path.basename(rel) if rel.startswith(os.pardir) else rel
        if not os.path.isfile(p):
            raise FaceLibraryError(f'library {self.name}: {shown} is missing')
        h = file_sha256(p)
        if h != pin:
            raise FaceLibraryError(f'library {self.name}: {shown} has sha256 {h[:16]}, not the pinned {pin[:16]}')
        return p

    def verifier(self):
        """(presets, table, blocks) for identity_spec_v2.rebuild2 / v21.rebuild21, each file checked against its pin
        (placed libraries only)."""
        if self.table is None:
            V2 = _v2()
            src, rel, pin = self.spec['presets']
            pp = self._pinned(rel, pin, root=self.libs.root(src))
            with open(pp) as f:
                presets = json.load(f)
            tsrc, fn, tpin = self.spec['table']
            table = V2.load_table(self._pinned(fn, tpin, root=self.libs.root(tsrc)), presets)
            if table['sha256'] != tpin:
                raise FaceLibraryError(f'library {self.name}: the placement table changed while it was read')
            _, blocks = V2.AS.check_presets(presets)
            self.presets, self.table, self.blocks = presets, table, blocks
        return self.presets, self.table, self.blocks

    def basis(self):
        """The pinned offset basis of a v2.1 library: the file's sha256, the registered basis sha256 (recomputed with
        identity_spec_v21.basis_sha256), and the placement table it was made with."""
        if self._basis is None:
            V21 = _v21()
            if not self.spec.get('basis'):
                raise FaceLibraryError(f'library {self.name} has no offset basis')
            rel, fpin, bpin = self.spec['basis']
            with open(self._pinned(rel, fpin)) as f:
                b = json.load(f)
            _, table, _ = self.verifier()
            if V21.basis_sha256(b) != bpin or b.get('sha256') != bpin:
                raise FaceLibraryError(f'library {self.name}: the offset basis is not the registered {bpin[:16]}')
            if b.get('table_sha256') != table['sha256']:
                raise FaceLibraryError(f'library {self.name}: the offset basis was made with another placement table')
            self._basis = b
        return self._basis

    def manifest(self):
        """{path relative to the root: sha256} of the library's pinned per-file manifest (review S4), or None (a
        library without one). The file must have its pin; every row is '<sha256>  <absolute path>' under the build
        root's folder (the offset basis is one folder up), no path twice; the rows of the held-back list and the
        offset basis must equal their pins."""
        if self._manifest is None and self.spec.get('manifest'):
            fn, pin, built = self.spec['manifest']
            rows = {}
            with open(self._pinned(fn, pin), encoding='utf-8') as f:
                text = f.read()
            for i, line in enumerate(text.splitlines(), 1):
                m = MANIFEST_RE.match(line)
                if not m or not m.group(2).startswith(os.path.dirname(built) + os.sep):
                    raise FaceLibraryError(f'library {self.name}: {fn} line {i} is not a "<sha256>  <path>" row of '
                                           f'this library')
                rel = os.path.relpath(m.group(2), built)
                if rel in rows:
                    raise FaceLibraryError(f'library {self.name}: {fn} names one file twice (line {i})')
                rows[rel] = m.group(1)
            for key in ('held_back', 'basis'):
                if self.spec.get(key):
                    rel, fpin = os.path.normpath(self.spec[key][0]), self.spec[key][1]
                    if rows.get(rel) != fpin:
                        raise FaceLibraryError(f'library {self.name}: {fn}\'s row for {os.path.basename(rel)} is not '
                                               f'its pin {fpin[:16]}')
            self._manifest = rows
        return self._manifest

    def check_pins(self):
        """Open every pinned input of the library (the episode's self test)."""
        if self.spec['placed']:
            self.verifier()
        if self.spec.get('basis'):
            self.basis()
        self.manifest()

    def state_path(self, face_id):
        if not isinstance(face_id, str) or not ID_RE.match(face_id):
            raise FaceLibraryError(f'face id {str(face_id)[:40]!r}: a library id such as L2_0078')
        level = face_id.split('_', 1)[0]
        if level not in self.spec['levels']:
            raise FaceLibraryError(f'{self.name}/{face_id}: level {level} is not in this library '
                                   f'({", ".join(self.spec["levels"])})')
        p = os.path.join(self.root, 'identities', level, face_id, 'state.json')
        if not os.path.isfile(p):
            if face_id in self.held:               # a v2.1 person held back: no state, so no record can name it
                raise FaceLibraryError(f'{self.name}/{face_id} is held back from new work: {self.held[face_id]}')
            raise FaceLibraryError(f'{self.name}/{face_id}: no stored face')
        return p

    def read(self, face_id):
        """(state dict, sha256 of the file's bytes) of a stored face, its version dispatched and verified."""
        p = self.state_path(face_id)
        with open(p, 'rb') as f:
            raw = f.read()
        sha = hashlib.sha256(raw).hexdigest()
        mfst = self.manifest()
        if mfst is not None:                        # review S4: the bytes WP4 wrote, not only a self-consistent state
            want = mfst.get(os.path.relpath(p, self.root))
            if want is None:
                raise FaceLibraryError(f'{self.name}/{face_id}: the state is not in the library\'s manifest')
            if want != sha:
                raise FaceLibraryError(f'{self.name}/{face_id}: the state has sha256 {sha[:16]}, not the '
                                       f'manifest\'s {want[:16]}')
        state = json.loads(raw)
        if not isinstance(state, dict):
            raise FaceLibraryError(f'{self.name}/{face_id}: the state is not a JSON object')
        return state, sha

    def admit(self, face_id, state, sha):
        """LoadedFace of a read state: version dispatch (refuse any other), the v2 / v2.1 verification, T_place."""
        ver = state.get('version')
        ref = {'library': self.name, 'id': face_id, 'sha256': sha}
        if ver != self.spec['version']:
            raise FaceLibraryError(f'{self.name}/{face_id}: state version {str(ver)[:40]!r} is not this library\'s '
                                   f'{self.spec["version"]!r}')
        if state.get('id') != face_id:
            raise FaceLibraryError(f'{self.name}/{face_id}: the state names id {str(state.get("id"))[:40]!r}')
        if state.get('n_patches') != N_PATCHES or len(state.get('coeffs') or ()) != state.get('n_entries'):
            raise FaceLibraryError(f'{self.name}/{face_id}: the state does not have the 22-patch layout')
        if ver == 'identity_v1':
            return LoadedFace(ref, state, ver, self.spec['flags'], self.held.get(face_id), None, None, self.name)
        m = NUM_ID_RE.match(face_id)
        if not m or state.get('level') != m.group(1) or state.get('k') != int(m.group(2)):
            raise FaceLibraryError(f'{self.name}/{face_id}: the state names level {str(state.get("level"))[:8]!r} '
                                   f'and person {str(state.get("k"))[:12]}, not its id\'s')
        if ver == 'identity_v2':
            return self._admit_v2(ref, face_id, state)
        if ver == 'identity_v21':
            return self._admit_v21(ref, face_id, state)
        raise FaceLibraryError(f'{self.name}/{face_id}: no loader for state version {ver!r}')

    def _placement(self, tag, state, V2, table):
        """v2's placement block, checked as rebuild2 needs it: (groups placed, the block the authority keeps)."""
        pl = state.get('placement')
        if not isinstance(pl, dict) or state.get('draw_version') != V2.DRAW_VERSION or pl.get('rule') != V2.RULE:
            raise FaceLibraryError(f'{tag}: not a sampler-v2 state (draw version or placement rule)')
        if pl.get('table_sha256') != table['sha256']:
            raise FaceLibraryError(f'{tag}: drawn with another placement table ({str(pl.get("table_sha256"))[:16]})')
        keys = set(pl.get('delta_cm') or {})
        placed = list(pl.get('groups_placed') or [])
        if not set(placed) <= keys or any(ANCHOR_PATCH in group_patches(k) for k in keys) or \
                any(len(pl['delta_cm'][k]) != 3 for k in keys):
            raise FaceLibraryError(f'{tag}: the placement block is malformed')
        return placed, {'groups_placed': placed,
                        'delta_cm': {k: [float(x) for x in pl['delta_cm'][k]] for k in placed},
                        'table_sha256': table['sha256']}

    @staticmethod
    def _same(tag, v, state, rec, what):
        if v != [float(x) for x in state['coeffs']]:
            worst = max(abs(a - b) for a, b in zip(v, state['coeffs']))
            raise FaceLibraryError(f'{tag}: the state is not its weights + {what} (largest difference {worst:.3g})')
        pl = state['placement']
        dd = max([abs(a - b) for key in rec for a, b in zip(rec[key], pl['delta_cm'][key])] or [0.0])
        if dd != 0.0:
            raise FaceLibraryError(f'{tag}: a stored delta differs from the recomputed one by {dd:.3g} cm')

    def _admit_v2(self, ref, face_id, state):
        V2 = _v2()
        presets, table, blocks = self.verifier()
        tag = f'{self.name}/{face_id}'
        placed, placement = self._placement(tag, state, V2, table)
        try:
            v, rec = V2.rebuild2(state, presets, table)                    # WP4's: inside v1_arithmetic
        except (KeyError, ValueError, RuntimeError, TypeError, IndexError) as e:
            raise FaceLibraryError(f'{tag}: the state does not rebuild from its weights ({type(e).__name__})')
        self._same(tag, v, state, rec, 'placement')
        T = t_place_of(state)
        if T[ANCHOR_PATCH].any():
            raise FaceLibraryError(f'{tag}: the anchor patch 19 moved')
        return LoadedFace(ref, state, 'identity_v2', self.spec['flags'], self.held.get(face_id), T, placement,
                          self.name)

    def _admit_v21(self, ref, face_id, state):
        V2, V21 = _v2(), _v21()
        presets, table, blocks = self.verifier()
        basis = self.basis()
        tag = f'{self.name}/{face_id}'
        if state.get('draw_version') != V21.DRAW_VERSION:
            raise FaceLibraryError(f'{tag}: not a sampler-v2.1 state (draw version)')
        placed, placement = self._placement(tag, state, V2, table)
        off = state.get('offset')
        if not isinstance(off, dict) or off.get('rule') != V21.OFFSET_RULE:
            raise FaceLibraryError(f'{tag}: not a sampler-v2.1 state (offset rule)')
        if off.get('basis_sha256') != basis['sha256'] or off.get('basis_presets') != basis['presets']:
            raise FaceLibraryError(f'{tag}: drawn with another offset basis ({str(off.get("basis_sha256"))[:16]})')
        if type(off.get('s')) is not float or off['s'] != self.spec['s']:
            raise FaceLibraryError(f'{tag}: drawn at s {str(off.get("s"))[:20]}, not this library\'s '
                                   f'{self.spec["s"]}')
        ocm = off.get('offset_cm')
        if not isinstance(ocm, dict) or sorted(ocm) != sorted(basis['groups']) or \
                any(ANCHOR_PATCH in group_patches(k) for k in ocm) or any(len(ocm[k]) != 3 for k in ocm):
            raise FaceLibraryError(f'{tag}: the offset block is malformed')
        try:
            v, info = V21.rebuild21(state, presets, table, basis)          # WP4's: inside v1_arithmetic
        except (KeyError, ValueError, RuntimeError, TypeError, IndexError) as e:
            raise FaceLibraryError(f'{tag}: the state does not rebuild from its weights ({type(e).__name__})')
        self._same(tag, v, state, info['deltas'], 'placement + offset')
        if info['offset_same'] is not True:
            raise FaceLibraryError(f'{tag}: the stored offset is not the one its seed, person, attempt and s draw '
                                   f'with the basis')
        T = t_place_of(state) + t_offset_of(ocm)
        if T[ANCHOR_PATCH].any():
            raise FaceLibraryError(f'{tag}: the anchor patch 19 moved')
        offset = {'offset_cm': {k: [float(x) for x in ocm[k]] for k in basis['groups']}, 's': off['s'],
                  'attempt': off['attempt'], 'basis_sha256': basis['sha256']}
        return LoadedFace(ref, state, 'identity_v21', self.spec['flags'], self.held.get(face_id), T, placement,
                          self.name, offset)


class StartPool:
    """One served row of the start table: the pool's mean weights W [15, J] float64, its placed groups with their mean
    v2 deltas (cm), T_place [22, 3] (offset zero) and the bare start's float32 rest sha256 (the backend checks its own
    bare start against it on first use: ruling Q4)."""
    __slots__ = ('library', 'name', 'n', 'ids_sha256', 'W', 'groups_placed', 'delta_cm', 't_place',
                 'rest32_sha256', 'table_sha256', 'version', 'rule')

    def ref(self):
        return {'library': self.library, 'pool': self.name, 'n': self.n, 'ids_sha256': self.ids_sha256,
                'table_sha256': self.table_sha256}


class StartTable:
    """The pinned start table of a start-source library (facelib.LIBRARIES[name]['start']), checked on open: its sha256,
    its rule fields and the input pins it was built from (this library's held_back, presets, placement table and
    offset basis). pool() serves its one row ('all') or raises FaceLibraryError naming the pool (missing, refused,
    malformed). No training data with a v2.1 start followed by mix_region."""

    def __init__(self, name, libs):
        spec = LIBRARIES[name]
        st = spec.get('start')
        if not st:
            raise FaceLibraryError(f'face.start_from on {name} is refused: no start table is pinned for it')
        self.name, self.spec, self.libs = name, st, libs
        fn, pin = st['table']
        if pin is None:
            raise FaceLibraryError(f'face.start_from on {name} is refused: the one-pool start table {fn} is not built '
                                   f'or pinned in this copy (start_table_v21.py build)')
        d = os.environ.get(st['env']) or st['dir']
        p = os.path.join(d, fn)
        if not os.path.isfile(p):
            raise FaceLibraryError(f'library {name}: the start table {fn} is missing')
        with open(p, 'rb') as f:
            raw = f.read()
        h = hashlib.sha256(raw).hexdigest()
        if h != pin:
            raise FaceLibraryError(f'library {name}: the start table {fn} has sha256 {h[:16]}, not the pinned '
                                   f'{pin[:16]}')
        self.sha256 = h
        doc = json.loads(raw)
        want = {'format': st['format'], 'library': name, 'version': st['version'], 'rule': st['rule'],
                'offset': st['offset']}
        for k, v in want.items():
            if doc.get(k) != v:
                raise FaceLibraryError(f'library {name}: the start table\'s {k} is {str(doc.get(k))[:40]!r}, not '
                                       f'{v!r}')
        faces = doc.get('faces') or {}
        if faces.get('n') != st['n_faces'] or faces.get('held_back_absent') != list(st['held_back_absent']):
            raise FaceLibraryError(f'library {name}: the start table was built from {str(faces.get("n"))[:12]} faces, '
                                   f'not {st["n_faces"]} with {", ".join(st["held_back_absent"])} absent')
        inp = doc.get('inputs') or {}
        pins = {'held_back': spec['held_back'][1], 'presets': spec['presets'][2], 'placement_table': spec['table'][2],
                'offset_basis': spec['basis'][2]}
        for k, v in pins.items():
            if inp.get(k) != v:
                raise FaceLibraryError(f'library {name}: the start table was built with another {k} '
                                       f'({str(inp.get(k))[:16]}, not {v[:16]})')
        self.doc = doc
        self._pools = {}

    def pool(self):
        name = START_POOL
        if name in self._pools:
            return self._pools[name]
        tag = f'face.start_from: pool {name} of {self.name}'
        row = (self.doc.get('pools') or {}).get(name)
        if not isinstance(row, dict):
            raise FaceLibraryError(f'{tag} is not in the start table')
        if 'refused' in row:
            raise FaceLibraryError(f'{tag} is refused in the start table: {str(row["refused"])[:200]}')
        import digest as DG
        try:
            ids = list(row['ids'])
            ok = (isinstance(row['n'], int) and row['n'] == len(ids) > 0
                  and hashlib.sha256(','.join(ids).encode()).hexdigest() == row['ids_sha256'])
            W = np.array(row['W_mean'], np.float64)
            groups = list(row['groups_placed'])
            delta = {g: [float(x) for x in row['delta_cm'][g]] for g in groups}
            ok = ok and W.ndim == 2 and W.shape[0] == 15 and np.isfinite(W).all() and \
                DG.array_digest(W) == row['W_mean_digest'] and sorted(row['delta_cm']) == sorted(groups) and \
                all(len(d) == 3 for d in delta.values()) and \
                not any(ANCHOR_PATCH in group_patches(g) for g in groups) and \
                re.fullmatch(r'[0-9a-f]{64}', str(row['rest32_sha256'])) is not None
            T = t_place_of({'placement': {'groups_placed': groups, 'delta_cm': delta}})
            ok = ok and DG.array_digest(T) == row['t_place_digest'] and not T[ANCHOR_PATCH].any()
        except (KeyError, TypeError, ValueError, IndexError):
            ok = False
        if not ok:
            raise FaceLibraryError(f'{tag}: the start table\'s row is malformed')
        sp = StartPool()
        sp.library, sp.name = self.name, name
        sp.n, sp.ids_sha256 = row['n'], row['ids_sha256']
        sp.W, sp.groups_placed, sp.delta_cm, sp.t_place = W, groups, delta, T
        sp.rest32_sha256, sp.table_sha256 = row['rest32_sha256'], self.sha256
        sp.version, sp.rule = self.spec['version'], self.spec['rule']
        self._pools[name] = sp
        return sp


def code_sidecar(name, which):
    """The pinned code sidecar (format code_sidecar/1) of a library's start table (which='start') or fit prior
    ('fit_prior'), next to its artefact: its sha256 pinned, naming that artefact's file and pinned sha256. Its 'code'
    rows say which code the artefact's content check passed under (m1_start_v21_test / m1_placed_fit_test require them
    to equal the tree's files); the artefact's own sha256 changes only with its content."""
    spec = (LIBRARIES[name].get(which) or {})
    if not spec.get('code'):
        raise FaceLibraryError(f'library {name}: no code sidecar is pinned for its {which}')
    fn, pin = spec['code']
    if pin is None:
        raise FaceLibraryError(f'library {name}: the code sidecar {fn} of its {which} is not pinned in this copy')
    d = os.environ.get(spec['env']) or spec['dir']
    p = os.path.join(d, fn)
    if not os.path.isfile(p):
        raise FaceLibraryError(f'library {name}: the code sidecar {fn} is missing')
    with open(p, 'rb') as f:
        raw = f.read()
    h = hashlib.sha256(raw).hexdigest()
    if h != pin:
        raise FaceLibraryError(f'library {name}: the code sidecar {fn} has sha256 {h[:16]}, not the pinned {pin[:16]}')
    doc = json.loads(raw)
    if (doc.get('format') != 'code_sidecar/1' or doc.get('artefact') != spec['table'][0]
            or doc.get('artefact_sha256') != spec['table'][1] or not isinstance(doc.get('code'), dict)
            or (doc.get('content_check') or {}).get('same_except_code') is not True):
        raise FaceLibraryError(f'library {name}: the code sidecar {fn} is not the one of the pinned {spec["table"][0]} '
                               f'{spec["table"][1][:16]}')
    return doc


class FitPrior:
    """The pinned fit prior of a library (LIBRARIES[name]['fit_prior']; fit_prior_v21.py), checked on open: the
    file's sha256, its rule fields, its covariance file's sha256 and form ('<f8' [d, d], finite, symmetric), its n and
    ids_sha256 equal to the start table's one pool (the same faces), the start table it names. raw: the unshrunk
    covariance; shrink: the rule PlacedFit applies (FaceFit's)."""

    def __init__(self, name, libs):
        spec = LIBRARIES[name]
        fp = spec.get('fit_prior')
        if not fp:
            raise FaceLibraryError(f'face.fit_measured on a {name} start is refused: no fit prior is pinned for it')
        fn, pin = fp['table']
        if pin is None:
            raise FaceLibraryError(f'face.fit_measured on a {name} start is refused: the pooled fit prior {fn} is not '
                                   f'built or pinned in this copy (fit_prior_v21.py build)')
        d = os.environ.get(fp['env']) or fp['dir']
        p = os.path.join(d, fn)
        if not os.path.isfile(p):
            raise FaceLibraryError(f'library {name}: the fit prior {fn} is missing')
        with open(p, 'rb') as f:
            raw = f.read()
        h = hashlib.sha256(raw).hexdigest()
        if h != pin:
            raise FaceLibraryError(f'library {name}: the fit prior {fn} has sha256 {h[:16]}, not the pinned {pin[:16]}')
        doc = json.loads(raw)
        for k in ('format', 'rule', 'shrink'):
            if doc.get(k) != fp[k]:
                raise FaceLibraryError(f'library {name}: the fit prior\'s {k} is {str(doc.get(k))[:40]!r}, not '
                                       f'{fp[k]!r}')
        if doc.get('library') != name:
            raise FaceLibraryError(f'library {name}: the fit prior is of {str(doc.get("library"))[:40]!r}')
        faces = doc.get('faces') or {}
        if faces.get('n') != fp['n_faces'] or faces.get('held_back_absent') != list(fp['held_back_absent']):
            raise FaceLibraryError(f'library {name}: the fit prior was built from {str(faces.get("n"))[:12]} faces, '
                                   f'not {fp["n_faces"]} with {", ".join(fp["held_back_absent"])} absent')
        tab = libs.start_table(name)
        if (doc.get('inputs') or {}).get('start_table') != tab.sha256:
            raise FaceLibraryError(f'library {name}: the fit prior names another start table than the pinned '
                                   f'{tab.sha256[:16]}')
        cv = doc.get('cov') or {}
        cp = os.path.join(d, str(cv.get('file')))
        if not os.path.isfile(cp):
            raise FaceLibraryError(f'library {name}: the fit prior\'s covariance file is missing')
        with open(cp, 'rb') as f:
            craw = f.read()
        if hashlib.sha256(craw).hexdigest() != cv.get('sha256'):
            raise FaceLibraryError(f'library {name}: the fit prior\'s covariance file is not the one it names')
        import io
        C = np.load(io.BytesIO(craw), allow_pickle=False)
        if (C.dtype != np.dtype('<f8') or C.ndim != 2 or C.shape[0] != C.shape[1]
                or not np.isfinite(C).all() or not np.array_equal(C, C.T)):
            raise FaceLibraryError(f'library {name}: the fit prior\'s covariance is malformed')
        row = doc.get('pool') or {}
        pool = tab.doc['pools'].get(START_POOL) or {}
        if row.get('n') != pool.get('n') or row.get('ids_sha256') != pool.get('ids_sha256'):
            raise FaceLibraryError(f'library {name}: the fit prior\'s faces are not the start table\'s pool')
        if row['n'] != fp['n_faces']:
            raise FaceLibraryError(f'library {name}: the fit prior holds {row["n"]} faces, not {fp["n_faces"]}')
        self.name, self.sha256, self.doc, self.shrink = name, h, doc, dict(fp['shrink'])
        self.raw = np.array(C, np.float64)

    def ref(self):
        return {'library': self.name, 'fit_prior_sha256': self.sha256}


class Libraries:
    """The pinned table, opened lazily; LoadedFace per (library, id), verified once per process."""

    def __init__(self, roots=None):
        self.roots = dict(roots or {})          # {library: root} overrides (tests; the authority's own v1 lib)
        self._libs = {}
        self._faces = {}
        self._starts = {}
        self._priors = {}
        self.n_verified = 0

    def root(self, name):
        return self.roots.get(name) or library_root(name)

    def start_table(self, name):
        """The pinned StartTable of a start-source library (opened and checked once per process)."""
        if name not in self._starts:
            self._starts[name] = StartTable(name, self)
        return self._starts[name]

    def fit_prior(self, name):
        """The pinned FitPrior of a library (opened and checked once per process)."""
        if name not in self._priors:
            self._priors[name] = FitPrior(name, self)
        return self._priors[name]

    def library(self, name):
        if name not in self._libs:
            self._libs[name] = Library(name, self)
        return self._libs[name]

    def face(self, library, face_id, sha256=None):
        """The LoadedFace of {library, id}; with sha256, the stored file must still be that file."""
        k = (library, face_id)
        lf = self._faces.get(k)
        if lf is None:
            lib = self.library(library)
            state, sha = lib.read(face_id)
            lf = lib.admit(face_id, state, sha)
            self.n_verified += 1
            self._faces[k] = lf
        if sha256 is not None and sha256 != lf.ref['sha256']:
            raise FaceLibraryError(f'{library}/{face_id}: the stored state has sha256 {lf.ref["sha256"][:16]}, not '
                                   f'the record\'s {str(sha256)[:16]}')
        return lf

    def load(self, library, face_id, replay=False, sha256=None):
        """doc.load_face's admission: new work refuses a held-back face with held_back.json's reason; a replay (a
        record that names the face, with its state sha256) loads it and flags it."""
        if replay and sha256 is None:
            raise FaceLibraryError(f'{library}/{face_id}: a replay names the record\'s state sha256')
        lf = self.face(library, face_id, sha256)
        if lf.held_back and not replay:
            raise FaceLibraryError(f'{library}/{face_id} is held back from new work: {lf.held_back}')
        return lf

    def flags(self, lf):
        """The flags a result of this face carries (v1's R55 flag, v2's superseded flag; a replayed held-back face's
        reason)."""
        out = list(lf.flags)
        if lf.held_back:
            out.append(f'held back: {lf.held_back}')
        return out

    def pins(self):
        """The pinned table as the shot record and the digests name it."""
        out = {}
        for name, spec in LIBRARIES.items():
            out[name] = {'version': spec['version'], 'placed': spec['placed']}
            for k in ('table', 'held_back', 'presets'):
                if spec.get(k):
                    out[name][k] = spec[k][-1]
            if spec.get('basis'):
                out[name]['basis'] = {'file': spec['basis'][1], 'basis_sha256': spec['basis'][2]}
                out[name]['s'] = spec['s']
            if spec.get('start'):
                out[name]['start_table'] = spec['start']['table'][1]
            if spec.get('fit_prior'):
                out[name]['fit_prior'] = spec['fit_prior']['table'][1]
            for which, key in (('start', 'start_table_code'), ('fit_prior', 'fit_prior_code')):
                if (spec.get(which) or {}).get('code'):
                    out[name][key] = spec[which]['code'][1]
        return out
