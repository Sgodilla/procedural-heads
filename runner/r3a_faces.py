"""R3a's faces (design note sections 2-3): the label-free pooled sampler
'r3a_pool_v1', its admission, the pooled-mean start, and R3aFaceAuthority (the scene process's face authority for them).

R-1: nothing here opens presets_meta.json, u9_labels/, a library state (identities/<level>/<id>/state.json), the v1 PR
preset states or E2's pool cache. The pinned inputs are facelib's: preset_coeffs.json, placement_table_v2.json and the
v2.1 offset basis (facelib.Library('identity_v21').verifier() and .basis(), each sha256-checked); the mesh guard's
are face_model_presets.npz, topology_lod0.npz (pinned in placed_guard.py) and the 10 WP4 eval rigs (pinned there too).

The sampler (r3a_pool_v1) is WP4's identity_v21 draw of one person with these changes:
  pool     the 28 free presets: the pinned offset basis's 'presets' (Bo is in neither the basis nor the pool; it stays
           at 0 as the presets model holds it). Uniform picks over the one pool.
  streams  base, patch mixes, noise: random.Random(int(sha256('r3a_pool_v1:<seed>:<k>:<step>:<attempt>')[:16], 16));
           the offset: WP4's own identity_spec_v21.offset_stream(seed, k, attempt), so rebuild21 re-draws it.
  steps    as v1/v2 (identity_spec.Sampler.build and .check, identity_spec_v2.Sampler2.place and .accept, called on
           this object): base 3-5 presets with flat Dirichlet weights (L0), patch mixes (L1), weight noise 0.25 (L2),
           v2 placement from the pinned table, then the v2.1 offset at the library's s (0.75) from the pinned basis.
           Each step has MAX_TRIES (40) attempts; the offset attempt is refused by v1's guards ('v21_<why>') or the
           mesh guard ('v21_mesh_<why>'), as identity_v21_build. A step that runs out raises HeldBack (stop and
           report: Q14). Everything runs inside identity_spec_v2.v1_arithmetic().
  state    identity_v21's L2 state without label keys (FORBIDDEN_KEYS); draw_version 'r3a_pool_v1'; id = the
           person id; seed and k as split_guard gives them (seed_of(pid), the person's number).
  admit    the stored state rebuilds bit for bit: rebuild21 (draw_version mapped to identity_v1 for that call only)
           gives every coefficient, the v2 deltas are recomputed equal, the offset is re-drawn equal (offset_same);
           and a fresh draw at (seed, k) gives the same canonical bytes (draw-time admission, admit_draw).
The pooled mean: every group the uniform 1/28 mix of the 28 free presets (exactified), T_place 0 and offset
0; id 'r3a_pool_mean'. Its admission: its coefficients are identity_spec.rebuild of its weights bit for bit, every
weight set is the exact uniform one, every delta and offset is 0.

R3aFaceAuthority (authority_class(): defined on first use, in the scene process, where backend imports): FaceAuthority
with guard() the shared label-free guard (placed_guard.label_free_guard over the v1 root and the pinned presets and
table, R1-LF; unplaced_guard() is its unplaced(): edits of the faces it serves run the server's own rule), load and
face_of serving its own registry ONLY ({face id: {path, sha256, block,
recipe_sha256}}; any other id, identity_v1 and the PR states included, is refused, never handed to FaceAuthority: the
laptop's topo template uses the pooled mean), every document start refused (base_of, start_mean, start_pool,
start_ref, start_state), and v1_starts, placed_mix, unplaced_mix, roots and allow_unpinned refused (review MUST 2).
It declares document_starts = False and checks its own start with start_problems() (the pooled mean at T-START's
pinned sha256, read again and admitted): backend.self_test runs that instead of its start-pool block once P13's diff
lands (coordinator ruling (a)). Agent and rebuild authorities are built with the gate
(r3a_gate.Gate objects for the people's and the pooled mean's tables); only screening renders (generator mode, marked
not_for_use) may be built without, and must say so (screening=True).

Mesh guard: the shared label-free guard (main b01f414; part-2 review SHOULD 2: the local G1-G3 copy is gone).
The draw's offset attempts are held to G1-G3 as identity_v21_build holds them (MeshGuard.verdict against the person's
v2 face) on the shared guard's MeshGuard (SharedMeshGuard: placed_guard.label_free_guard(...)._open(), whose 29
preset geometries come from the pinned preset_coeffs.json); edits in the scene go through the server's rule
(R3aFaceAuthority.guard()).
"""
import hashlib
import math
import json
import os
import random
import re
import sys

BLAS1 = {'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
for _k, _v in BLAS1.items():           # one BLAS thread before numpy loads (numpy is imported lazily here; SHOULD 3)
    os.environ[_k] = _v

if __package__:
    from . import r3a_gate as GATE
    from . import r3a_markers as M
else:                                   # loaded by path (the scene process)
    import importlib.util as _ilu
    _here = os.path.dirname(os.path.abspath(__file__))
    for _n in ('r3a_markers', 'r3a_gate'):
        if _n not in sys.modules:
            _s = _ilu.spec_from_file_location(_n, os.path.join(_here, _n + '.py'))
            _m = _ilu.module_from_spec(_s)
            sys.modules[_n] = _m
            try:
                _s.loader.exec_module(_m)
            except BaseException:
                del sys.modules[_n]
                raise
    M, GATE = sys.modules['r3a_markers'], sys.modules['r3a_gate']

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCALE = os.path.join(ROOT, 'mh_trial', 'scale')
PLACED_GUARD = os.path.join(ROOT, 'scene_server', 'placed_guard.py')
SAMPLER = M.SAMPLER
LEVEL = 'L2'
POOL_MEAN_FACE = 'r3a_pool_mean'
POOL_MEAN_RULE = 'r3a_uniform_free_presets_v1'
# The S2 pin (after start read s2-try1-b passed): T_START_POOL_SHA is the start slot's state, start_of the
# pinned START_PERSON (below). Before it: 68d772d3..., T-START's v1 pooled mean.
T_START_POOL_SHA = '3cb9c79ca4facadca2c23391f4548abe8ea3dd4b0285bde3d7f6ef89fe0a729d'   # R3b: the mean of all 28
# The 18 Nov fix (coordinator ruling 03:11 (sent as 03:20), option P + S1; module docstring 'r3a_pool_v2'): the pool
# of presets that pass their own G14 screen, the pooled mean over them, and the single-preset screening faces.
POOL_V2 = 'r3a_pool_v2'                             # draw_version of a v2 person and pooled mean; the pool doc's version
POOL_MEAN_RULE_V2 = 'r3a_uniform_passing_presets_v2'
PRESET_RULE = 'r3a_single_free_preset_v1'           # a preset screening face: one free preset, T_place 0, offset 0
PRESET_FACE_PREFIX = 'r3a_preset_'                  # face ids r3a_preset_p00 .. r3a_preset_p27 (sorted free presets)
PRESET_FACE_RE = re.compile(r'^r3a_preset_p([0-9]{2})$')
# The pin patch (after the coordinator registers the 03:05 refusals and runs the real preset pass; ruling 5):
# r3a_presets.py pool writes the pool document, which lands here at this sha256, and r3a_markers.SAMPLER becomes
# r3a_pool_v2. Until then POOL_V2_SHA is None and nothing has a default pool: a v2 draw names its document explicitly.
POOL_V2_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'r3a_pool_v2.json')
POOL_V2_SHA = '4de4e7e000690a23b498544bb7bd27f33179d2c78d9b0982b6fdec5084e3ce39'   # the pin patch
# S2 (amendment 2026-11-18c; S1's v2 pooled mean failed read s1-g14a): R3a's start is one r3a_trn person of the v2
# draw, served in the start slot (POOL_MEAN_FACE at T_START_POOL_SHA) as start_of(that person's state). START_PERSON
# is (person_id, seed, k, the person's own state sha256), pinned with T_START_POOL_SHA (two lines) after its 32-shot
# start read passes. While it is None the start slot holds a pooled mean (start_state: pool_mean_state).
# Pinned 18 Nov: S2 try 1 (the nearest PASS person of the r3a_trn v2 draw), whose start read s2-try1-b passed.
# R3b start (the coordinator's decision A): the S2 start person is one sampled face of three presets and
# lies at one end of the presets' range, so every build started from that face and stayed near it. The start is now
# the plain mean of all 28 free presets (pool_mean_state over START_POOL, sha T_START_POOL_SHA); no start person is
# pinned. R3A_START_PERSON keeps R3a's pin for the record (R3a ran at 7074f80..f3d865e, bb90cafa...).
R3A_START_PERSON = ('dev30100', 9530100, 30100, 'fd025651ab912b822fe64a60da61b8725906db3bef3d7023bd5bb49d49ec0187')
START_PERSON = None
START_POOL = 'all28'                                # the start's pool setting (POOLS), whatever pool people use
START_LEVEL = 'start_person'                        # a start-slot state that is a person's face (start_of)
LIBRARY_NAME = 'identity_v21'                       # facelib's table key (its version string is M.library())
FORBIDDEN_KEYS = ('age',)                           # R-1: a label key; never in an R3a face state
NO_START_TEXT = ('face.start_from: an R3a episode starts from the pooled mean; a document start (the v1 or v2.1 '
                 'start pool) is refused')
REFUSED_AUTHORITY_ARGS = ('v1_starts', 'placed_mix', 'unplaced_mix', 'roots', 'allow_unpinned')


# Varied faces (the fitter round, tools/fitter/varied_draw.py): a person whose identity shape is drawn
# across the full shape space, stored as the start slot's state (T_START_POOL_SHA, byte for byte but for its id and
# level) plus 'shape' (face.set_shape's 405 weights, added after the base's weights: backend.library_weights) and
# 'varied' (the draw's version, seed and kind; no library id, no label). admit_varied checks it; the face guards run
# on the shaped head when it is evaluated (an edited placed face).
VARIED_LEVEL = 'varied'
VARIED_KEYS = ('varied', 'shape')
SHAPE_N = 405


def varied_state(start, pid, shape, varied):
    """The varied person's state: the start slot's state (admitted, at T_START_POOL_SHA) with its id, level VARIED_LEVEL,
    shape (SHAPE_N floats) and varied ({draw_version, seed, kind})."""
    if state_sha256(start) != T_START_POOL_SHA:
        raise R3aFaceError(f'{pid}: a varied face is built on the start slot\'s state (T_START_POOL_SHA)')
    w = [float(x) for x in shape]
    if len(w) != SHAPE_N or not all(math.isfinite(x) for x in w):
        raise R3aFaceError(f'{pid}: a varied face has {SHAPE_N} finite shape weights')
    if not (isinstance(varied, dict) and set(varied) == {'draw_version', 'seed', 'kind'}):
        raise R3aFaceError(f'{pid}: varied is {{draw_version, seed, kind}}')
    st = dict(start, id=pid, level=VARIED_LEVEL, shape=w, varied=dict(varied))
    no_labels(st, pid)
    return st


def admit_varied(state, inputs, pool_doc=None):
    """Admission of a varied person's state (VARIED_LEVEL): without its id, level, shape and varied blocks it is the start
    slot's state at T_START_POOL_SHA, which admit_start_slot admits; the shape is SHAPE_N finite floats. Returns
    admit_start_slot's (T_place, placement, offset)."""
    tag = f'r3a/{str(state.get("id"))[:24]}'
    no_labels(state, tag)
    if state.get('level') != VARIED_LEVEL or not set(VARIED_KEYS) <= set(state):
        raise R3aFaceError(f'{tag}: not a varied face state')
    w = state['shape']
    if not (isinstance(w, list) and len(w) == SHAPE_N and all(type(x) is float and math.isfinite(x) for x in w)):
        raise R3aFaceError(f'{tag}: a varied face has {SHAPE_N} finite shape weights')
    v = state['varied']
    if not (isinstance(v, dict) and set(v) == {'draw_version', 'seed', 'kind'}):
        raise R3aFaceError(f'{tag}: varied is {{draw_version, seed, kind}}')
    base = {k: x for k, x in state.items() if k not in VARIED_KEYS}
    base.update(id=POOL_MEAN_FACE, level='pool_mean')
    if state_sha256(base) != T_START_POOL_SHA:
        raise R3aFaceError(f'{tag}: a varied face\'s base is not the start slot\'s state')
    return admit_start_slot(base, inputs, pool_doc, None)


class R3aFaceError(ValueError):
    """An R3a face that is refused (draw, admission or load)."""


class HeldBack(RuntimeError):
    """Every attempt of a step was refused: the person has no face (Q14: stop and report; no exclusion reason)."""


def wp4():
    """WP4's modules (read-only): (AS, IS, V2, V21). mh_trial/scale goes on sys.path (they import each other by name;
    facelib does the same)."""
    if SCALE not in sys.path:
        sys.path.insert(0, SCALE)
    import anchors_spec as AS
    import identity_spec as IS
    import identity_spec_v2 as V2
    import identity_spec_v21 as V21
    return AS, IS, V2, V21


def facelib():
    return M._facelib()


def canonical_bytes(state):
    return json.dumps(state, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def state_sha256(state):
    return hashlib.sha256(canonical_bytes(state)).hexdigest()


def short(name):
    return str(name).split('/')[-1]


def deep_keys(o, acc=None):
    """Every dict key anywhere in o (the R-1 scan)."""
    acc = set() if acc is None else acc
    if isinstance(o, dict):
        for k, v in o.items():
            acc.add(k)
            deep_keys(v, acc)
    elif isinstance(o, (list, tuple)):
        for v in o:
            deep_keys(v, acc)
    return acc


def no_labels(state, what):
    bad = sorted(set(FORBIDDEN_KEYS) & deep_keys(state))
    if bad:
        raise R3aFaceError(f'{what}: an R3a face state carries {bad} (R-1)')


# --------------------------------------------------------------------------------------------- the pinned inputs
class Inputs:
    """The pinned inputs of the draw, through facelib's own loaders (each file against its pin): presets, placement
    table, blocks, offset basis, s, and the 28 free presets (the basis's 'presets', as full preset keys)."""

    def __init__(self, libs=None):
        FL = facelib()
        self.FL = FL
        self.libs = libs or FL.Libraries()
        lib = self.libs.library(LIBRARY_NAME)
        self.presets, self.table, self.blocks = lib.verifier()
        self.basis = lib.basis()
        self.s = lib.spec['s']
        if not (isinstance(self.s, float) and self.s == 0.75):
            raise R3aFaceError(f'identity_v21 is pinned at s {self.s!r}, not 0.75')
        by_short = {short(p): p for p in self.presets}
        names = list(self.basis['presets'])
        if len(names) != 28 or len(set(names)) != 28 or 'Bo' in names or not set(names) <= set(by_short):
            raise R3aFaceError('the offset basis does not name the 28 free presets')
        if sorted(set(by_short) - set(names)) != ['Bo']:
            raise R3aFaceError('the presets are not the 28 free presets plus Bo')
        self.free = sorted(by_short[n] for n in names)
        sp = lib.spec
        self.pins = {'presets': sp['presets'][2], 'table': sp['table'][2], 'basis_file': sp['basis'][1],
                     'basis': sp['basis'][2], 's': self.s, 'library': M.library()}


# --------------------------------------------------------------------------------------------- the v2 pool
POOL_DOC_KEYS = ('dropped', 'library', 'presets', 'source', 'version')
POOL_SOURCE_KEYS = ('preset_report_sha256', 'preset_table_sha256')
SHA_HEX = re.compile(r'^[0-9a-f]{64}$')


def pool_min():
    """The smallest v2 pool: 3 presets (screen.R3A_POOL_MIN). The user's decision of 18 Nov 2026, about 08:10 (run R3a
    on faces blended only from the presets that pass; G14 amendment 2026-11-18b_R3a_pool3): a literal, not read from
    the pool document or the screen. The draw caps its base and patch mix sizes at the pool size (person,
    patch_mixes), so a pool smaller than WP4's largest mixes (5 and 4) still draws."""
    return 3


def preset_ids(inputs):
    """[(face id, full preset key)]: r3a_preset_p00 .. r3a_preset_p27 over the sorted free presets (inputs.free)."""
    return [(f'{PRESET_FACE_PREFIX}p{i:02d}', key) for i, key in enumerate(inputs.free)]


def pool_keys(doc, inputs):
    """The sorted full preset keys of an r3a_pool_v2 pool document, or R3aFaceError. The document (written by
    runner/r3a_presets.build_pool from the preset screen's sha-pinned table) is exactly {version 'r3a_pool_v2', library
    'identity_v21', presets: the short names that passed, dropped: those that failed, source: {preset_table_sha256,
    preset_report_sha256}}: presets and dropped sorted, disjoint, together the 28 free presets, presets at least
    pool_min() long. Nothing here reads a label."""
    if not isinstance(doc, dict) or tuple(sorted(doc)) != POOL_DOC_KEYS:
        raise R3aFaceError(f'a v2 pool document has exactly the keys {POOL_DOC_KEYS}')
    if doc['version'] != POOL_V2 or doc['library'] != LIBRARY_NAME:
        raise R3aFaceError(f'not an {POOL_V2} pool document of {LIBRARY_NAME}')
    src = doc['source']
    if not isinstance(src, dict) or tuple(sorted(src)) != POOL_SOURCE_KEYS or \
            not all(isinstance(src[k], str) and SHA_HEX.fullmatch(src[k]) for k in POOL_SOURCE_KEYS):
        raise R3aFaceError(f'the pool document\'s source is {{{", ".join(POOL_SOURCE_KEYS)}}}, each a sha256')
    keep, drop = doc['presets'], doc['dropped']
    if not (isinstance(keep, list) and isinstance(drop, list) and all(isinstance(x, str) for x in keep + drop)):
        raise R3aFaceError('the pool document\'s presets and dropped are lists of preset names')
    if keep != sorted(set(keep)) or drop != sorted(set(drop)) or set(keep) & set(drop):
        raise R3aFaceError('the pool document\'s presets and dropped are sorted, each name once, and disjoint')
    by_short = {short(p): p for p in inputs.free}
    if sorted(keep + drop) != sorted(by_short):
        raise R3aFaceError('the pool document\'s presets and dropped are not the 28 free presets')
    if len(keep) < pool_min():
        raise R3aFaceError(f'a v2 pool holds at least {pool_min()} presets, not {len(keep)}')
    return sorted(by_short[n] for n in keep)


def pool_sha256(doc):
    return state_sha256(doc)


def pinned_pool_doc():
    """The pinned r3a_pool_v2 pool document (POOL_V2_FILE at POOL_V2_SHA, canonical bytes), or R3aFaceError: the
    default pool of every v2 draw and admission once r3a_markers.SAMPLER names r3a_pool_v2 (the pin patch)."""
    if POOL_V2_SHA is None:
        raise R3aFaceError(f'the {POOL_V2} pool document is not pinned yet (POOL_V2_SHA is None): name it explicitly')
    return read_pool_doc(POOL_V2_FILE, POOL_V2_SHA, 'pinned')


# R3b (the user's decision: "use all of the 28 presets"): the pool people are drawn from is a setting of
# the draw (r3a_target.py draw --pool). 'pass3' is the pinned document (R3a's pool, and always the start person's);
# 'all28' is that document with every free preset in the pool and none dropped. A state records its pool (pool_ref),
# so admission needs no setting: a person is admitted against the known pool its own state names.
POOLS = ('pass3', 'all28')


def pool_doc_of(name):
    """The pool document of a pool setting (POOLS)."""
    doc = pinned_pool_doc()
    if name in (None, 'pass3'):
        return doc
    if name == 'all28':
        return dict(doc, presets=sorted(doc['presets'] + doc['dropped']), dropped=[])
    raise R3aFaceError(f'pool {str(name)[:20]!r} is not one of {", ".join(POOLS)}')


def known_pool_docs():
    """{pool sha256: document} of the pool settings."""
    return {pool_sha256(d): d for d in (pool_doc_of(n) for n in POOLS)}


def read_pool_doc(path, sha256, what='given'):
    """A pool document file read at its sha256 (review S1): opened O_NOFOLLOW, its bytes at sha256 and
    canonical, else R3aFaceError. The reader of pinned_pool_doc and of r3a_start.py --pool-doc."""
    if not (isinstance(sha256, str) and SHA_HEX.fullmatch(sha256)):
        raise R3aFaceError(f'the {what} {POOL_V2} pool document needs its sha256 (64 hex digits)')
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, 'rb') as f:
            raw = f.read()
    except (OSError, TypeError):
        raise R3aFaceError(f'the {what} {POOL_V2} pool document cannot be read') from None
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise R3aFaceError(f'the {what} {POOL_V2} pool document is not at its pinned sha256')
    try:
        doc = json.loads(raw)
    except ValueError:
        doc = None
    if doc is None or canonical_bytes(doc) != raw:
        raise R3aFaceError(f'the {what} {POOL_V2} pool document is not canonical')
    return doc


def pool_ref(doc):
    """What a v2 state records of its pool: {version, sha256 (of the document's canonical bytes), n_presets}."""
    return {'version': POOL_V2, 'sha256': pool_sha256(doc), 'n_presets': len(doc['presets'])}


# --------------------------------------------------------------------------------------------- the mesh guard
def placed_guard():
    """scene_server/placed_guard.py, the shared label-free guard (main b01f414): the scene process's own module
    when it has this tree's, else this tree's file loaded by path under a private name, with facelib bound to
    facelib() for the import (placed_guard imports facelib by name; the runner process has no scene_server on its
    path). Importing it opens nothing."""
    m = sys.modules.get('placed_guard')
    if m is not None and os.path.realpath(getattr(m, '__file__', '') or '') == os.path.realpath(PLACED_GUARD):
        return m
    scene = os.path.realpath(os.path.dirname(PLACED_GUARD))
    if m is None and scene in {os.path.realpath(x) for x in sys.path if x}:    # a scene process: its own module
        import placed_guard as m2
        if os.path.realpath(m2.__file__) == os.path.realpath(PLACED_GUARD):
            return m2
    name = 'runner_r3a_placed_guard'
    if name not in sys.modules:
        import importlib.util as ilu
        FLm = facelib()
        had = sys.modules.get('facelib')
        if had is None:
            sys.modules['facelib'] = FLm
        try:
            spec = ilu.spec_from_file_location(name, PLACED_GUARD)
            m = ilu.module_from_spec(spec)
            sys.modules[name] = m
            try:
                spec.loader.exec_module(m)
            except BaseException:
                del sys.modules[name]
                raise
        finally:
            if had is None:
                del sys.modules['facelib']
    return sys.modules[name]


def guard_pins(PG, v1root):
    """The shared guard's pinned inputs (placed_guard.py's own pins) and the code that applies them."""
    return {'placed_guard.py': _file_sha(PG.__file__), 'mesh_guard_v21': PG.MESH_GUARD_SHA256,
            'eval': dict(PG.EVAL_PINS), 'presets': PG.PRESETS[1], 'topology': PG.TOPOLOGY[1],
            'face_model_presets': _file_sha(os.path.join(v1root, 'face_model_presets.npz'))}


def _file_sha(path):
    return facelib().file_sha256(path)


class SharedMeshGuard:
    """The draw's mesh guard (G1-G3 as identity_v21_build applies them to an offset attempt: mesh_guard_v21's
    MeshGuard.verdict against the person's v2 face, G3's reference) on the SHARED label-free guard's MeshGuard:
    placed_guard.label_free_guard(v1root, presets, table) (R1-LF; its pins checked, the presets must be the pinned
    preset_coeffs.json, the 29 preset geometries from that file: preset_mesh_guard). No MeshGuard data is built here
    (part-2 review SHOULD 2: the local G1-G3 copy is gone). .pg is the PlacedGuard (the server's edit rule)."""

    def __init__(self, inputs, v1root=None):
        PG = placed_guard()
        v1root = v1root or facelib().library_root('identity_v1')
        self.pg = PG.label_free_guard(v1root, inputs.presets, inputs.table)
        self.G = self.pg._open()                        # check_pins, the pinned presets, the shared MeshGuard
        self.pins = dict(guard_pins(PG, v1root), library=inputs.pins['presets'])
        self._ref = (None, None)

    def numbers(self, state_like):
        """MeshGuard.measure of the rest of {coeffs, patch_weights, n_patches} (cm)."""
        return self.G.measure(self.G.rest(state_like))

    def __call__(self, cand, v2_face):
        """(ok, {'why', 'L2': numbers}) of a candidate v2.1 state against its v2 face (G3's reference)."""
        sl = {'id': v2_face['id'], 'coeffs': cand, 'patch_weights': v2_face['patch_weights'],
              'n_patches': v2_face['n_patches']}
        num = self.numbers(sl)
        key = hashlib.sha256(json.dumps([float(x) for x in v2_face['coeffs']]).encode()).hexdigest()
        if self._ref[0] != key:                      # the v2 face is the same for every offset attempt of a draw
            self._ref = (key, self.numbers(v2_face))
        ref = self._ref[1]
        why = self.G.verdict(num, ref)
        return why == '', {'why': why, 'L2': {
            'G1_edge_min_ratio': round(num['edge_min_ratio_to_preset_min'], 6), 'G2_blink_pred': round(num['blink_pred'], 6),
            'G3_eye_edges_under_0.5x': num['eye_edges_under_0.5x'], 'G3_eye_edges_under_0.5x_v2': ref['eye_edges_under_0.5x'],
            'G3_tris_flipped': num['tris_flipped_vs_presets'], 'G3_tris_flipped_v2': ref['tris_flipped_vs_presets'],
            'refused_by': why}}


# --------------------------------------------------------------------------------------------- the sampler
class PoolSampler:
    """r3a_pool_v1 (module docstring). Subclass-free: v1's build / check and v2's place / accept run on this object
    (they need presets, names, blocks, groups, scale, table); pools never come from labels.

    pool_doc (the 18 Nov fix): an r3a_pool_v2 pool document (pool_keys). The sampler then draws r3a_pool_v2: the same
    steps over the passing presets only (base, patch mixes and noise directions over that pool, each mix size capped
    at the pool size: the pool3 amendment; the v2.1 offset as before), its streams named r3a_pool_v2, and every state records the pool (pool_ref). Without it, r3a_pool_v1 as
    before, byte for byte, until r3a_markers.SAMPLER names r3a_pool_v2; from then on the pinned pool document
    (pinned_pool_doc), and no default at all while it is unpinned."""

    def __init__(self, inputs, guard, max_tries=None, pool_doc=None):
        AS, IS, V2, V21 = wp4()
        self.AS, self.IS, self.V2, self.V21 = AS, IS, V2, V21
        self.inputs, self.guard = inputs, guard
        self.presets, self.table, self.basis, self.s = inputs.presets, inputs.table, inputs.basis, inputs.s
        self.max_tries = max_tries or IS.MAX_TRIES
        with V2.v1_arithmetic():
            self.names, self.blocks = AS.check_presets(self.presets)
            self.groups = IS.groups_of(len(self.blocks))
            self.scale = IS.preset_scale(self.presets)
        if pool_doc is None and SAMPLER == POOL_V2:
            pool_doc = pinned_pool_doc()                 # the pin patch: a v2 draw always names its pool
        if pool_doc is None:
            self.name, self.pool, self.pool_doc, self.pool_ref = SAMPLER, list(inputs.free), None, None
        else:
            self.name, self.pool = POOL_V2, pool_keys(pool_doc, inputs)
            self.pool_doc, self.pool_ref = json.loads(canonical_bytes(pool_doc)), pool_ref(pool_doc)
        self.seed = None
        if [V2.gkey(g) for g in self.groups] != list(self.basis['groups']):
            raise R3aFaceError('the offset basis groups are not the sampler groups')

    # v1 / v2 steps, on this object
    def build(self, base, pmix, ndir, sigma):
        return self.IS.Sampler.build(self, base, pmix, ndir, sigma)

    def check(self, v):
        return self.IS.Sampler.check(self, v)

    def place(self, v1_state, used, base_state, base_w):
        return self.V2.Sampler2.place(self, v1_state, used, base_state, base_w)

    def accept(self, v1_state, used, base_state, base_w):
        return self.V2.Sampler2.accept(self, v1_state, used, base_state, base_w)

    # the pooled draw's own streams (named by the sampler: r3a_pool_v1, or r3a_pool_v2 with a pool document)
    def stream(self, seed, k, step, attempt):
        s = int(hashlib.sha256(f'{self.name}:{seed}:{k}:{step}:{attempt}'.encode()).hexdigest()[:16], 16)
        return random.Random(s), s

    def person(self, seed, k, attempt):
        IS, AS = self.IS, self.AS
        pool = self.pool
        rng, s = self.stream(seed, k, 'base', attempt)
        n = min(rng.randint(*IS.BASE_N), len(pool))        # the pool3 amendment: at most the pool (v1: 28, unchanged)
        chosen = IS.pick(rng, pool, [1.0] * len(pool), n)
        w = AS.exact_weights(rng, n)
        return {'stream_seed': s, 'presets': chosen, 'weights': w, 'pool': list(pool)}

    def patch_mixes(self, seed, k, attempt, base):
        IS, AS = self.IS, self.AS
        rng, s = self.stream(seed, k, 'patch', attempt)
        pool = base['pool']
        bw = dict(zip(base['presets'], base['weights']))
        out = {}
        for g in self.groups:
            if rng.random() >= IS.P_PATCH:
                out[g] = None
                continue
            n = min(rng.randint(*IS.PATCH_N), len(pool))    # the pool3 amendment: at most the pool (v1: 28, unchanged)
            chosen = IS.pick(rng, pool, [1.0] * len(pool), n)
            w = AS.exact_weights(rng, n)
            t = 1.0 if rng.random() < IS.P_REPLACE else rng.uniform(*IS.BLEND_T)
            comb = {}
            for p, x in bw.items():
                comb[p] = comb.get(p, 0.0) + (1.0 - t) * x
            for p, x in zip(chosen, w):
                comb[p] = comb.get(p, 0.0) + t * x
            comb = {p: x for p, x in comb.items() if x != 0.0}
            names = sorted(comb)
            out[g] = {'presets': chosen, 'weights': w, 'share': t,
                      'mix': dict(zip(names, IS.exactify([comb[p] for p in names])))}
        return out, s

    def noise_dirs(self, seed, k, attempt, base):
        import math
        rng, s = self.stream(seed, k, 'noise', attempt)
        pool = base['pool']
        out = {}
        for g in self.groups:
            z = [rng.gauss(0.0, 1.0) for _ in pool]
            m = self.IS.lr_sum(z) / len(z)
            out[g] = {p: (x - m) / math.sqrt(len(pool) - 1) for p, x in zip(pool, z)}
        return out, s

    def draw(self, pid, seed, k):
        """(state, info) of person pid at (seed, k): the L2 identity_v21 state (no label keys) and the attempts and
        refusals {step: {why: n}}, the guard's numbers. HeldBack when a step runs out of attempts."""
        IS, V2, V21 = self.IS, self.V2, self.V21
        sigma = IS.NOISE[LEVEL]
        refused = {'base': {}, 'patch': {}, 'noise': {}, 'offset': {}}
        att = {}

        def count(step, why):
            refused[step][why] = refused[step].get(why, 0) + 1

        with V2.v1_arithmetic():
            for a in range(1, self.max_tries + 1):                    # L0: the base
                base = self.person(seed, k, a)
                v0, used0 = self.build(base, None, None, 0.0)
                why = self.check(v0)
                if why is None:
                    att['base'] = a
                    base_state, base_w = v0, dict(zip(base['presets'], base['weights']))
                    break
                count('base', why)
            else:
                raise HeldBack(f'{pid}: no base in {self.max_tries} attempts')
            for a in range(1, self.max_tries + 1):                    # L1: per-group mixes, v2 placement
                pmix, _ = self.patch_mixes(seed, k, a, base)
                v1, used = self.build(base, pmix, None, 0.0)
                _v, _d, _p, why = self.accept(v1, used, base_state, base_w)
                if why is None:
                    att['patch'] = a
                    break
                count('patch', why)
            else:
                raise HeldBack(f'{pid}: no patch mixes in {self.max_tries} attempts')
            for a in range(1, self.max_tries + 1):                    # L2: weight noise, v2 placement
                ndir, _ = self.noise_dirs(seed, k, a, base)
                v1, used = self.build(base, pmix, ndir, sigma)
                v2, deltas, placed, why = self.accept(v1, used, base_state, base_w)
                if why is None:
                    att['noise'] = a
                    break
                count('noise', why)
            else:
                raise HeldBack(f'{pid}: no L2 noise in {self.max_tries} attempts')
            near2 = IS.nearest_preset(v2, self.presets, self.scale)
            w_all = [x for wd in used.values() for x in wd.values()]
            v2_face = {
                'id': pid, 'version': V21.VERSION, 'draw_version': self.name, 'level': LEVEL, 'k': k, 'seed': seed,
                'base': {'presets': [short(p) for p in base['presets']], 'weights': base['weights'],
                         'stream_seed': base['stream_seed']},
                'groups_with_own_mix': [V2.gkey(g) for g in self.groups if pmix.get(g) is not None],
                'patch_mixes': {V2.gkey(g): (None if m is None else {
                    'presets': [short(p) for p in m['presets']], 'weights': m['weights'], 'share': m['share'],
                    'mix': {short(p): x for p, x in m['mix'].items()}}) for g, m in pmix.items()},
                'noise_sigma': sigma, 'attempts': dict(att),
                'patch_weights': {g: {short(p): x for p, x in sorted(wd.items())} for g, wd in used.items()},
                'placement': {'rule': V2.RULE,
                              'placement_weights': {short(p): x for p, x in sorted(zip(base['presets'], base['weights']))},
                              'table_sha256': self.table.get('sha256'), 'delta_cm': deltas, 'groups_placed': placed,
                              'max_abs_delta_mm': round(10.0 * max([abs(c) for d in deltas.values() for c in d] or [0.0]), 4),
                              'v1_coeffs_sha256': V2.coeffs_sha256(v1)},
                'weights_min': round(min(w_all), 4), 'weights_max': round(max(w_all), 4),
                'nearest_preset': short(near2[1]), 'nearest_preset_in_preset_distances': near2[0],
                'n_patches': len(self.blocks), 'n_entries': len(v2), 'coeffs': v2}
            n = len(self.basis['Xc'])
            log = []
            for a in range(1, self.max_tries + 1):                    # the v2.1 offset
                z, z2, rej, ss = V21.draw_z(seed, k, a, n)
                o = V21.offset_of(z, self.s, self.basis)
                cand = V21.apply_offset(v2, self.blocks, o)
                why, gnum = self.check(cand), None
                why = None if why is None else f'v21_{why}'
                if why is None and self.guard is not None:
                    ok, gnum = self.guard(cand, v2_face)
                    if not ok:
                        why = 'v21_mesh_' + gnum['why']
                if why is None:
                    near = IS.nearest_preset(cand, self.presets, self.scale)
                    st = dict(v2_face)
                    st.update(nearest_preset=short(near[1]), nearest_preset_in_preset_distances=near[0])
                    st['offset'] = {'rule': V21.OFFSET_RULE, 's': self.s, 'attempt': a, 'stream_seed': ss,
                                    'chi2_limit': V21.CHI2_95[n], 'chi2_rejections': rej, 'z': z, 'z2': z2,
                                    'offset_cm': o,
                                    'max_abs_offset_mm': round(10.0 * max(abs(c) for x in o.values() for c in x), 4),
                                    'basis_sha256': self.basis['sha256'], 'basis_presets': self.basis['presets'],
                                    'refused': dict(refused['offset']),
                                    'guard': None if gnum is None else {'L2': gnum['L2']}}
                    st['v2_coeffs_sha256'] = V2.coeffs_sha256(v2)
                    if self.pool_ref is not None:
                        st['pool'] = dict(self.pool_ref)
                    st['coeffs'] = cand
                    st['attempts'] = dict(att, offset=a)
                    no_labels(st, pid)
                    return st, {'attempts': dict(att, offset=a), 'refused': refused, 'offset_log': log,
                                'guard': None if gnum is None else gnum['L2']}
                count('offset', why)
                log.append({'attempt': a, 'why': why, 'z2': z2})
            raise HeldBack(f'{pid}: every offset attempt was refused ({refused["offset"]})')


# --------------------------------------------------------------------------------------------- admission
def _same(tag, v, state, rec):
    if v != [float(x) for x in state['coeffs']]:
        worst = max(abs(a - b) for a, b in zip(v, state['coeffs']))
        raise R3aFaceError(f'{tag}: the state is not its weights + placement + offset (largest difference {worst:.3g})')
    pl = state['placement']
    dd = max([abs(a - b) for key in rec for a, b in zip(rec[key], pl['delta_cm'][key])] or [0.0])
    if dd != 0.0:
        raise R3aFaceError(f'{tag}: a stored delta differs from the recomputed one by {dd:.3g} cm')


def _pool_of(pool_doc, inputs, tag, state=None):
    """(draw_version, short names of the pool or None, pool_ref or None) a state must have: r3a_pool_v2's with a pool
    document, else r3a_markers.SAMPLER's: r3a_pool_v1, or once SAMPLER names r3a_pool_v2 the pinned pool document's
    (pinned_pool_doc: refused while it is unpinned). R3b: with no document given, a person state that names a known
    pool setting (known_pool_docs, by the sha256 its pool block records) is held to that pool's document."""
    if pool_doc is None and SAMPLER == POOL_V2:
        ref = state.get('pool') if isinstance(state, dict) else None
        pool_doc = known_pool_docs().get(ref.get('sha256')) if isinstance(ref, dict) else None
        pool_doc = pool_doc or pinned_pool_doc()
    if pool_doc is None:
        return SAMPLER, None, None
    return POOL_V2, {short(p) for p in pool_keys(pool_doc, inputs)}, pool_ref(pool_doc)


def _weights_in_pool(state, names, tag):
    """Every preset a v2 state names in its patch weights, its placement weights and its base mix is in the pool
    (the review's NIT, 18 Nov: placement_weights feed the deltas)."""
    used = {p for wd in (state.get('patch_weights') or {}).values() if isinstance(wd, dict) for p in wd}
    if not used or not used <= names:
        raise R3aFaceError(f'{tag}: a weight names a preset outside the v2 pool')
    pl = state.get('placement')
    plw = pl.get('placement_weights') if isinstance(pl, dict) else None
    if not isinstance(plw, dict) or not plw or not set(plw) <= names:
        raise R3aFaceError(f'{tag}: a placement weight names a preset outside the v2 pool')
    base = state.get('base')
    bp = base.get('presets') if isinstance(base, dict) else None
    if not isinstance(bp, list) or not bp or not set(bp) <= names:
        raise R3aFaceError(f'{tag}: a base preset is outside the v2 pool')


def admit_person(state, inputs, pool_doc=None):
    """Admission of a stored R3a person state (facelib._admit_v21's checks with draw_version r3a_pool_v1, or
    r3a_pool_v2 with its pool document: the state's pool is that document's and every weight names a pool preset):
    returns (T_place [22, 3], placement block, offset block) as facelib.LoadedFace takes them; R3aFaceError
    otherwise."""
    AS, IS, V2, V21 = wp4()
    FL = facelib()
    tag = f'r3a/{str(state.get("id"))[:24]}'
    no_labels(state, tag)
    want, names, ref = _pool_of(pool_doc, inputs, tag, state)
    if state.get('version') != V21.VERSION or state.get('draw_version') != want or state.get('level') != LEVEL:
        raise R3aFaceError(f'{tag}: not an {want} L2 identity_v21 state')
    if state.get('pool') != ref:
        raise R3aFaceError(f'{tag}: the state\'s pool is not the given pool document')
    if names is not None:
        _weights_in_pool(state, names, tag)
    if state.get('n_patches') != FL.N_PATCHES or len(state.get('coeffs') or ()) != state.get('n_entries'):
        raise R3aFaceError(f'{tag}: the state does not have the 22-patch layout')
    pl = state.get('placement')
    if not isinstance(pl, dict) or pl.get('rule') != V2.RULE or pl.get('table_sha256') != inputs.table['sha256']:
        raise R3aFaceError(f'{tag}: not a v2 placement on the pinned table')
    keys = set(pl.get('delta_cm') or {})
    placed = list(pl.get('groups_placed') or [])
    if not set(placed) <= keys or any(FL.ANCHOR_PATCH in FL.group_patches(x) for x in keys) or \
            any(len(pl['delta_cm'][x]) != 3 for x in keys):
        raise R3aFaceError(f'{tag}: the placement block is malformed')
    off = state.get('offset')
    basis = inputs.basis
    if not isinstance(off, dict) or off.get('rule') != V21.OFFSET_RULE or off.get('basis_sha256') != basis['sha256'] \
            or off.get('basis_presets') != basis['presets'] or type(off.get('s')) is not float or off['s'] != inputs.s:
        raise R3aFaceError(f'{tag}: not the v2.1 offset on the pinned basis at s {inputs.s}')
    ocm = off.get('offset_cm')
    if not isinstance(ocm, dict) or sorted(ocm) != sorted(basis['groups']) or any(len(ocm[x]) != 3 for x in ocm):
        raise R3aFaceError(f'{tag}: the offset block is malformed')
    try:
        v, info = V21.rebuild21(dict(state, draw_version=V21.DRAW_VERSION), inputs.presets, inputs.table, basis)
    except (KeyError, ValueError, RuntimeError, TypeError, IndexError) as e:
        raise R3aFaceError(f'{tag}: the state does not rebuild from its weights ({type(e).__name__})') from None
    _same(tag, v, state, info['deltas'])
    if info['offset_same'] is not True:
        raise R3aFaceError(f'{tag}: the stored offset is not the one its seed, person, attempt and s draw')
    T = FL.t_place_of(state) + FL.t_offset_of(ocm)
    if T[FL.ANCHOR_PATCH].any():
        raise R3aFaceError(f'{tag}: the anchor patch 19 moved')
    placement = {'groups_placed': placed, 'delta_cm': {x: [float(c) for c in pl['delta_cm'][x]] for x in placed},
                 'table_sha256': inputs.table['sha256']}
    offset = {'offset_cm': {x: [float(c) for c in ocm[x]] for x in basis['groups']}, 's': off['s'],
              'attempt': off['attempt'], 'basis_sha256': basis['sha256']}
    return T, placement, offset


def admit_draw(sampler, pid, seed, k, state):
    """Draw-time admission: a fresh draw at (seed, k) gives the same canonical bytes, and admit_person passes."""
    again, _ = sampler.draw(pid, seed, k)
    if canonical_bytes(again) != canonical_bytes(state):
        raise R3aFaceError(f'{pid}: a second draw at the same seed gives other bytes')
    if isinstance(state, dict) and state.get('level') == VARIED_LEVEL:
        return admit_varied(state, sampler.inputs, sampler.pool_doc)
    return admit_person(state, sampler.inputs, sampler.pool_doc)


def uniform_weights(inputs, pool=None):
    """{full preset key: weight}: the exact uniform mix of the free presets (1/28), or of pool (the v2 pool's full
    keys, 1/len), exactified (sums to exactly 1)."""
    AS, IS, V2, V21 = wp4()
    keys = list(inputs.free if pool is None else pool)
    with V2.v1_arithmetic():
        w = IS.exactify([1.0 / len(keys)] * len(keys))
    return dict(zip(keys, w))


def pool_mean_state(sampler):
    """The pooled-mean start: every group and patch 19 at the uniform mix, T_place 0, offset 0. With a v2
    pool document (S1) the uniform mix of the passing presets (rule r3a_uniform_passing_presets_v2, draw_version
    r3a_pool_v2, the pool recorded); without one, the v1 pooled mean byte for byte."""
    IS, V2 = sampler.IS, sampler.V2
    v2 = sampler.pool_doc is not None
    uw = uniform_weights(sampler.inputs, sampler.pool if v2 else None)
    rule = POOL_MEAN_RULE_V2 if v2 else POOL_MEAN_RULE
    base = {'presets': list(uw), 'weights': list(uw.values()), 'pool': list(sampler.pool)}
    with V2.v1_arithmetic():
        v, used = sampler.build(base, None, None, 0.0)
        why = sampler.check(v)
        near = IS.nearest_preset(v, sampler.presets, sampler.scale)
    if why is not None:
        raise R3aFaceError(f'the pooled mean fails v1 guard {why}')
    zero = {V2.gkey(g): [0.0, 0.0, 0.0] for g in sampler.groups}
    st = {'id': POOL_MEAN_FACE, 'version': sampler.V21.VERSION, 'draw_version': sampler.name, 'level': 'pool_mean',
          'rule': rule,
          'patch_weights': {g: {short(p): x for p, x in sorted(wd.items())} for g, wd in used.items()},
          'placement': {'rule': V2.RULE, 'placement_weights': {short(p): x for p, x in sorted(uw.items())},
                        'table_sha256': sampler.table.get('sha256'), 'delta_cm': dict(zero), 'groups_placed': [],
                        'max_abs_delta_mm': 0.0},
          'offset': {'rule': rule, 's': sampler.s, 'offset_cm': dict(zero), 'max_abs_offset_mm': 0.0,
                     'basis_sha256': sampler.basis['sha256'], 'basis_presets': sampler.basis['presets']},
          'nearest_preset': short(near[1]), 'nearest_preset_in_preset_distances': near[0],
          'n_patches': len(sampler.blocks), 'n_entries': len(v), 'coeffs': v}
    if v2:
        st['pool'] = dict(sampler.pool_ref)
    no_labels(st, POOL_MEAN_FACE)
    return st


def _zero_face_checks(state, inputs, uw, rule, tag, what, cwhat):
    """The weights, placement, offset and coefficients of a face with every group at the mix uw (short names), T_place 0
    and offset 0 (the pooled mean, a preset screening face)."""
    AS, IS, V2, V21 = wp4()
    FL = facelib()
    pw = state.get('patch_weights') or {}
    if sorted(pw) != sorted([V2.gkey(g) for g in IS.groups_of(FL.N_PATCHES)] + [str(FL.ANCHOR_PATCH)]):
        raise R3aFaceError(f'{tag}: the weights do not cover every group')
    if any(dict(w) != uw for w in pw.values()):
        raise R3aFaceError(f'{tag}: a group is not {what}')
    pl, off = state.get('placement') or {}, state.get('offset') or {}
    if pl.get('rule') != V2.RULE or pl.get('table_sha256') != inputs.table['sha256'] or pl.get('groups_placed') != [] \
            or pl.get('placement_weights') != uw or any(d != [0.0, 0.0, 0.0] for d in (pl.get('delta_cm') or {}).values()):
        raise R3aFaceError(f'{tag}: the placement is not zero on the pinned table')
    if off.get('rule') != rule or off.get('basis_sha256') != inputs.basis['sha256'] or \
            sorted(off.get('offset_cm') or {}) != sorted(inputs.basis['groups']) or \
            any(o != [0.0, 0.0, 0.0] for o in off['offset_cm'].values()) or off.get('s') != inputs.s:
        raise R3aFaceError(f'{tag}: the offset is not zero on the pinned basis')
    with V2.v1_arithmetic():
        v = IS.rebuild(state, inputs.presets)
    if v != [float(x) for x in state['coeffs']] or len(v) != state.get('n_entries'):
        raise R3aFaceError(f'{tag}: the coefficients are not {cwhat}')


def admit_pool_mean(state, inputs, pool_doc=None):
    """Admission of the stored pooled mean: (T_place 0, placement, offset 0) or R3aFaceError. With a v2 pool document:
    the v2 pooled mean of that pool (its rule, draw_version and pool; every group the exact uniform mix of the
    passing presets); without one, the v1 pooled mean, or once r3a_markers.SAMPLER names r3a_pool_v2 the pinned pool
    document's v2 pooled mean (pinned_pool_doc: refused while it is unpinned)."""
    AS, IS, V2, V21 = wp4()
    tag = f'r3a/{POOL_MEAN_FACE}'
    no_labels(state, tag)
    want, names, ref = _pool_of(pool_doc, inputs, tag)
    rule = POOL_MEAN_RULE if names is None else POOL_MEAN_RULE_V2
    if state.get('id') != POOL_MEAN_FACE or state.get('version') != V21.VERSION or \
            state.get('draw_version') != want or state.get('rule') != rule:
        raise R3aFaceError(f'{tag}: not the r3a pooled-mean state')
    if state.get('pool') != ref:
        raise R3aFaceError(f'{tag}: the state\'s pool is not the given pool document')
    pool = None if names is None else sorted(p for p in inputs.free if short(p) in names)   # pool_keys' order
    uw = {short(p): x for p, x in uniform_weights(inputs, pool).items()}
    what = ('the exact uniform mix of the 28 free presets' if pool is None else
            'the exact uniform mix of the v2 pool\'s presets')
    _zero_face_checks(state, inputs, uw, rule, tag, what, 'the uniform mix')
    return _zero_face(inputs)


def start_of(person):
    """The start-slot state of an R3a v2 person state (S2): the person's state with id POOL_MEAN_FACE, level
    START_LEVEL and source {person_id, face_state_sha256} (the person's own state sha256); every other field (weights,
    placement, offset, coeffs, seed, k, pool) byte for byte the person's. No label is read or written."""
    if not isinstance(person, dict) or person.get('level') != LEVEL or person.get('draw_version') != POOL_V2 or \
            not isinstance(person.get('id'), str) or 'source' in person:
        raise R3aFaceError('start_of: not an r3a_pool_v2 L2 person state')
    st = json.loads(canonical_bytes(person))
    st.update(id=POOL_MEAN_FACE, level=START_LEVEL,
              source={'person_id': person['id'], 'face_state_sha256': state_sha256(person)})
    no_labels(st, POOL_MEAN_FACE)
    return st


def person_of(start):
    """start_of's inverse: the person state a start-slot state was made from (R3aFaceError if it is not one)."""
    src = start.get('source') if isinstance(start, dict) else None
    if not isinstance(start, dict) or start.get('id') != POOL_MEAN_FACE or start.get('level') != START_LEVEL or not isinstance(src, dict) or \
            set(src) != {'person_id', 'face_state_sha256'} or not isinstance(src['person_id'], str):
        raise R3aFaceError(f'r3a/{POOL_MEAN_FACE}: not a start-person state')
    p = json.loads(canonical_bytes(start))
    p.pop('source')
    p.update(id=src['person_id'], level=LEVEL)
    return p


SPLIT_GUARD = os.path.join(ROOT, 'photoreal', 'split_guard.py')
SPLIT_GUARD_NAME = 'r3a_dep_split_guard'           # r3a_target.dep's private name for it


def _split_guard():
    """photoreal/split_guard.py as r3a_target loads it (one module: its LEDGER is the one the draws use). In a scene
    process (scene_proc.py under python -I loads this file by path; runner/ is no package there, so r3a_target cannot
    be imported) the module r3a_target.dep registered is used when present, else this tree's file is loaded by path
    under the same private name. Found by the S2 pin: the scene process's start admission redraws the start
    person, which reads the ledger."""
    m = sys.modules.get(SPLIT_GUARD_NAME)
    if m is not None:
        if os.path.realpath(getattr(m, '__file__', '') or '') != os.path.realpath(SPLIT_GUARD):
            raise R3aFaceError('another split_guard module is loaded')
        return m
    if __package__:                                  # runner.r3a_faces: r3a_target's dep, as the draws load it
        import importlib
        return importlib.import_module(__package__ + '.r3a_target').dep('split_guard')
    import importlib.util as ilu
    spec = ilu.spec_from_file_location(SPLIT_GUARD_NAME, SPLIT_GUARD)
    m = ilu.module_from_spec(spec)
    sys.modules[SPLIT_GUARD_NAME] = m
    try:
        spec.loader.exec_module(m)
    except BaseException:
        sys.modules.pop(SPLIT_GUARD_NAME, None)
        raise
    return m


def start_person(person=None):
    """(person_id, seed, k, sha256) of the start person: the given candidate (a screening render of an S2
    candidate), else the pinned START_PERSON; R3aFaceError when neither is set or the tuple is malformed. The tuple is
    bound to its id (review M2, PoolSampler.draw does not read the id): k is the id's number, the seed is its
    split seed (split_guard.check_seed), and the id lies in an r3a_trn block of the ledger (split_guard.block_of)."""
    sp = START_PERSON if person is None else person
    if sp is None:
        raise R3aFaceError('no start person is pinned (S2: START_PERSON is set after the start read passes)')
    if not (isinstance(sp, (tuple, list)) and len(sp) == 4 and isinstance(sp[0], str) and
            all(isinstance(x, int) and not isinstance(x, bool) for x in sp[1:3]) and isinstance(sp[3], str) and
            re.fullmatch(r'[0-9a-f]{64}', sp[3])):
        raise R3aFaceError('a start person is (person_id, seed, k, state sha256)')
    pid, seed, k = sp[0], sp[1], sp[2]
    SG = _split_guard()
    try:
        num = SG.parse_id(pid)[1]
        if k != num:
            raise R3aFaceError(f'{pid[:24]}: the start person\'s k {k} is not its id\'s number {num}')
        SG.check_seed(pid, seed)
        blk = SG.block_of(pid)
    except SG.SplitGuardError as e:
        raise R3aFaceError(f'{pid[:24]}: not a start person ({str(e)[:160]})') from None
    if not isinstance(blk, dict) or blk.get('kind') != 'r3a_trn':
        raise R3aFaceError(f'{pid[:24]}: the start person is an r3a_trn person (its block is '
                           f'{(blk or {}).get("block")}, kind {(blk or {}).get("kind")})')
    return tuple(sp)


def start_state(sampler, person=None):
    """The start slot's state, recomputed from the pinned inputs: pool_mean_state(sampler) while no start person is
    pinned or given; else start_of(the person redrawn at its (seed, k) by a v2 sampler with the mesh guard (a draw's
    guard decides its attempts: a sampler without one is rebuilt with SharedMeshGuard), refused unless the redraw has
    the person's sha256."""
    if person is None and START_PERSON is None:
        doc = pool_doc_of(START_POOL)                # R3b: the mean of every free preset, whatever pool people use
        if sampler.pool_doc is None or pool_sha256(sampler.pool_doc) != pool_sha256(doc):
            sampler = PoolSampler(sampler.inputs, sampler.guard, pool_doc=doc)
        return pool_mean_state(sampler)
    if person is None and sampler.pool_doc is not None and pool_sha256(sampler.pool_doc) != POOL_V2_SHA:
        sampler = PoolSampler(sampler.inputs, sampler.guard, pool_doc=pinned_pool_doc())   # R3b: the pinned start
        #                                              person is R3a's, of the pinned pool, whatever pool people use
    pid, seed, k, sha = start_person(person)
    if sampler.pool_doc is None:
        raise R3aFaceError('the start person is redrawn by a v2 sampler (r3a_pool_v2)')
    if sampler.guard is None:
        sampler = PoolSampler(sampler.inputs, SharedMeshGuard(sampler.inputs), pool_doc=sampler.pool_doc)
    st = sampler.draw(pid, seed, k)[0]
    if state_sha256(st) != sha:
        raise R3aFaceError(f'{pid[:24]}: the redrawn person is {state_sha256(st)[:16]}, not the start person\'s '
                           f'{sha[:16]}')
    return start_of(st)


def admit_start(state, inputs, pool_doc=None, person=None):
    """Admission of a start-person state (START_LEVEL) for the start person (the given candidate, else
    START_PERSON): recomputed in process (start_state: the person redrawn under the pool with the mesh guard, at its
    sha256) and compared by canonical bytes, never taken from the state's own claims; then its person state
    (person_of) passes admit_person. Returns admit_person's (T_place, placement, offset)."""
    tag = f'r3a/{POOL_MEAN_FACE}'
    no_labels(state, tag)
    if person is None:
        pool_doc = pinned_pool_doc()                 # R3b: the pinned start person is of the pinned pool
    want = start_state(PoolSampler(inputs, SharedMeshGuard(inputs), pool_doc=pool_doc), start_person(person))
    if canonical_bytes(want) != canonical_bytes(state):
        raise R3aFaceError(f'{tag}: the start state is not start_of the start person ({want["source"]["person_id"]})')
    return admit_person(person_of(state), inputs, pool_doc)


def admit_start_slot(state, inputs, pool_doc=None, person=None):
    """The start slot's admission: admit_start for a start-person state (START_LEVEL), else admit_pool_mean. Once
    START_PERSON is pinned (review S3) the slot holds that person only: any other state is refused."""
    if isinstance(state, dict) and state.get('level') == START_LEVEL:
        return admit_start(state, inputs, pool_doc, person)
    if START_PERSON is not None:
        raise R3aFaceError(f'r3a/{POOL_MEAN_FACE}: the start slot holds the pinned start person (START_PERSON): a '
                           f'state of level {str(state.get("level") if isinstance(state, dict) else None)[:24]} is '
                           f'refused')
    return admit_pool_mean(state, inputs, pool_doc_of(START_POOL) if person is None else pool_doc)


def preset_state(sampler, face_id):
    """A preset screening face (option P): face_id r3a_preset_pNN (preset_ids: the NN-th sorted free preset),
    every group and patch 19 at that one preset (weight 1.0), T_place 0, offset 0, rule r3a_single_free_preset_v1. No
    label is read: the preset is named by its key in the pinned presets file, as the pool names it."""
    IS, V2 = sampler.IS, sampler.V2
    key = dict(preset_ids(sampler.inputs)).get(face_id)
    if key is None:
        raise R3aFaceError(f'{str(face_id)[:40]}: not a preset screening face (r3a_preset_p00 .. p27)')
    base = {'presets': [key], 'weights': [1.0], 'pool': list(sampler.inputs.free)}
    with V2.v1_arithmetic():                  # no v1 draw guard: its near_preset rule refuses a preset by design
        v, used = sampler.build(base, None, None, 0.0)
        near = IS.nearest_preset(v, sampler.presets, sampler.scale)
    if short(near[1]) != short(key) or near[0] != 0.0:
        raise R3aFaceError(f'{face_id}: the built face is not its preset')
    zero = {V2.gkey(g): [0.0, 0.0, 0.0] for g in sampler.groups}
    st = {'id': face_id, 'version': sampler.V21.VERSION, 'draw_version': PRESET_RULE, 'level': 'preset',
          'rule': PRESET_RULE, 'preset': short(key),
          'patch_weights': {g: {short(p): x for p, x in sorted(wd.items())} for g, wd in used.items()},
          'placement': {'rule': V2.RULE, 'placement_weights': {short(key): 1.0},
                        'table_sha256': sampler.table.get('sha256'), 'delta_cm': dict(zero), 'groups_placed': [],
                        'max_abs_delta_mm': 0.0},
          'offset': {'rule': PRESET_RULE, 's': sampler.s, 'offset_cm': dict(zero), 'max_abs_offset_mm': 0.0,
                     'basis_sha256': sampler.basis['sha256'], 'basis_presets': sampler.basis['presets']},
          'nearest_preset': short(near[1]), 'nearest_preset_in_preset_distances': near[0],
          'n_patches': len(sampler.blocks), 'n_entries': len(v), 'coeffs': v}
    no_labels(st, face_id)
    return st


def admit_preset(state, inputs):
    """Admission of a stored preset screening face: (T_place 0, placement, offset 0) or R3aFaceError. Its id names one
    of the 28 free presets, its 'preset' is that preset, and every group is that preset alone at weight 1.0."""
    AS, IS, V2, V21 = wp4()
    fid = state.get('id')
    tag = f'r3a/{str(fid)[:24]}'
    no_labels(state, tag)
    key = dict(preset_ids(inputs)).get(fid) if isinstance(fid, str) else None
    if key is None or state.get('version') != V21.VERSION or state.get('draw_version') != PRESET_RULE or \
            state.get('rule') != PRESET_RULE or state.get('level') != 'preset' or state.get('preset') != short(key):
        raise R3aFaceError(f'{tag}: not a preset screening state')
    if 'pool' in state:
        raise R3aFaceError(f'{tag}: a preset screening state names no pool')
    _zero_face_checks(state, inputs, {short(key): 1.0}, PRESET_RULE, tag, 'that one preset at weight 1.0',
                      'the preset')
    return _zero_face(inputs)


def _zero_face(inputs):
    """(T_place 0, placement, offset 0) as facelib.LoadedFace takes them."""
    FL = facelib()
    import numpy as np
    T = np.zeros((FL.N_PATCHES, 3), np.float64)
    placement = {'groups_placed': [], 'delta_cm': {}, 'table_sha256': inputs.table['sha256']}
    offset = {'offset_cm': {x: [0.0, 0.0, 0.0] for x in inputs.basis['groups']}, 's': inputs.s, 'attempt': None,
              'basis_sha256': inputs.basis['sha256']}
    return T, placement, offset


def loaded_face(state, sha, inputs, pool_doc=None, start=None):
    """facelib.LoadedFace of an admitted R3a state (person, pooled mean, start person or a preset screening face):
    ref {library 'identity_v21', id, sha256}. pool_doc: the v2 pool document a v2 person or pooled mean is admitted
    against; start: an S2 candidate start person (admit_start), else the pinned START_PERSON."""
    FL = facelib()
    fid = state.get('id')
    if fid == POOL_MEAN_FACE:
        T, placement, offset = admit_start_slot(state, inputs, pool_doc, start)
    elif isinstance(fid, str) and fid.startswith(PRESET_FACE_PREFIX):
        T, placement, offset = admit_preset(state, inputs)
    elif state.get('level') == VARIED_LEVEL:
        T, placement, offset = admit_varied(state, inputs, pool_doc)
    else:
        T, placement, offset = admit_person(state, inputs, pool_doc)
    ref = {'library': LIBRARY_NAME, 'id': fid, 'sha256': sha}
    return FL.LoadedFace(ref, state, M.library(), (), None, T, placement, LIBRARY_NAME, offset)


def read_state(path, sha256):
    """(state, sha256) of a stored R3a state file whose bytes must have the given sha256 and be canonical."""
    with open(path, 'rb') as f:
        raw = f.read()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != sha256:
        raise R3aFaceError(f'{os.path.basename(path)}: sha256 {sha[:16]} is not the pinned {str(sha256)[:16]}')
    state = json.loads(raw)
    if not isinstance(state, dict) or canonical_bytes(state) != raw:
        raise R3aFaceError(f'{os.path.basename(path)}: not a canonical state file')
    return state, sha


# --------------------------------------------------------------------------------------------- the authority
_CLS = {}


def authority_class():
    """R3aFaceAuthority, a subclass of scene_server/backend.FaceAuthority (import backend first: the scene process)."""
    if 'cls' in _CLS:
        return _CLS['cls']
    B = sys.modules.get('backend')
    if B is None:
        import backend as B                   # noqa: F811  (the scene process: scene_server on sys.path)
    FL = B.FL

    class R3aFaceAuthority(B.FaceAuthority):
        """FaceAuthority with load and face_of for R3a faces (module docstring)."""

        # Coordinator ruling (a), 16 Nov: no document start here, so backend.self_test (P13's batch-1 fix) runs
        # start_problems() instead of its start-pool block; until that lands its start block reports the refusal.
        document_starts = False

        def __init__(self, faces, gates=None, screening=False, r3a_pool=None, r3a_start_person=None, **kw):
            bad = sorted(set(kw) & set(REFUSED_AUTHORITY_ARGS))
            if bad:                                  # part-2 review MUST 2: no v1 starts, no mix modes, no other roots
                raise R3aFaceError(f'an R3a face authority takes none of {", ".join(bad)}')
            super().__init__(**kw)
            if gates is None and screening is not True:
                raise R3aFaceError('an R3a face authority without the gate serves screening renders only '
                                   '(screening=True)')
            if gates is not None and (not isinstance(gates, dict) or set(gates) - set(GATE.KINDS)
                                      or not all(isinstance(g, GATE.Gate) for g in gates.values())):
                raise R3aFaceError('gates is {kind: r3a_gate.Gate} for kinds person and pool_mean')
            if gates is not None and r3a_pool is not None:   # review S1: a gated authority takes the pinned pool only
                raise R3aFaceError('a gated R3a face authority takes no r3a_pool: its v2 pool is the pinned one')
            if r3a_start_person is not None:                 # S2: a candidate's start read, screening only
                if gates is not None:
                    raise R3aFaceError('a gated R3a face authority takes no r3a_start_person: its start is the '
                                       'pinned START_PERSON')
                if r3a_pool is not None:
                    raise R3aFaceError('an S2 start candidate is drawn under the pinned pool: no r3a_pool with it')
                r3a_start_person = start_person(r3a_start_person)
            self.r3a_faces = {}
            for fid, ent in dict(faces).items():
                if not isinstance(ent, dict) or not {'path', 'sha256'} <= set(ent):
                    raise R3aFaceError(f'{str(fid)[:24]}: a registry entry is {{path, sha256, block, recipe_sha256}}')
                self.r3a_faces[fid] = dict(ent)
            self.r3a_gates, self.r3a_screening = gates, gates is None
            self._r3a_loaded = {}
            self._r3a_inputs = None
            # r3a_pool: the v2 pool document its v2 people and v2 pooled mean are admitted against (18 Nov fix);
            # None: the pinned one once r3a_markers.SAMPLER names r3a_pool_v2 (admit_person and admit_pool_mean)
            self.r3a_pool = None if r3a_pool is None else json.loads(canonical_bytes(r3a_pool))
            self.r3a_start_person = r3a_start_person
            self._r3a_start_sha = None

        def r3a_inputs(self):
            if self._r3a_inputs is None:
                self._r3a_inputs = Inputs(self.libs)
            return self._r3a_inputs

        def start_problems(self):
            """The start an R3a episode uses, checked for backend.self_test: [] or problem texts. The
            registry holds the pooled mean at T-START's pinned sha256 (68d772d3...), and its file, read again now
            (never the cache), still has those bytes and passes admit_pool_mean (and the gate's PASS row when the
            authority is gated). Opens the registered pooled-mean file only.

            S1 screening (the coordinator's ruling of 18 Nov, the S1 enabler): a SCREENING authority built with
            r3a_pool takes as its start the pooled mean of that pool instead, at the sha256 of pool_mean_state over
            the pool recomputed here (screening_start_sha256; the registered state's own claims are not trusted),
            admitted against the pool. A gated authority never has r3a_pool (refused in __init__), so its start
            stays T-START's.

            S2 (amendment 2026-11-18c): a SCREENING authority built with r3a_start_person (a candidate) takes as its
            start start_of that person, at the sha256 of start_state recomputed here (the person redrawn with the
            mesh guard, at its pinned sha256), admitted by admit_start for that candidate. A gated authority's
            start is T-START's, a start person once START_PERSON is pinned (admit_start)."""
            ent = self.r3a_faces.get(POOL_MEAN_FACE)
            if ent is None:
                return [f'face start: the R3a registry has no {POOL_MEAN_FACE}']
            screening = self.r3a_screening is True and self.r3a_gates is None
            if screening and self.r3a_start_person is not None:
                try:
                    want = self.screening_start_sha256()
                except (R3aFaceError, OSError, ValueError, KeyError, TypeError) as e:
                    return [f'face start: the start candidate cannot be recomputed: {str(e)[:200]}']
                if ent.get('sha256') != want:
                    return [f'face start: the registered start is {str(ent.get("sha256"))[:16]}, not the start '
                            f'candidate\'s {want[:16]} (S2 screening)']
            elif screening and self.r3a_pool is not None:
                try:
                    want = self.screening_start_sha256()
                except (R3aFaceError, OSError, ValueError, KeyError, TypeError) as e:
                    return [f'face start: the given pool\'s pooled mean cannot be recomputed: {str(e)[:200]}']
                if ent.get('sha256') != want:
                    return [f'face start: the registered pooled mean is {str(ent.get("sha256"))[:16]}, not the given '
                            f'pool\'s pooled mean {want[:16]} (S1 screening)']
            elif ent.get('sha256') != T_START_POOL_SHA:
                return [f'face start: the registered pooled mean is {str(ent.get("sha256"))[:16]}, not T-START\'s '
                        f'{T_START_POOL_SHA[:16]}']
            try:
                self._r3a_read(POOL_MEAN_FACE, ent)
            except FL.FaceLibraryError as e:
                return [f'face start: {str(e)[:200]}']
            return []

        def screening_start_sha256(self):
            """The state sha256 of this screening authority's start, recomputed from the pinned inputs (cached): the
            pooled mean of its r3a_pool (pool_mean_state over a PoolSampler with that pool document), or for an S2
            candidate start_state (the person redrawn under the pinned pool with the mesh guard)."""
            if self._r3a_start_sha is None:
                inp = self.r3a_inputs()
                if self.r3a_start_person is not None:
                    st = start_state(PoolSampler(inp, SharedMeshGuard(inp)), self.r3a_start_person)
                else:
                    st = pool_mean_state(PoolSampler(inp, None, pool_doc=self.r3a_pool))
                self._r3a_start_sha = state_sha256(st)
            return self._r3a_start_sha

        def _r3a(self, fid, sha256=None):
            ent = self.r3a_faces[fid]
            if sha256 is not None and sha256 != ent['sha256']:
                raise FL.FaceLibraryError(f'r3a/{fid}: the record names sha256 {str(sha256)[:16]}, not the '
                                          f'registered {ent["sha256"][:16]}')
            lf = self._r3a_loaded.get(fid)
            if lf is None:
                lf = self._r3a_read(fid, ent)
                self._r3a_loaded[fid] = lf
            return lf

        def _r3a_read(self, fid, ent):
            """The LoadedFace of a registry entry, read and admitted now (FaceLibraryError otherwise)."""
            try:
                state, sha = read_state(ent['path'], ent['sha256'])
                if state.get('id') != fid:
                    raise R3aFaceError(f'r3a/{fid}: the state names another id')
                if PRESET_FACE_RE.fullmatch(str(fid)) and self.r3a_gates is not None:
                    raise R3aFaceError(f'r3a/{fid}: a preset screening face is served for screening renders only')
                if self.r3a_gates is not None:
                    kind = GATE.POOL_MEAN if fid == POOL_MEAN_FACE else GATE.PERSON
                    subj = {'face_sha256': sha, 'recipe_sha256': ent.get('recipe_sha256'), 'image_sha256': []}
                    if kind == GATE.PERSON:
                        subj.update(person_id=fid, block=ent.get('block'))
                    gate = self.r3a_gates.get(kind)
                    if gate is None:
                        raise GATE.GateRefused(f'{fid}: no {kind} table for this authority')
                    gate.check(kind, subj)
                lf = loaded_face(state, sha, self.r3a_inputs(), self.r3a_pool, self.r3a_start_person)
            except (R3aFaceError, GATE.GateRefused, OSError, ValueError, KeyError, TypeError, AttributeError,
                    IndexError) as e:            # a malformed state too: never escapes as itself
                raise FL.FaceLibraryError(f'r3a/{fid}: {type(e).__name__}: {e}') from None
            return lf

        # Part-2 review MUST 2: nothing outside the registry, and no document start. FaceAuthority's load and face_of
        # (identity_v1, the PR states, labelled identity_v21 library states by name) and its starts (start_mean:
        # pool_cache; start_pool, start_ref, start_state: the start pool) are never reached from here.
        def load(self, library, face_id, replay=False, sha256=None):
            if not isinstance(face_id, str) or face_id not in self.r3a_faces:
                raise FL.FaceLibraryError(f'{str(face_id)[:40]}: not an R3a face (an R3a authority serves its own '
                                          f'registry only)')
            if library != LIBRARY_NAME:
                raise FL.FaceLibraryError(f'r3a/{face_id}: an R3a face is in library {LIBRARY_NAME}')
            if replay and sha256 is None:
                raise FL.FaceLibraryError(f'r3a/{face_id}: a replay names the record\'s state sha256')
            lf = self._r3a(face_id, sha256)
            self._check_blocks(lf)
            return lf

        def face_of(self, ref):
            if not isinstance(ref, dict) or ref.get('id') not in self.r3a_faces:
                raise FL.FaceLibraryError(f'{str(ref)[:60]}: not an R3a face (an R3a authority serves its own '
                                          f'registry only)')
            if set(ref) != {'library', 'id', 'sha256'} or ref['library'] != LIBRARY_NAME:
                raise FL.FaceLibraryError(f'a loaded face is named {{library, id, sha256}}, not {str(ref)[:60]}')
            return self._r3a(ref['id'], ref['sha256'])

        def base_of(self, fs):
            if fs.get('start') is not None:
                raise FL.FaceLibraryError(NO_START_TEXT)
            return super().base_of(fs)

        def start_mean(self, *a, **k):
            raise FL.FaceLibraryError(NO_START_TEXT)

        def start_pool(self, *a, **k):
            raise FL.FaceLibraryError(NO_START_TEXT)

        def start_ref(self, *a, **k):
            raise FL.FaceLibraryError(NO_START_TEXT)

        def start_state(self, *a, **k):
            raise FL.FaceLibraryError(NO_START_TEXT)

        # R1-LF (main b01f414): edits of the faces it serves go through the shared label-free guard, the server's
        # own rule (backend.FaceAuthority.evaluate: head geometry, T19, the base's G3 counts, unplaced(), check()).
        def guard(self):
            if self._guard is None:
                import placed_guard as PG
                inp = self.r3a_inputs()
                self._guard = PG.label_free_guard(self.libs.root('identity_v1'), inp.presets, inp.table)
            return self._guard

        def unplaced_guard(self, coeffs):
            return self.guard().unplaced(coeffs)

    _CLS['cls'] = R3aFaceAuthority
    return R3aFaceAuthority
