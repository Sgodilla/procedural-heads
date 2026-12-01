"""R3a's R-2 markers: the constants every R3a target, face and record carries, and their check.

    library()     facelib's identity_v21 version string, read from the pinned table on first call (cached; asserted to
                  start 'identity_v21')
    RUN           'r3a'                       (meta.run; P24b's record writer sets it on its own records)
    LICENCE_TAG   'chargen R3b internal (MetaHuman EULA; DiffLocks hair, non-commercial research only)'
    SAMPLER       'r3a_pool_v2'               (meta.sampler, and draw_version in every drawn face state; the 18 Nov
                                              pin patch: the passing presets of runner/data/r3a_pool_v2.json)
    TEST          'R3a:v1'                    (the ledger test name the five R3a blocks are claimed under)
    BLOCK_KINDS   the R3a ledger kinds (kind = purpose)
    POPULATION, POOL_MEAN_POPULATION, POOL_MEAN_ID   the G14 table's names for R3a people and the pooled-mean start
    SUBMITTED_POPULATION, RUN_ID_RE, SUBMITTED_ID_RE   the G14 keep-time table's name for an R3a run's submitted
                  characters, an R3a run ID ('r3a-...'), and a submitted character's id submitted:<run>:<n>
    SCOPE_IN, SCOPE_OUT                        what an R3a target draws and what it never touches

meta() gives the marker fields of a record's meta; problems(rec) lists what a record gets wrong; check(rec) raises.

Importing this module loads no scene_server module and no numpy (the proto exporter imports it, through r3a_pins, on
every R2 export). library() loads scene_server/facelib.py by path on its first call (scene_server/ never goes on the
runner's sys.path: it holds an episode.py of its own; runner/link.py's rule) and opens no library, table or face file.
meta(), problems() and check() call it.
"""
import importlib.util
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FACELIB = os.path.join(ROOT, 'scene_server', 'facelib.py')


def _facelib():
    """The scene process's facelib if it is this tree's, else a private copy loaded by path (constants only)."""
    m = sys.modules.get('facelib')
    if m is not None and os.path.realpath(getattr(m, '__file__', '') or '') == os.path.realpath(FACELIB):
        return m
    name = 'runner_r3a_facelib'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, FACELIB)
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        try:
            spec.loader.exec_module(m)
        except BaseException:
            del sys.modules[name]
            raise
    return sys.modules[name]


class MarkerError(ValueError):
    """A record without R3a's R-2 markers."""


_LIBRARY = []


def library():
    """facelib.LIBRARIES['identity_v21']['version'] (loaded once, cached); never a literal."""
    if not _LIBRARY:
        lib = _facelib().LIBRARIES['identity_v21']['version']
        if not (isinstance(lib, str) and lib.startswith('identity_v21')):      # P24b's R-2 marker rule
            raise MarkerError(f'facelib names identity_v21 {lib!r}, which does not start with identity_v21')
        if POOL_MEAN_ID != f'r3a_pool_mean:{lib}':
            raise MarkerError(f'POOL_MEAN_ID {POOL_MEAN_ID!r} does not name the library {lib!r}')
        _LIBRARY.append(lib)
    return _LIBRARY[0]


RUN = 'r3a'
LICENCE_TAG = 'chargen R3b internal (MetaHuman EULA; DiffLocks hair, non-commercial research only)'
# R3b (the user's decision): the DiffLocks hair lane is on, so the set and anything trained on it are
# non-commercial research only. R3a's tag was 'chargen R3a internal (MetaHuman EULA, no DiffLocks)'.
SAMPLER = 'r3a_pool_v2'            # the pin patch: was 'r3a_pool_v1'
TEST = 'R3a:v1'
BLOCK_KINDS = ('r3a_trn', 'r3a_eval', 'r3a_test', 'r3a_dev')

# G14 (the adult screen's table): screen.py's R3a populations (the R3a amendment of 16 Nov 2026).
POPULATION = 'r3a'
POOL_MEAN_POPULATION = 'r3a_pool_mean'
POOL_MEAN_ID = 'r3a_pool_mean:identity_v21'      # screen.py's id form r3a_pool_mean:<library>; library() checks it
# G14 keep time (the R3a keep-time amendment, PREREG_G14_amendment_2026-11-17_R3a_keep.md; L1c): the final front render
# of each kept R3a example is read once before the example enters R3a's training data (runner/keep_time.py)
SUBMITTED_POPULATION = 'r3a_submitted'
RUN_ID_RE = re.compile(r'^r3a-[A-Za-z0-9][A-Za-z0-9._-]{0,123}$')     # keep_time.R3A_RUN_RE (at most 128 chars)
SUBMITTED_ID_RE = re.compile(r'^submitted:(r3a-[A-Za-z0-9][A-Za-z0-9._-]{0,123}):(0|[1-9][0-9]*)$')   # (run, n)

# R-2 scope: the primitive families an R3a target draws (camera is drawn as shots), and what it never touches.
SCOPE_IN = ('face', 'skin', 'eyes', 'env', 'camera')
SCOPE_OUT = ('hair', 'brows', 'lashes', 'beard', 'makeup', 'top', 'expr', 'face.mix_region', 'face.start_from',
             'eyes.set_pupil_diameter', 'eyes.set_iris_*', 'skin deep tone (T5-T6)', 'DiffLocks')

MARKER_KEYS = ('library', 'run', 'sampler')


def meta(**extra):
    """The marker fields of an R3a record's meta, with the caller's other fields (which may not override them)."""
    clash = sorted(set(extra) & set(MARKER_KEYS))
    if clash:
        raise MarkerError(f'meta fields {clash} are R-2 markers and are not set by the caller')
    return {'library': library(), 'run': RUN, 'sampler': SAMPLER, **extra}


def problems(rec):
    """What an R3a record (target or face record: {licence_tag, meta: {library, run, sampler, ...}, ...}) gets wrong
    about the R-2 markers: a list of short reasons, empty when it carries all four exactly."""
    lib, out = library(), []
    if not isinstance(rec, dict):
        return ['the record is not an object']
    if rec.get('licence_tag') != LICENCE_TAG:
        out.append(f'licence_tag is not {LICENCE_TAG!r}')
    m = rec.get('meta')
    if not isinstance(m, dict):
        return out + ['the record has no meta object']
    for k, want in (('library', lib), ('run', RUN), ('sampler', SAMPLER)):
        if m.get(k) != want:
            out.append(f'meta.{k} is not {want!r}')
    return out


def check(rec):
    """Raise MarkerError unless the record carries R3a's four markers exactly; returns the record."""
    p = problems(rec)
    if p:
        raise MarkerError('; '.join(p) + ' (R-2)')
    return rec
