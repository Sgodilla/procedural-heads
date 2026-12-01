"""R3a light words (P26b, 17 Nov 2026; option (a) as ruled, placed here by the coordinator's ruling 1 of 17 Nov: the
19 files the draw pins, runner/r3a_target.py among them, are frozen through the R3a dataset run).

release_bundle(rec, refs, gate, ledger, block_dir) is r3a_target.release_target(...) (unchanged: every check is its)
plus 'light': the target's env class in prim/env.find_norm's form, the words a full task's text names as
"(<light> light)" and oracle_r2.light_query reads back as the oracle's find('hdri') query. Never an HDRI id:

  an HDRI target ('hdri'): the class of its HDRI's row in the pinned P3 manifest (prim/env.HDRI_MANIFEST_SHA256),
      which must equal the record's own env class (in find_norm's form); an id that is no manifest row refuses;
  a light-rig target ('rig'): the record's env class;
  the words are lower-case words with single spaces (families_r3a.LIGHT_RE's form), and no manifest id, in
  find_norm's form, equals them or appears in them.

R2g-a calls release_bundle where it called release_target (the coordinator's ruling 1). Nothing here opens a label,
an image or a face state; it reads the target record and the manifest.
"""
import importlib
import importlib.util
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ENV_PATH = os.path.join(ROOT, 'scene_server', 'prim', 'env.py')
MANIFEST_PATH = os.path.join(ROOT, 'scene_server', 'prim', 'hdri_manifest.py')
WORDS_RE = re.compile(r'[a-z0-9]+(?: [a-z0-9]+){0,5}')       # families_r3a.LIGHT_RE (a test checks it)
SOURCES = ('hdri', 'rig')
_MODS = {}


class LightError(ValueError):
    """The record's light words cannot be given (no manifest row, a class that disagrees, an id in the words)."""


def _load(name, path):
    if name not in _MODS:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _MODS[name] = mod
    return _MODS[name]


def env_mod():
    return _load('r3a_light_prim_env', ENV_PATH)


def manifest(folder=None):
    """The pinned P3 manifest (prim/env's folder and pin; hdri_manifest.load checks the sha256)."""
    PE, HM = env_mod(), _load('r3a_light_hdri_manifest', MANIFEST_PATH)
    folder = PE.HDRI_MANIFEST_DIR if folder is None else folder
    return HM.load(os.path.join(folder, PE.HDRI_MANIFEST_NAME), PE.HDRI_MANIFEST_SHA256)


def light_of(rec, mfst):
    """The light words of a target record (the module docstring's rule). mfst: the pinned P3 Manifest."""
    find_norm = env_mod().find_norm
    env = rec.get('env') if isinstance(rec, dict) else None
    if not (isinstance(env, dict) and env.get('source') in SOURCES and isinstance(env.get('class'), str)):
        raise LightError(f'a target env is {{source in {SOURCES}, class}}')
    own = find_norm(env['class'])
    if env['source'] == 'hdri':
        hid = (env.get('record') or {}).get('hdri_id') if isinstance(env.get('record'), dict) else None
        row = mfst.row(hid)
        if row is None:
            raise LightError('the target\'s HDRI is no row of the pinned P3 manifest')
        words = find_norm(row['class'])
        if words != own:
            raise LightError('the manifest class of the target\'s HDRI is not the record\'s env class')
    else:
        words = own
    if not WORDS_RE.fullmatch(words):
        raise LightError('the light words are not lower-case words with single spaces')
    for i in mfst.ids:
        n = find_norm(i)
        if n == words or n in words:
            raise LightError('the light words name an HDRI id')
    return words


def release_bundle(rec, refs, gate, ledger, block_dir, mfst=None):
    """r3a_target.release_target(rec, refs, gate, ledger, block_dir) plus 'light' (light_of on the pinned manifest)."""
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    T = importlib.import_module('runner.r3a_target')
    out = T.release_target(rec, refs, gate, ledger, block_dir)
    out['light'] = light_of(rec, manifest() if mfst is None else mfst)
    return out
