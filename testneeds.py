"""Skips for tests that need an input this repository does not ship.

A test that reads a private or user-built input (MetaHuman data and the tables built from it, the measure models, a
private data file) is marked with one of these. It runs when the input is there and otherwise skips, and the skip
reason names the input and where the test looks for it. run_tests.py puts the repository root on sys.path, so a test
file imports this module as `testneeds`.

    from testneeds import needs_file, needs_dir, needs_git_object, require_file

    @needs_file('photoreal/block_ledger.json', 'the person-block ledger of the drawn people')
    def test_...(self): ...

    @needs_dir('CHARGEN_MH_LIB', '/data/chargen_data/metahuman/lib_2026-11-10/mh_lib', 'the MetaHuman library')
    class Library(unittest.TestCase): ...

    require_file('scene_server/x1_expected/p9.json', 'the expected outputs of experiment X1')   # at module level

    require_lfm3()                    # at module level, before anything loads design/primitives/r2
    @needs_lfm3()                     # a test or class that reads the LFM3 tokenizer or chat template
    @needs_modules(('jinja2', 'tokenizers'))     # a test that imports an optional package inside its body

Paths are relative to the repository root unless absolute. The checks run once, when the test file is imported.
"""
import hashlib
import importlib.util
import os
import subprocess
import unittest

ROOT = os.path.dirname(os.path.abspath(__file__))

# The LFM3-VL-2B model folder. The code finds it as design/primitives/r2/r2_inputs.model_dir() does: $CHARGEN_LFM3_MODEL,
# else ~/models/lfm3-vl-2b (run_tests.py links $CHARGEN_LFM3_MODEL there, so code that reads ~/models/lfm3-vl-2b
# directly finds it too). Most tests read only the tokenizer and the chat template; r2 refuses to load unless both
# have these md5s (r2_inputs.MODEL_MD5: LiquidAI/LFM3-VL-2B at LFM3_REVISION). The processor test of
# design/primitives/r2/sft_image_count_r3a.py also needs every file that module pins (its MODEL_PINS) and torch.
LFM3_ENV = 'CHARGEN_LFM3_MODEL'
LFM3_DEFAULT = '~/models/lfm3-vl-2b'
LFM3_REVISION = '71d8e745d97c224984e0f20412f532a5ce9dfd3e'
LFM3_MD5 = {'tokenizer.json': 'ddd43add647f637d4995924217534843',
            'chat_template.jinja': 'c04953adf0eb362de060fa5a9a82316e'}
LFM3_FILES = tuple(LFM3_MD5)
LFM3_PROCESSOR_FILES = LFM3_FILES + (
    'config.json', 'configuration_lfm3.py', 'configuration_lfm3_vl.py', 'generation_config.json',
    'image_processing_lfm3_vl.py', 'lfm3_conv.py', 'modeling_lfm3.py', 'modeling_lfm3_vl.py', 'processing_lfm3_vl.py',
    'processor_config.json', 'tokenizer_config.json', 'video_processing_lfm3_vl.py')
LFM3_HOW = f'set ${LFM3_ENV} to a copy of LiquidAI/LFM3-VL-2B at revision {LFM3_REVISION[:8]}'


def _abs(p):
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def _as_tuple(paths):
    return (paths,) if isinstance(paths, str) else tuple(paths)


def missing_files(paths):
    """The paths (relative to the repository root, or absolute) that do not exist."""
    return [p for p in _as_tuple(paths) if not os.path.exists(_abs(p))]


def file_reason(paths, what, how=None):
    """The skip reason for missing files, or None when all are present."""
    gone = missing_files(paths)
    if not gone:
        return None
    return f'needs {what}: {", ".join(gone)} is not in this repository' + (f' ({how})' if how else '')


def needs_file(paths, what, how=None):
    """Skip the test or class unless every path exists. `how` says how to get the input, when that is possible."""
    why = file_reason(paths, what, how)
    return unittest.skipIf(why is not None, why or '')


def dir_reason(env, default, what, files=()):
    """The skip reason when the folder in $env (or `default`) is missing or lacks one of `files`, else None."""
    d = os.environ.get(env) or default
    gone = [f for f in _as_tuple(files) if not os.path.exists(os.path.join(d, f))] if os.path.isdir(d) else None
    if gone == []:
        return None
    lack = f'{d} is missing' if gone is None else f'{", ".join(gone)} is missing in {d}'
    return f'needs {what}: {lack} (set ${env} to the folder)'


def needs_dir(env, default, what, files=()):
    """Skip unless the folder named by $env (else `default`) exists and holds `files` (names inside it)."""
    why = dir_reason(env, default, what, files)
    return unittest.skipIf(why is not None, why or '')


def has_git_object(obj):
    """True when the repository's git history holds obj (a commit, or 'commit:path')."""
    try:
        return subprocess.run(['git', '-C', ROOT, 'cat-file', '-e', obj], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def needs_git_object(obj, what):
    """Skip unless the git history holds obj: for tests that compare files with a commit of the private history."""
    ok = has_git_object(obj)
    return unittest.skipIf(not ok, f'needs {what}: git object {obj} is not in this repository\'s history')


def require_file(paths, what, how=None):
    """At module level: skip the whole test file unless every path exists."""
    why = file_reason(paths, what, how)
    if why:
        raise unittest.SkipTest(why)


def require_dir(env, default, what, files=()):
    """At module level: skip the whole test file unless the folder in $env (else `default`) holds `files`."""
    why = dir_reason(env, default, what, files)
    if why:
        raise unittest.SkipTest(why)


def module_reason(names, how='pip install -r requirements.txt'):
    """The skip reason when one of the Python packages `names` is not installed, else None."""
    gone = []
    for n in _as_tuple(names):
        try:
            found = importlib.util.find_spec(n) is not None
        except (ImportError, ValueError):
            found = False
        if not found:
            gone.append(n)
    if not gone:
        return None
    return f'needs the Python package{"s" if len(gone) > 1 else ""} {", ".join(gone)}, not installed ({how})'


def needs_modules(names, how='pip install -r requirements.txt'):
    """Skip the test or class unless every package in `names` is installed (for an import inside a test body)."""
    why = module_reason(names, how)
    return unittest.skipIf(why is not None, why or '')


def lfm3_dir():
    """The LFM3 model folder the code reads: $CHARGEN_LFM3_MODEL, else ~/models/lfm3-vl-2b."""
    return os.path.abspath(os.path.expanduser(os.environ.get(LFM3_ENV) or LFM3_DEFAULT))


_MD5 = {}


def _md5(path):
    st = os.stat(path)
    key = (os.path.realpath(path), st.st_size, st.st_mtime_ns)
    if key not in _MD5:
        h = hashlib.md5()
        with open(path, 'rb') as f:
            for block in iter(lambda: f.read(1 << 20), b''):
                h.update(block)
        _MD5[key] = h.hexdigest()
    return _MD5[key]


def lfm3_reason(files=LFM3_FILES):
    """The skip reason when the LFM3 folder lacks one of `files`, or holds another revision of the tokenizer or the
    chat template (the md5s r2 checks), else None."""
    d = lfm3_dir()
    what = ('the LFM3-VL-2B model folder (tokenizer and chat template; no weights)' if set(files) <= set(LFM3_FILES)
            else 'the LFM3-VL-2B model folder (tokenizer, chat template, configs and *.py code; no weights)')
    where = os.path.realpath(d) if os.environ.get(LFM3_ENV) else f'{LFM3_DEFAULT} (${LFM3_ENV} is not set)'
    gone = [f for f in files if not os.path.isfile(os.path.join(d, f))]
    if gone:
        names = ', '.join(gone[:3]) + (f' and {len(gone) - 3} more' if len(gone) > 3 else '')
        return f'needs {what}: {names} missing in {where}; {LFM3_HOW}'
    other = [f for f in files if f in LFM3_MD5 and _md5(os.path.join(d, f)) != LFM3_MD5[f]]
    if other:
        return f'needs {what}: {", ".join(other)} in {where} is from another revision (md5 differs); {LFM3_HOW}'
    return None


def needs_lfm3(files=LFM3_FILES):
    """Skip the test or class unless the LFM3 folder holds `files` (and the pinned tokenizer and chat template)."""
    why = lfm3_reason(files)
    return unittest.skipIf(why is not None, why or '')


def require_lfm3(files=LFM3_FILES):
    """At module level: skip the whole test file unless the LFM3 folder holds `files` (r2 refuses to load without
    the pinned tokenizer and chat template, so call this before anything loads design/primitives/r2)."""
    why = lfm3_reason(files)
    if why:
        raise unittest.SkipTest(why)
