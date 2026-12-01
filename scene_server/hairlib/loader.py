"""The one loader of hairlib (PREREG P16 section 1.1.2; final-check finding 6). chargen P16. Standard library only.

The generator (mh_character/mhc_tools.py, under 'stable_v1' only), the P16 drivers and the scene server load
hairlib only through load(), so the package has one module identity, 'scene_server.hairlib', and one set of
module-level state. Callers run this file by its path, never through sys.path (ROOT never goes on sys.path: its
mh_beard/ and mh_makeup/ folders would shadow modules of the same names):

    spec = importlib.util.spec_from_file_location('scene_server_hairlib_loader', <scene_server>/hairlib/loader.py)
    ld = importlib.util.module_from_spec(spec); spec.loader.exec_module(ld)
    hairlib = ld.load()

load() registers a 'scene_server' module whose __path__ is this scene_server folder (or checks that the one already
registered points there), then loads hairlib/__init__.py under the name scene_server.hairlib. It refuses when hairlib's
files are already loaded under another name (a flat 'hairlib', say), and when 'scene_server' or 'scene_server.hairlib'
points elsewhere.
"""
import importlib.util
import os
import sys
import types

NAME = 'scene_server.hairlib'
HERE = os.path.dirname(os.path.realpath(__file__))
SS = os.path.dirname(HERE)


def _file(mod):
    f = getattr(mod, '__file__', None)
    return os.path.realpath(f) if isinstance(f, str) else None


def load():
    """sys.modules['scene_server.hairlib'], loaded on the first call (module text)."""
    m = sys.modules.get(NAME)
    if m is not None:
        if _file(m) != os.path.join(HERE, '__init__.py'):
            raise ImportError(f'{NAME} is already loaded from {_file(m)}, not from {HERE}')
        return m
    for k, mod in list(sys.modules.items()):
        f = _file(mod)
        if f and os.path.dirname(f) == HERE and not (k == NAME or k.startswith(NAME + '.')) \
                and k != 'scene_server_hairlib_loader':          # the library's files (tests/ is not the library)
            raise ImportError(f'hairlib file {f} is loaded under another name, {k!r}: one module identity only')
    pkg = sys.modules.get('scene_server')
    if pkg is None:
        pkg = types.ModuleType('scene_server')
        pkg.__path__ = [SS]
        sys.modules['scene_server'] = pkg
    elif [os.path.realpath(p) for p in getattr(pkg, '__path__', [])][:1] != [SS]:
        raise ImportError(f"'scene_server' is registered with __path__ {getattr(pkg, '__path__', None)}, not [{SS}]")
    spec = importlib.util.spec_from_file_location(NAME, os.path.join(HERE, '__init__.py'), submodule_search_locations=[HERE])
    m = importlib.util.module_from_spec(spec)
    sys.modules[NAME] = m
    try:
        spec.loader.exec_module(m)
    except BaseException:
        sys.modules.pop(NAME, None)
        raise
    return m
