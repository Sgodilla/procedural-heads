"""R1's static half: the code hairlib copies from the generator ("moved") is byte-equal with the legacy source.
chargen P16 (PREREG draft 2 section 1.1; the 16:15 ruling that copies mh_topology).

  python3 -I scene_server/hairlib/tests/moved_sources.py        exit 0 = every moved segment equal, 1 = not

MOVED lists, per hairlib module, the legacy file and the top-level names copied from it. A segment is the exact source
lines of one top-level def, class or assignment (ast lineno .. end_lineno). RENAMES lists the only edits: identifiers
renamed because two legacy modules use one name inside bwrite.py (applied, by whole word, to the legacy text before
the comparison). The runtime half of R1 (equal outputs on the same inputs) needs the older character generator and is
not in this repository.
"""
import ast
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(PKG))

SCALP_RENAMES = {'ATTR': 'SCALP_ATTR', 'TAG': 'SCALP_TAG', 'SOCKETS': 'SCALP_SOCKETS', 'set_weights': 'scalp_set_weights',
                 'remove': 'scalp_remove', 'tint_rgb': 'scalp_tint_rgb', 'apply': 'scalp_apply'}

MOVED = [
    ('topology.py', 'mh_hair/mh_topology.py', None, {}),                                  # the whole file
    ('place.py', 'mh_hair2/mh_store.py', ['FORMAT', 'GROUPS', 'BUILD_SCALP', 'HEAD_DEFAULTS', 'PLACE_DEFAULTS', '_pool_map',
                                          'smoothstep', 'starts_of', 'surf', 'load', 'make_group', 'tri_index', 'with_tix',
                                          'Field', 'field_on_strands', 'place_points', 'subset', '_noise'], {}),
    ('place.py', 'h1/hairfit.py', ['smoothstep'], {'smoothstep': 'hf_smoothstep'}),
    ('place.py', 'h1/groom.py', ['strand_radius'], {}),
    ('tint.py', 'mh_hair2/mh_store.py', ['tint_weights'], {}),
    ('pigment.py', 'h1/groom.py', ['DEFAULTS', 'C_MAX', 'conc', 'EU_RATIO', 'PHEO_RATIO', 'colour_map', 'strand_pigment',
                                   'hair_model'], {}),
    ('pigment.py', 'mh_hair/mh_strands.py', ['fibre_rgb'], {}),
    ('bwrite.py', 'mh_hair/mh_strands.py', ['PREFIX', 'remove', 'make_curves', 'set_positions'], {}),
    ('bwrite.py', 'h1/groom.py', ['_sock', 'hair_material_h1'], {}),
    ('bwrite.py', 'mh_hair/mh_scalp.py', ['ATTR', 'TAG', 'SOCKETS', 'set_weights', 'remove', 'tint_rgb', 'apply'],
     SCALP_RENAMES),
    ('bwrite.py', 'mh_hair/mh_groom.py', ['OBJ'], {}),
    ('bwrite.py', 'mh_hair2/mh_run.py', ['OBJ_OF', 'SEED_OF', 'write_hair', 'scalp_mottle'], {}),
]


def _names(node):
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, ast.Assign):
        out = []
        for t in node.targets:
            out += [e.id for e in (t.elts if isinstance(t, ast.Tuple) else [t]) if isinstance(e, ast.Name)]
        return out
    return []


def segments(path, renames=None):
    """{name: exact source text} of every top-level def, class and assignment of a file (decorators included)."""
    src = open(path, encoding='utf-8').read()
    lines = src.splitlines(keepends=True)
    out = {}
    for node in ast.parse(src).body:
        first = min([node.lineno] + [d.lineno for d in getattr(node, 'decorator_list', [])])
        text = ''.join(lines[first - 1:node.end_lineno])
        for nm in _names(node):
            out[nm] = text
    if renames:
        out = {renames.get(k, k): rename(v, renames) for k, v in out.items()}
    return out


def rename(text, renames):
    for a, b in renames.items():
        text = re.sub(r'(?<![\w.])' + re.escape(a) + r'\b', b, text)
    return text


def check():
    fails = []
    for mod, legacy, names, ren in MOVED:
        new_path, old_path = os.path.join(PKG, mod), os.path.join(ROOT, legacy)
        if names is None:
            ok = open(new_path, 'rb').read() == open(old_path, 'rb').read()
            print(('PASS ' if ok else 'FAIL ') + f'R1-static {mod} == {legacy} (whole file, bytes)')
            fails += [] if ok else [mod]
            continue
        new, old = segments(new_path), segments(old_path, ren)
        for nm in names:
            key = ren.get(nm, nm)
            ok = key in new and key in old and new[key] == old[key]
            print(('PASS ' if ok else 'FAIL ') + f'R1-static {mod}:{key} == {legacy}:{nm}' + (f' (renamed)' if key != nm else ''))
            if not ok:
                fails.append(f'{mod}:{key}')
    print(f'{len(fails)} failed' if fails else 'all passed')
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(check())
