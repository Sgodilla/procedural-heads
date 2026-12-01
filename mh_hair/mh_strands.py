"""Strand objects for the MetaHuman head: Blender hair Curves with H1's hair material. chargen mh_hair, 2026-11-10.

The shading is H1's, unchanged (h1/groom.py: Chiang Principled Hair, melanin from the per-curve concentration attribute
h1_c, colour map note_v4, per-strand log-normal pigment, root-to-tip gradient), so brows, baby hairs and scalp hair on a
MetaHuman head get the same fibre physics as the H1 grooms. This file only adds what the MetaHuman renders need:
objects linked into a given scene, variable point counts, and positions updated in place for a new expression.
"""
import os
import sys

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (os.path.join(ROOT, 'h1'), os.path.join(ROOT, 'harness'), os.path.join(ROOT, 'hair'), os.path.join(ROOT, 'h1c')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import groom  # noqa: E402  (h1/groom.py: strand_pigment, strand_radius, hair_material_h1, colour_map)

PREFIX = 'MHHair'            # every object made here starts with this


def remove(name):
    o = bpy.data.objects.get(name)
    if o is None:
        return False
    data = o.data
    bpy.data.objects.remove(o)
    try:
        bpy.data.hair_curves.remove(data)
    except Exception:  # noqa: BLE001
        pass
    return True


def make_curves(name, P=None, radius=None, c=None, counts=None, flat=None, scene=None, extra=None):
    """A hair Curves object. Either P (S, K, 3) with radius (S, K), or flat = (points (N, 3), radius (N,)) with
    counts (S,). c (S,) = per-curve pigment concentration (attribute h1_c). Linked into `scene` (default: the
    context scene)."""
    remove(name)
    cv = bpy.data.hair_curves.new(name)
    if flat is None:
        S, K, _ = P.shape
        cv.add_curves([int(K)] * int(S))
        pts = np.ascontiguousarray(P, np.float32).reshape(-1, 3)
        rad = np.ascontiguousarray(radius, np.float32).ravel()
    else:
        pts, rad = flat
        cv.add_curves([int(x) for x in counts])
        pts = np.ascontiguousarray(pts, np.float32)
        rad = np.ascontiguousarray(rad, np.float32).ravel()
    cv.position_data.foreach_set('vector', pts.ravel())
    ra = cv.attributes.get('radius') or cv.attributes.new('radius', 'FLOAT', 'POINT')
    ra.data.foreach_set('value', rad)
    if c is not None:
        at = cv.attributes.get('h1_c') or cv.attributes.new('h1_c', 'FLOAT', 'CURVE')
        at.data.foreach_set('value', np.ascontiguousarray(c, np.float32))
    for nm, v in (extra or {}).items():
        at = cv.attributes.get(nm) or cv.attributes.new(nm, 'FLOAT', 'CURVE')
        at.data.foreach_set('value', np.ascontiguousarray(v, np.float32))
    obj = bpy.data.objects.new(name, cv)
    (scene or bpy.context.scene).collection.objects.link(obj)
    obj['mh_hair'] = True
    return obj


def set_positions(obj, P):
    """Overwrite the curve points (same counts) and tell the depsgraph."""
    cv = obj.data
    pts = np.ascontiguousarray(P, np.float32).reshape(-1, 3)
    if len(pts) != len(cv.points):
        raise ValueError(f'{obj.name}: {len(pts)} points given, the object has {len(cv.points)}')
    cv.position_data.foreach_set('vector', pts.ravel())
    cv.update_tag()
    obj.update_tag()


def hair_material(obj, colour, name, seed=0, n=None, conc_mul=1.0):
    """H1's material on a curves object, with its per-strand pigment written to h1_c. colour = h1/groom.py's colour
    block ({'melanin', 'redness', 'colour_map', 'roughness', ...}). Returns the pigment record."""
    n = n if n is not None else len(obj.data.curves)
    pig = groom.strand_pigment(n, colour, seed)
    cc = np.minimum(pig['c'] * float(conc_mul), groom.C_MAX)
    at = obj.data.attributes.get('h1_c') or obj.data.attributes.new('h1_c', 'FLOAT', 'CURVE')
    at.data.foreach_set('value', np.ascontiguousarray(cc, np.float32))
    groom.hair_material_h1(obj, colour, name, pig['redness'])
    return pig['record']


def fibre_rgb(colour):
    """A flat colour for things tinted toward the hair (scalp under the hair): H1's formula (hair/render_p1.py) at
    the mapped median concentration."""
    import math
    cc = dict(groom.DEFAULTS['colour'], **(colour or {}))
    c, _red, _rec = groom.colour_map(cc)
    v = math.exp(-float(c))
    return [0.08 + 0.6 * v, 0.06 + 0.5 * v, 0.05 + 0.35 * v]
