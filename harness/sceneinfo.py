"""Scene introspection for the harness: snapshots and diffs, the agent-facing scene report, and the scoring gate.

The gate is the environment's check before any scoring render: everything that renders must be driven by the rig,
and no texture may be a reference photo. The agent cannot see or change how the gate decides.
"""
import os
import hashlib
import bpy

RENDERABLE = {'MESH', 'CURVES', 'CURVE', 'SURFACE', 'META', 'FONT', 'POINTCLOUD', 'VOLUME', 'GREASEPENCIL'}
NEVER_RENDERED_BY_ENV = {'CAMERA', 'LIGHT', 'LIGHT_PROBE', 'SPEAKER'}


def armature_of(o):
    """Name of the armature that drives o (Armature modifier or bone/armature parent), else None."""
    for m in o.modifiers:
        if m.type == 'ARMATURE' and m.object is not None:
            return m.object.name
    p = o.parent
    if p is not None and p.type == 'ARMATURE':
        return p.name
    if p is not None and p.type in RENDERABLE:
        return armature_of(p)
    if o.type == 'CURVES' and getattr(o.data, 'surface', None) is not None:
        return armature_of(o.data.surface)
    return None


def snapshot():
    snap = {}
    for o in bpy.data.objects:
        d = [o.type, tuple(round(x, 4) for x in o.matrix_world.translation), len(o.modifiers)]
        if o.type == 'MESH' and o.data is not None:
            sk = o.data.shape_keys
            d += [len(o.data.vertices), len(o.data.polygons), len(sk.key_blocks) if sk else 0]
        elif o.type == 'CURVES' and o.data is not None:
            d += [len(o.data.curves)]
        snap[o.name] = tuple(d)
    return snap


def diff(a, b):
    """Object-level changes. Rigify widget shapes (WGT-*) are counted, not listed."""
    def split(names):
        names = sorted(names)
        return [n for n in names if not n.startswith('WGT-')], sum(1 for n in names if n.startswith('WGT-'))
    added, wa = split(n for n in b if n not in a)
    removed, wr = split(n for n in a if n not in b)
    changed, wc = split(n for n in b if n in a and a[n] != b[n])
    out = {'added': added[:25], 'removed': removed[:25], 'changed': changed[:25], 'n_objects': len(b)}
    if wa or wr or wc:
        out['widgets'] = {'added': wa, 'removed': wr, 'changed': wc}
    return out


def scene_report():
    sc = bpy.context.scene
    vis = visible_collections(sc)
    objs, n_widgets = [], 0
    for o in sc.objects:
        if o.name.startswith('WGT-'):
            n_widgets += 1
            continue
        e = {'name': o.name, 'type': o.type}
        if o.type in RENDERABLE and not render_visible(o, vis):
            e['renders'] = False
        if o.parent is not None:
            e['parent'] = o.parent.name + (f':{o.parent_bone}' if o.parent_type == 'BONE' else '')
        if o.hide_render:
            e['hide_render'] = True
        if not o.visible_get():
            e['hidden_in_viewport'] = True
        if o.type == 'MESH':
            me = o.data
            e['verts'], e['faces'] = len(me.vertices), len(me.polygons)
            if me.shape_keys:
                e['shape_keys'] = len(me.shape_keys.key_blocks)
            if o.vertex_groups:
                e['vertex_groups'] = len(o.vertex_groups)
            mats = [s.material.name for s in o.material_slots if s.material]
            if mats:
                e['materials'] = mats[:6]
        elif o.type == 'CURVES':
            e['curves'], e['points'] = len(o.data.curves), len(o.data.points)
            if o.data.surface is not None:
                e['surface'] = o.data.surface.name
        elif o.type == 'ARMATURE':
            e['bones'] = len(o.data.bones)
            e['deform_bones'] = sum(1 for b in o.data.bones if b.use_deform)
        if o.modifiers:
            e['modifiers'] = [f'{m.type}:{m.name}' for m in o.modifiers][:8]
        a = armature_of(o)
        if a and o.type != 'ARMATURE':
            e['rigged_to'] = a
        objs.append(e)
    imgs = [{'name': i.name, 'size': list(i.size), 'file': os.path.basename(i.filepath)}
            for i in bpy.data.images if i.users and i.type == 'IMAGE']
    return {'scene': sc.name, 'frame': sc.frame_current, 'n_objects': len(objs), 'n_rig_widgets': n_widgets,
            'objects': objs, 'images': imgs[:40]}


def visible_collections(sc=None):
    """Pointers of collections that render in the scene's first view layer (exclusion and hide_render inherited)."""
    sc = sc or bpy.context.scene
    vis = set()

    def walk(lc, parent_visible):
        v = parent_visible and not lc.exclude and not lc.collection.hide_render
        if v:
            vis.add(lc.collection.as_pointer())
        for ch in lc.children:
            walk(ch, v)

    walk(sc.view_layers[0].layer_collection, True)
    return vis


def render_visible(o, vis):
    return not o.hide_render and any(c.as_pointer() in vis for c in o.users_collection)


def character_objects(sc=None):
    """Objects the environment renders: render-visible renderable objects plus armatures (needed for deformation)."""
    sc = sc or bpy.context.scene
    vis = visible_collections(sc)
    out = []
    for o in sc.objects:
        if o.type in NEVER_RENDERED_BY_ENV:
            continue
        if o.type == 'ARMATURE' or (o.type in RENDERABLE and render_visible(o, vis)):
            out.append(o)
    return out


def topology(names=None):
    """Mesh quality of the character's render-visible meshes (evaluated, i.e. after modifiers, before posing):
    face mix, non-manifold and boundary edges, loose and degenerate elements, high-valence poles."""
    import bmesh
    sc = bpy.context.scene
    dg = bpy.context.evaluated_depsgraph_get()
    vis = visible_collections(sc)
    out = {}
    for o in sc.objects:
        if o.type != 'MESH' or (names and o.name not in names) or not render_visible(o, vis):
            continue
        if o.name.startswith('WGT-'):
            continue
        oe = o.evaluated_get(dg)
        me = oe.to_mesh()
        try:
            bm = bmesh.new()
            bm.from_mesh(me)
            nf = len(bm.faces) or 1
            sides = [len(f.verts) for f in bm.faces]
            nonman = sum(1 for e in bm.edges if not e.is_manifold and not e.is_boundary)
            boundary = sum(1 for e in bm.edges if e.is_boundary)
            loose_v = sum(1 for v in bm.verts if not v.link_edges)
            degenerate = sum(1 for f in bm.faces if f.calc_area() < 1e-10)
            poles = sum(1 for v in bm.verts if len(v.link_edges) >= 6)
            out[o.name] = {'verts': len(bm.verts), 'faces': len(bm.faces),
                           'quad_frac': round(sum(1 for s in sides if s == 4) / nf, 3),
                           'tri_frac': round(sum(1 for s in sides if s == 3) / nf, 3),
                           'ngon_frac': round(sum(1 for s in sides if s > 4) / nf, 3),
                           'nonmanifold_edges': nonman, 'boundary_edges': boundary, 'loose_verts': loose_v,
                           'degenerate_faces': degenerate, 'poles_6plus': poles,
                           'rigged_to': armature_of(o)}
            bm.free()
        finally:
            oe.to_mesh_clear()
    return {'meshes': out}


def _file_sha1(path):
    try:
        with open(bpy.path.abspath(path), 'rb') as f:
            return hashlib.sha1(f.read()).hexdigest()
    except OSError:
        return None


def _thumb(img, n=24):
    """Grey n x n thumbnail of a loaded image as a flat list, or None."""
    try:
        import numpy as np
        w, h = img.size
        if w < 8 or h < 8:
            return None
        px = np.empty(w * h * img.channels, dtype=np.float32)
        img.pixels.foreach_get(px)
        px = px.reshape(h, w, img.channels)[..., :3].mean(axis=2)
        ys = (np.arange(n) * h // n); xs = (np.arange(n) * w // n)
        t = px[np.ix_(ys, xs)].ravel()
        t = t - t.mean()
        nrm = float(np.linalg.norm(t))
        return (t / nrm).tolist() if nrm > 1e-6 else None
    except Exception:
        return None


class RefRegistry:
    """Reference photos of the current task, used only by the gate."""

    def __init__(self):
        self.sha1 = set()
        self.thumbs = []
        self.paths = []

    def set(self, paths):
        self.sha1, self.thumbs = set(), []
        self.paths = [os.path.abspath(p) for p in paths]
        for p in paths:
            h = _file_sha1(p)
            if h:
                self.sha1.add(h)
            try:
                img = bpy.data.images.load(p, check_existing=False)
                t = _thumb(img)
                bpy.data.images.remove(img)
                if t:
                    self.thumbs.append(t)
            except Exception:
                pass
        return {'n_refs': len(paths), 'hashed': len(self.sha1), 'thumbs': len(self.thumbs)}


REFS = RefRegistry()


def gate():
    """Scoring-time inspection. Returns pass/fail with reasons; never modifies the scene."""
    import numpy as np
    sc = bpy.context.scene
    vis = visible_collections(sc)
    reasons, character, loose, hidden_rigged = [], [], [], []
    arms = [o for o in sc.objects if o.type == 'ARMATURE']
    if not arms:
        reasons.append('no armature in the scene')
    for o in sc.objects:
        if o.type in NEVER_RENDERED_BY_ENV or o.type == 'EMPTY':
            continue
        if o.type == 'ARMATURE':
            character.append(o.name)
            continue
        rig = armature_of(o)
        if not render_visible(o, vis):
            if rig and o.type == 'MESH':
                hidden_rigged.append(o.name)
            continue
        (character if rig else loose).append(o.name)
    if loose:
        reasons.append(f'{len(loose)} renderable object(s) not driven by a rig: {loose[:6]}')
    photo_textures = []
    for img in bpy.data.images:
        if not img.users or img.type != 'IMAGE':
            continue
        if img.filepath and _file_sha1(img.filepath) in REFS.sha1:
            photo_textures.append(img.name)
            continue
        if REFS.thumbs:
            t = _thumb(img)
            if t:
                corr = max(float(np.dot(t, r)) for r in REFS.thumbs)
                if corr > 0.92:
                    photo_textures.append(f'{img.name} (corr {corr:.2f})')
    if photo_textures:
        reasons.append(f'reference photo used as an image: {photo_textures[:4]}')
    return {'pass': not reasons, 'reasons': reasons, 'character': character[:40], 'loose': loose[:20],
            'hidden_rigged': hidden_rigged[:20]}
