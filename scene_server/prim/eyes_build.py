"""The eyes part's worker side (P5; R2 rulings P5 Q1-Q25 and phase 2 Q1-Q7). chargen scene_server/prim. Runs inside
the scene worker (Blender): bpy and mh_look/mh_eyes.py are imported inside the functions, never at import time.

build_eyes runs the generator's own functions in the generator's order (mhc_look.SCENE_STEPS: iris -> eye_occlusion
-> eye_wet), then checks the cornea is off:
  1. iris (mh_eyes.apply_iris), skipped when K_iris (prim.eyes.iris_key: the resolved values, the world constants,
     the eye map's and the pattern's content sha256) equals the memo's (E8-lite: apply_iris reads no geometry). The
     memo is cleared BEFORE the step and set only after it succeeded, and cleared on any failure, so a half-done
     iris can never be skipped. The step's own 0-user pattern images are removed (T4; Q9: own images only).
  2. occlusion, every build: remove_occlusion, a depsgraph update, apply_occlusion (T1: apply_occlusion reads the
     EVALUATED shell, so its own displace modifier must be gone first).
  3. wet: apply_wet with the world constants (absolute values).
  4. assert_cornea_off (production, not only tests: Q19).
A false 'ok' from mh_eyes is a refusal (T3). Any exception leaves the cache's 'eyes' UNKNOWN.
"""
import hashlib
import json
import os
import time

from . import eyes as E

OCC_MODIFIER = 'mh_occ_offset'                   # mh_eyes.apply_occlusion's DISPLACE modifier on the eyeshell
OCC_ATTRS = ('mh_occ_top', 'mh_occ_bot')
SHELL = 'eyeshell_lod0_mesh'
EYEBALLS = ('eyeLeft_lod0_mesh', 'eyeRight_lod0_mesh')


def _canon_sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False)
                          .encode('utf-8')).hexdigest()


def iris_material(head):
    """mh_eyes._eye_material: eyeLeft's first material (one material for both eyes)."""
    o = head.meshes.get('eyeLeft_lod0_mesh')
    return o.data.materials[0] if o is not None and o.data.materials else None


def eye_map(scene):
    """(maps, the eye map's path) of a head that carries the eye map and the eye material, else refused (T7: the
    topo template has neither)."""
    maps = ((scene.mfst or {}).get('maps') or {}) if isinstance(scene.mfst, dict) else {}
    m = maps.get('eyes_color') if isinstance(maps, dict) else None
    mat = iris_material(scene.head)
    nt = mat.node_tree if mat is not None and mat.use_nodes else None
    ok = (isinstance(m, dict) and isinstance(m.get('path'), str) and os.path.isfile(m['path']) and nt is not None
          and nt.nodes.get('tex_eyes_color') is not None
          and any(n.bl_idname == 'ShaderNodeBsdfPrincipled' for n in nt.nodes))
    if not ok:
        raise E.EyesRefused('eyes: this template has no eye map or eye material (the eyes part is built on the '
                            'MetaHuman template)')
    return maps, m['path']


def purge_patterns(patterns_dir):
    """Remove the 0-user images whose file lies under patterns_dir (T4: apply_iris loads a pattern with
    check_existing=True, so a pattern change leaves the old one behind). Other parts' images are never touched.
    Returns the number removed."""
    import bpy
    if not patterns_dir:
        return 0
    root = os.path.realpath(patterns_dir) + os.sep
    n = 0
    for im in list(bpy.data.images):
        if im.users != 0 or im.source != 'FILE':
            continue
        p = os.path.realpath(bpy.path.abspath(im.filepath, library=im.library))
        if p.startswith(root):
            bpy.data.images.remove(im)
            n += 1
    return n


def _why(rec, path, name):
    w = str(rec.get('why') or 'no reason given')[:200]
    return w.replace(path, name) if path else w


def build_eyes(scene, spec, memo, patterns_dir, file_sha256):
    """Build the eyes part from its spec (prim.eyes.SPEC_FIELDS checked by the worker first). memo: the Scene's dict
    ('iris': K_iris of the material's current iris or None; 'n_iris': apply_iris calls; 'table': the pattern table).
    file_sha256: the worker's cached content hash. Returns a small record."""
    try:
        return _build(scene, spec, memo, patterns_dir, file_sha256)
    except BaseException:
        memo['iris'] = None
        raise


def _build(scene, spec, memo, patterns_dir, file_sha256):
    import bpy
    import mh_eyes as me
    t0 = time.time()
    head = scene.head
    maps, map_path = eye_map(scene)
    name = spec['iris']['pattern']
    path = None
    if name != E.OWN:
        if memo.get('table') is None:
            memo['table'] = E.load_table(patterns_dir)
        table = memo['table']
        if table.get(name) != spec['pattern_sha256']:
            raise E.EyesRefused(f'eyes: pattern {name}: the spec\'s sha256 is not the pinned table\'s')
        path = E.pattern_path(patterns_dir, name)
        if not os.path.isfile(path) or file_sha256(path) != table[name]:
            raise E.EyesRefused(f'eyes: pattern {name}: the file is missing or not the pinned one (sha256)')
    k = E.iris_key(spec, file_sha256(map_path))
    iris = 'skipped'
    if memo.get('iris') != k:
        memo['iris'] = None                                  # the material is about to change
        rec = me.apply_iris(head, maps, E.iris_params(spec, path))
        if rec.get('ok') is not True:
            raise E.EyesRefused(f'eyes: the iris step failed ({_why(rec, path, name)})')
        purge_patterns(patterns_dir)
        memo['iris'] = k
        memo['n_iris'] = memo.get('n_iris', 0) + 1
        iris = 'built'
    t1 = time.time()
    me.remove_occlusion(head)                                # T1: its own offset must not enter the read
    bpy.context.view_layer.update()
    rec = me.apply_occlusion(head, E.occlusion_params(spec))
    if rec.get('ok') is not True:
        raise E.EyesRefused(f'eyes: the occlusion step failed ({_why(rec, None, None)})')
    rec = me.apply_wet(head, dict(E.WORLD_WET))
    if rec.get('ok') is not True:
        raise E.EyesRefused(f'eyes: the wet step failed ({_why(rec, None, None)})')
    bpy.context.view_layer.update()
    assert_cornea_off(scene)
    return {'iris': iris, 'iris_s': round(t1 - t0, 4), 'rest_s': round(time.time() - t1, 4)}


# ------------------------------------------------------------------------------------------------- the cornea
def cornea_facts(scene):
    """The facts the cornea step would change (mh_eyes.apply_cornea, :754-849), each True when it is OFF."""
    import bpy
    head = scene.head
    mat = iris_material(head)
    nt = mat.node_tree if mat is not None and mat.use_nodes else None
    bsdf = next((n for n in nt.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled'), None) if nt is not None else None
    env = scene.stage.env if scene.stage is not None else None
    c0 = getattr(scene, 'eyes_caustics0', None)
    return {
        'no_done_flag': all(not (head.meshes.get(k) is not None and head.meshes[k].get(E.CORNEA_DONE_PROP))
                            for k in EYEBALLS),
        'no_shell_object': not any(o.name.endswith(E.CORNEA_OBJECT_SUFFIX) for o in bpy.data.objects),
        'no_cornea_material': not any(m.name.startswith(E.CORNEA_MATERIAL_PREFIX) for m in bpy.data.materials),
        'no_cornea_node': nt is None or not any(n.name.startswith(E.CORNEA_NODE_PREFIX) for n in nt.nodes),
        'bsdf_inputs_unlinked': bsdf is None or not any(bsdf.inputs[s].links for s in E.CORNEA_LINKED_INPUTS
                                                        if s in bsdf.inputs),
        'caustics_as_loaded': env is None or c0 is None or bool(env.cycles.caustics_refractive) == bool(c0),
    }


def assert_cornea_off(scene):
    """Raise (EyesRefused, so the build fails and 'eyes' stays UNKNOWN) when any cornea fact is on."""
    f = cornea_facts(scene)
    bad = [k for k, ok in f.items() if not ok]
    if bad:
        raise E.EyesRefused(f'eyes: the cornea is on ({", ".join(bad)}); the server keeps it off (C5.6)')
    return f


# ------------------------------------------------------------------------------------------------- the state digest
def eyes_state(scene):
    """sha256 of the eye objects' state that no material digest sees (C6 skips object state): the eyeshell's
    hide_render and visible_shadow, its modifier stack (type, switches, and a DISPLACE's mid_level, strength,
    direction, space), the float32 bytes of mh_occ_top and mh_occ_bot, its material count, and the cornea facts.
    Returns (sha256, facts)."""
    import numpy as np
    head = scene.head
    o = head.meshes.get(SHELL)
    facts = {'shell': None, 'cornea': cornea_facts(scene)}
    if o is not None:
        mods = []
        for m in o.modifiers:
            d = {'type': m.type, 'show_viewport': bool(m.show_viewport), 'show_render': bool(m.show_render)}
            if m.type == 'DISPLACE':
                d.update(mid_level=float(m.mid_level), strength=float(m.strength), direction=m.direction,
                         space=m.space, has_texture=m.texture is not None)
            mods.append(d)
        attrs = {}
        for nm in OCC_ATTRS:
            at = o.data.attributes.get(nm)
            if at is None:
                attrs[nm] = None
                continue
            a = np.empty(len(at.data), np.float32)
            at.data.foreach_get('value', a)
            attrs[nm] = {'domain': at.domain, 'type': at.data_type,
                         'sha256': hashlib.sha256(np.ascontiguousarray(a, '<f4').tobytes()).hexdigest()}
        facts['shell'] = {'hide_render': bool(o.hide_render), 'visible_shadow': bool(o.visible_shadow),
                          'modifiers': mods, 'attributes': attrs, 'n_materials': len(o.data.materials)}
    return _canon_sha(facts), facts
