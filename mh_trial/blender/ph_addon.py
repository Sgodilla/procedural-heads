"""Bridge to the Poly Hammer "Character DNA Pro" converter (GPL-3.0 Blender extension we own; vendor/
character_dna_pro-0.14.5-linux-x64.zip), headless. chargen mh_trial, widened trial, 2026-11-10.

Install once into a private Blender profile (no network; box/run_head.sh does this on the box):
  BLENDER_USER_RESOURCES=<dir> blender --offline-mode --command extension install-file -r user_default <zip>
Then, inside `blender -b --factory-startup --offline-mode` with the same BLENDER_USER_RESOURCES:
  import ph_addon
  ph_addon.enable()                              # refuses when Blender may go online
  inst = ph_addon.import_head(dna_path, maps_folder)   # RigLogic rig + face board + the nine LOD0 meshes
  ph_addon.import_shape_keys(inst)               # the DNA blend shapes (correctives) as shape keys
  poser = ph_addon.RawPoser(inst)
  poser.pose({'CTRL_expressions_jawOpen': 0.4})  # raw controls -> RigLogic -> bones, shape keys, animated-map masks

How the rig is driven here (read from the 0.14.5 source and checked on the laptop, 2026-11-10):
  * After import the add-on owns bones, shape-key values and the Texture Logic mask sliders through drivers fed by the
    face board (GUI controls). `runtime.controller.suspend(instance)` is the add-on's own way to hand those channels to
    a tool (its animation baker and editors use it). We suspend ONCE and stay suspended: every pose is then plain,
    static Blender data (pose-bone transforms, shape-key values, node-socket values), which renders with no driver.
  * A pose is set on the DNA's raw controls ('CTRL_expressions.<name>'; the trial spec spells them the UE way,
    'CTRL_expressions_<name>'): head_instance.setRawControl -> head_manager.calculate -> update_head_bone_transforms /
    update_head_shape_keys / update_head_texture_masks, the same three calls the add-on's evaluate_once makes.
  * Shape keys are not part of the import operator in 0.14.5 (its import_shape_keys option is unused); the Shape Key
    Editor's import is a timer-driven modal operator, which cannot run in background mode. import_shape_keys() below
    builds the same command queue (editors.shape_key_editor.utilities.build_shape_key_import_commands) and drains it
    synchronously.

Licence guards (plan section 1.4; they stay in force here):
  * The add-on has a network permission (Sentry error reports; its manifest also names licence validation). Its
    Sentry hook is off whenever bpy.app.online_access is False; enable() refuses to run otherwise.
  * The converter ships editors/shared/resources/dna/default/head.dna, origin unknown (may derive from Epic samples
    that are UE-only or NoAI). check_dna() refuses it, by path and by sha256, unless plumbing=True, and a plumbing
    session must never render (blender/plumbing_check.py only measures). Only characters created in UE 5.6+ Creator by
    ue/mh_generate.py go through the render scripts.
"""
import hashlib
import os
import queue
import time

import bpy
import numpy as np

MODULES = ('bl_ext.user_default.character_dna_pro', 'bl_ext.user_default.character_dna')
RAW_PREFIX_DNA = 'CTRL_expressions.'
RAW_PREFIX_UE = 'CTRL_expressions_'
# sha256 of DNA files that are NOT trial characters (never rendered, never in a sheet, deck, report or dataset)
BLOCKED_DNA = {
    'b6c9b8047a5c9efd8053dfe91a494617353e108161987b3161e995b2efdee850': 'converter 0.14.5 default head.dna (origin unknown)',
    '261aa780cb8f83d7ced86f78a645280841b275b8e9f124e6d7a70173776708eb': 'converter 0.14.5 default body.dna (origin unknown)',
}
_ST = {'mod': None, 'name': None}


class DnaNotAllowed(RuntimeError):
    pass


def enable():
    """Enable the converter extension in this Blender session. Returns its module."""
    if _ST['mod'] is not None:
        return _ST['mod']
    if bpy.app.online_access:
        raise RuntimeError('Blender may go online (bpy.app.online_access): start it with --offline-mode. The converter '
                           'has a network permission and the trial never lets it call out.')
    import addon_utils
    last = None
    for name in MODULES:
        try:
            mod = addon_utils.enable(name, default_set=False, persistent=False)
        except Exception as ex:  # noqa: BLE001
            last, mod = ex, None
        if mod is not None:
            _ST.update(mod=mod, name=name)
            break
    if _ST['mod'] is None:
        raise RuntimeError(f'the Character DNA converter is not installed in this Blender profile ({last!r}); install '
                           'vendor/character_dna_pro-0.14.5-linux-x64.zip with `blender --offline-mode --command '
                           'extension install-file -r user_default <zip>` (BLENDER_USER_RESOURCES set to a private dir)')
    if not ops().import_dna.poll():
        raise RuntimeError('converter enabled but its RigLogic / DNA bindings did not load (import_dna.poll() is False)')
    return _ST['mod']


def ops():
    return getattr(bpy.ops, _ST['name'].rsplit('.', 1)[-1])


def sub(path):
    """Submodule of the converter, e.g. sub('runtime.controller')."""
    import importlib
    return importlib.import_module(f"{_ST['name']}.{path}")


def version():
    """Converter version: bl_info when Blender kept it, else the extension manifest next to the module."""
    v = (getattr(_ST['mod'], 'bl_info', None) or {}).get('version')
    if v:
        return '.'.join(str(x) for x in v)
    try:
        for line in open(os.path.join(os.path.dirname(os.path.abspath(_ST['mod'].__file__)), 'blender_manifest.toml')):
            if line.strip().startswith('version') and '=' in line:
                return line.split('=', 1)[1].strip().strip('"\'')
    except OSError:
        pass
    return None


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def check_dna(path, plumbing=False):
    """Refuse DNA files that are not trial characters. Returns {'path', 'sha256', 'bytes'}; raises DnaNotAllowed."""
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    digest = sha256_file(path)
    inside = _ST['mod'] is not None and os.path.commonpath(
        [path, os.path.dirname(os.path.abspath(_ST['mod'].__file__))]) == os.path.dirname(os.path.abspath(_ST['mod'].__file__))
    why = BLOCKED_DNA.get(digest) or ('a file shipped inside the converter' if inside else None)
    if why and not plumbing:
        raise DnaNotAllowed(f'{path}: {why}. Only characters created in UE 5.6+ MetaHuman Creator by ue/mh_generate.py '
                            'are rendered (plan 1.4). The converter\'s default DNA is for plumbing checks only.')
    return {'path': path, 'sha256': digest, 'bytes': os.path.getsize(path), 'blocked': why}


def instances():
    props = getattr(bpy.context.scene, _ST['name'].rsplit('.', 1)[-1], None)
    return list(props.rig_instance_list) if props else []


def import_head(dna_path, maps_folder='', face_board=True):
    """Import one head DNA (LOD0 meshes, joints, skin weights, the converter's materials, the face board). Returns the
    new rig instance. Body DNA is never imported (head-only renders; the 5.8 neck seam is cropped by the framing)."""
    enable()
    if round(bpy.context.scene.unit_settings.scale_length, 2) != 1.0:
        raise RuntimeError('scene unit scale must be 1.0 for the converter')
    before = {i.as_pointer() for i in instances()}
    kw = dict(filepath=dna_path, import_face_board=bool(face_board), include_body=False)
    if maps_folder and os.path.isdir(maps_folder):
        kw['alternate_maps_folder'] = maps_folder
    for i in range(1, 8):
        kw[f'import_lod{i}'] = False
    r = ops().import_dna(**kw)
    if 'FINISHED' not in r:
        raise RuntimeError(f'import_dna returned {r} for {dna_path}')
    new = [i for i in instances() if i.as_pointer() not in before]
    if len(new) != 1 or new[0].head_mesh is None or new[0].head_rig is None:
        raise RuntimeError(f'import_dna made {len(new)} rig instances / no head mesh or rig for {dna_path}')
    return new[0]


def suspend(inst):
    """Take the output channels from the add-on's drivers, for good (see the module docstring)."""
    return bool(sub('runtime.controller').suspend(inst))


def component_of(inst):
    """The converter's head component object for this instance (its importer-side handle)."""
    U = sub('utilities')
    props = getattr(bpy.context.scene, _ST['name'].rsplit('.', 1)[-1])
    for k, i in enumerate(props.rig_instance_list):
        if i.as_pointer() == inst.as_pointer():
            props.rig_instance_list_active_index = k
    comp = U.get_active_head()
    if comp is None:
        raise RuntimeError('converter returned no active head component')
    return comp


def import_shape_keys(inst):
    """DNA blend-shape targets -> shape keys on the LOD0 meshes (the Shape Key Editor's import, run synchronously).
    The instance must be suspended first. Returns {'commands', 'failed', 'seconds', 'keys': {mesh: n}}."""
    SK = sub('editors.shape_key_editor.utilities')
    comp = component_of(inst)
    q = queue.Queue()
    SK.build_shape_key_import_commands(comp, q)
    n, failed, first = q.qsize(), 0, None
    t = time.time()
    while not q.empty():
        index, mesh_index, _desc, kwf, cb = q.get()
        try:
            cb(**kwf(index, mesh_index))
        except Exception as ex:  # noqa: BLE001
            failed += 1
            first = first or repr(ex)[:300]
    inst.head_initialize()                         # rebuilds the instance's lookups (readers fetched before are dead)
    keys = {o.name: len(o.data.shape_keys.key_blocks) - 1 for o in meshes_of(inst) if o.data.shape_keys}
    return {'commands': n, 'failed': failed, 'first_error': first, 'seconds': round(time.time() - t, 2), 'keys': keys}


def meshes_of(inst):
    """The instance's LOD0 mesh objects (children of the head rig)."""
    rig = inst.head_rig
    return sorted((o for o in bpy.data.objects if o.type == 'MESH' and o.parent is rig), key=lambda o: o.name)


def dna_mesh_name(inst, obj):
    """'head_lod0_mesh' for the object '<instance name>_head_lod0_mesh'."""
    pre = f'{inst.name}_'
    return obj.name[len(pre):] if obj.name.startswith(pre) else obj.name


class RawPoser:
    """Pose a suspended rig instance from raw control values."""

    def __init__(self, inst):
        self.inst = inst
        rd = inst.head_dna_reader
        self.names = [rd.getRawControlName(i) for i in range(rd.getRawControlCount())]
        self.index = {n: i for i, n in enumerate(self.names)}
        self.expr = [i for i, n in enumerate(self.names) if n.startswith(RAW_PREFIX_DNA)]

    def control_names(self):
        """Expression raw controls, spelled the UE way ('CTRL_expressions_<name>')."""
        return [RAW_PREFIX_UE + self.names[i][len(RAW_PREFIX_DNA):] for i in self.expr]

    def resolve(self, controls):
        ok, missing = {}, []
        for k, v in controls.items():
            n = RAW_PREFIX_DNA + k[len(RAW_PREFIX_UE):] if k.startswith(RAW_PREFIX_UE) else k
            if n in self.index:
                ok[self.index[n]] = float(v)
            else:
                missing.append(k)
        return ok, missing

    def pose(self, controls):
        """Zero every expression control, set `controls`, evaluate RigLogic once and write bones, shape keys and
        animated-map masks. Returns what happened (for the render record and the rig report)."""
        inst = self.inst
        t = time.time()
        ok, missing = self.resolve(controls)
        st = inst.head_instance
        for i in self.expr:
            st.setRawControl(i, 0.0)
        for i, v in ok.items():
            st.setRawControl(i, v)
        inst.head_manager.calculate(st)
        inst.update_head_bone_transforms()
        sk = inst.update_head_shape_keys(collect_values=True)
        tm = inst.update_head_texture_masks()
        inst.head_rig.update_tag()
        bpy.context.view_layer.update()
        joints = np.asarray(st.getJointOutputs(), np.float64)
        masks = {}
        for name, v in tm:
            if abs(v) > 1e-4:
                masks[name] = round(float(v), 4)
        return {'set': len(ok), 'missing': missing, 'seconds': round(time.time() - t, 3),
                'joint_outputs_nonzero': int((np.abs(joints) > 1e-6).sum()), 'joint_outputs_finite': bool(np.isfinite(joints).all()),
                'shape_keys_driven': len(sk), 'shape_keys_nonzero': sum(1 for _k, v in sk if abs(v) > 1e-4),
                'masks_nonzero': masks, 'mask_node': bool(inst.head_texture_masks_node)}


# ------------------------------------------------------------------------------------------------ DNA facts (no bpy)
def dna_counts(rd):
    """Rig sizes straight from the DNA reader."""
    raw = [rd.getRawControlName(i) for i in range(rd.getRawControlCount())]
    return {'db_name': str(rd.getDBName()), 'db_complexity': str(rd.getDBComplexity()), 'lod_count': int(rd.getLODCount()),
            'mesh_count': int(rd.getMeshCount()), 'joint_count': int(rd.getJointCount()),
            'blend_shape_channel_count': int(rd.getBlendShapeChannelCount()),
            'raw_control_count': len(raw), 'raw_expression_control_count': sum(n.startswith(RAW_PREFIX_DNA) for n in raw),
            'gui_control_count': int(rd.getGUIControlCount()), 'psd_count': int(rd.getPSDCount()),
            'animated_map_count': int(rd.getAnimatedMapCount())}


def dna_topology(rd, uv_tol=1e-6):
    """Per LOD and mesh: vertices, faces by size, share of quads, UV range and overlap-free bounds check, skinning and
    blend-shape target counts. Pure DNA reads (the Blender meshes are checked separately in mh_head.mesh_topology)."""
    lods = []
    for lod in range(int(rd.getLODCount())):
        ms = []
        for m in rd.getMeshIndicesForLOD(lod):
            nf = int(rd.getFaceCount(m))
            sizes = np.bincount([len(rd.getFaceVertexLayoutIndices(m, f)) for f in range(nf)], minlength=5) if nf else np.zeros(5, int)
            us = np.asarray(rd.getVertexTextureCoordinateUs(m), np.float64)
            vs = np.asarray(rd.getVertexTextureCoordinateVs(m), np.float64)
            in01 = bool(len(us) and us.min() >= -uv_tol and us.max() <= 1 + uv_tol and vs.min() >= -uv_tol and vs.max() <= 1 + uv_tol)
            ms.append({'name': str(rd.getMeshName(m)), 'vertices': int(rd.getVertexPositionCount(m)), 'faces': nf,
                       'tris': int(sizes[3]), 'quads': int(sizes[4]), 'ngons': int(sizes[5:].sum()),
                       'quad_share': round(float(sizes[4]) / nf, 4) if nf else None,
                       'uvs': int(len(us)), 'uv_min': [round(float(us.min()), 4), round(float(vs.min()), 4)] if len(us) else None,
                       'uv_max': [round(float(us.max()), 4), round(float(vs.max()), 4)] if len(us) else None,
                       'uv_in_unit_square': in01, 'uv_finite': bool(np.isfinite(us).all() and np.isfinite(vs).all()),
                       'vertex_layouts': int(rd.getVertexLayoutCount(m)),
                       'blend_shape_targets': int(rd.getBlendShapeTargetCount(m)),
                       'max_influences': int(rd.getMaximumInfluencePerVertex(m)), 'skinned_vertices': int(rd.getSkinWeightsCount(m))})
        nf = sum(x['faces'] for x in ms)
        lods.append({'lod': lod, 'meshes': ms, 'vertices': sum(x['vertices'] for x in ms), 'faces': nf,
                     'quad_share': round(sum(x['quads'] for x in ms) / nf, 4) if nf else None,
                     'joints': len(rd.getJointIndicesForLOD(lod)),
                     'blend_shape_channels': len(rd.getBlendShapeChannelIndicesForLOD(lod)),
                     'animated_maps': len(rd.getAnimatedMapIndicesForLOD(lod))})
    return lods
