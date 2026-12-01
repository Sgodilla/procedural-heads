"""The scene worker: Blender's side of the scene server (BUILD_PLAN M0). chargen scene_server, 12 Nov 2026.

  blender -b --factory-startup --offline-mode -t 6 --python-exit-code 1 -P scene_server/worker.py -- --sock <0700 dir>
      [--device GPU|CPU] [--lib <mh_lib>] [--patterns <iris patterns dir>] [--keep-fail]

A worker is a CACHE of one episode's document: it builds parts from specs only, never sees the call history,
and serves exactly one episode (S30): a second `begin` is refused and `close` ends the process. It listens on
<dir>/worker.sock (the directory must be ours at mode 0700), accepts ONE connection from our own uid (SO_PEERCRED),
then unlinks the socket. Requests and replies are wire.py frames (JSON, at most 1 MiB, depth 32, never pickle;
binary blobs with a sha256). A malformed frame gets an error reply and the loop goes on; a frame the stream cannot
recover from (length over the limit, a bad blob list) closes the connection and the worker exits.

Operations (request {'op', 'id', ...} -> reply {'id', 'ok': value} or {'id', 'error', 'refused'?}):
  hello                        versions, pid
  begin {episode}              once per worker
  load_template {kind, ...}    'topo' (real LOD0 topology from topology_lod0.npz, a Basis key, no rig; laptop) or
                               'mh' (a converter import of a character folder through mh_run.load_head; box) or
                               'stub' (TESTS ONLY, P6 Q27: the topo head plus the npz's per-corner UVs as 'DiffuseUV',
                               so it can carry the real skin; refused unless the worker was started with --test-stub)
  materialize {specs, blob_of, tints} + blobs   parts in C4 order; write-ahead UNKNOWN; built parts (BUILT): face,
                               eyes (P5: prim/eyes_build.py), skin (P6: the skin chain, prim/skin_build.py; tints = the
                               TintRecords' JSON parts, their arrays as blobs named 'tint:<slot>:<array>' in blob_of),
                               env, camera
  render {tier, views, out_dir}           P0 clay (override, lash cards and eye shell hidden, 16 spp, no denoiser),
                               P1 (32 spp, OIDN), P2 (128 spp, adaptive 0.01, OIDN); PNG + shot record per view
  eval_mesh {armature}         evaluated LOCAL float32 positions of the 9 LOD0 meshes as blobs (exit test 4)
  digests                      canonical digests of the evaluated meshes, materials and parts
  stats                        RSS and peak RSS of this process
  end / close                  the episode is over / stop the process

Face write (REVIEW1 must-fix 2): the rest (float32, DNA cm, rest_from_presets order) is mapped to Blender with
mh_clay_sheet.to_blender's float32 arithmetic and written to mesh.vertices AND the reference (Basis) shape key of each
of the 9 meshes (a plain vertices write does not move a shape-keyed mesh). Then the head-derived state is refreshed
from the written geometry exactly as mh_head.finish computes it (eyes, framing, landmarks, neutral_co), with
photostyle._FACE_GEOM and the stage's centre (C5.12). Neutral only until M6: the template's rig stays the template's.

Eyes (P5; phase 2 Q1-Q7): prim/eyes_build.build_eyes runs mh_eyes' iris, occlusion and wet
steps from the eyes spec (prim/eyes.py), with the iris skipped on an exact sub-key (the Scene's eyes_memo) and the
cornea asserted off. refresh_head reads neutral_co with the occlusion's offset modifier switched off (T2), so a live
worker equals a fresh one. The iris patterns are read from --patterns (default <lib>/eyes/patterns), checked against
prim/eyes.py's pinned index. render refuses while any part is UNKNOWN (a failed build: Q6 of 20:50).
"""
import hashlib
import json
import os
import re
import stat
import sys
import time
import traceback
import types

sys.dont_write_bytecode = True                  # Blender's Python ignores PYTHONDONTWRITEBYTECODE: no __pycache__ in the repo
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TRIAL = os.path.join(ROOT, 'mh_trial')
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import cache as C  # noqa: E402
import digest as DG  # noqa: E402
import wire  # noqa: E402
from prim import skinspec as SKS  # noqa: E402   (pure: numpy, json)
from prim import eyes as E  # noqa: E402          (P5: pure; prim/eyes_build.py is imported where Blender runs)
from prim import camera as PC  # noqa: E402       (P4: standard library only at import)
from prim import env as PE  # noqa: E402          (P3: the env spec, its mh_env calls, the meter seam; pure)
from prim import hdri_manifest as HMF  # noqa: E402   (P3: the drawable manifest; pure)
from prim import hair as HR  # noqa: E402         (R3b: the hair and brows specs; pure)

BUILT = C.M0_PARTS + ('eyes', 'hair', 'brows', 'skin')   # the parts this worker builds (P5 eyes, P6 skin; R3b: hair
#                                                           and brows, prim/hair_build.py)

VERSION = 'scene_worker_m0_v7'          # v7: P6b (the redness table read once); v6: P3 env step (O3 order: P22 v2,
#                                         P6 v3, P5 v4, P4 v5, P3 v6, P6b v7)
MESH_NAMES = ['head_lod0_mesh', 'teeth_lod0_mesh', 'saliva_lod0_mesh', 'eyeLeft_lod0_mesh', 'eyeRight_lod0_mesh',
              'eyeshell_lod0_mesh', 'eyelashes_lod0_mesh', 'eyeEdge_lod0_mesh', 'cartilage_lod0_mesh']
MESH_COUNTS = [24049, 4246, 660, 770, 770, 552, 2144, 268, 386]
OFFS = [0]
for _n in MESH_COUNTS:
    OFFS.append(OFFS[-1] + _n)
NV = OFFS[-1]
P0_HIDDEN = ('eyelashes_lod0_mesh', 'eyeshell_lod0_mesh')     # lash cards and the eye-occlusion shell (BUILD_PLAN 1.4)
OCC_MODIFIER = 'mh_occ_offset'                  # mh_eyes.apply_occlusion's offset modifier (prim/eyes_build.py)
TIERS = {'P0': {'res': 512, 'spp': 16, 'denoise': False, 'clay': True, 'adaptive': False},
         'P1': {'res': 512, 'spp': 32, 'denoise': True, 'clay': False, 'adaptive': True},
         'P2': {'res': 1024, 'spp': 128, 'denoise': True, 'clay': False, 'adaptive': True}}
VIEW_YAW = {'front': 0.0, 'left34': 35.0, 'right34': -35.0, 'left90': 90.0, 'right90': -90.0}   # + = subject's left
DEFAULT_CAM = {'kind': 'camera', 'focal_mm': 85.0, 'fstop': 5.6, 'aspect': '3:4', 'yaw': 0.0, 'pitch': 0.0,
               'roll': 0.0, 'face_frac': 0.36, 'offset_x': 0.0, 'face_y': 0.45}
MAX_OUT = 64


def git_tree_id(folder, skip=('__pycache__',)):
    """git's tree id of a folder, from its files, without git (stage C review MUST 1; the reviewer's git_tree.py): a
    blob is sha1(b'blob <n>\\0' + bytes); a tree lists its entries (mode, name, id) sorted as git sorts them (a folder's
    name with a '/' after it). Modes as git records them: 40000 a folder, 120000 a symbolic link (its target's bytes),
    100755 a file whose owner may run it, else 100644. Every entry counts, an empty folder too (git can hold none, so
    one is never pinned), except a name in `skip` at any depth (Python's bytecode cache). Raises OSError when the
    folder cannot be read."""
    ents = []
    for n in os.listdir(folder):
        if n in skip:
            continue
        p = os.path.join(folder, n)
        st = os.lstat(p)
        if stat.S_ISDIR(st.st_mode):
            ents.append((n + '/', b'40000', n, bytes.fromhex(git_tree_id(p, skip))))
        elif stat.S_ISLNK(st.st_mode):
            t = os.readlink(p).encode()
            ents.append((n, b'120000', n, hashlib.sha1(b'blob %d\0' % len(t) + t).digest()))
        elif stat.S_ISREG(st.st_mode):
            with open(p, 'rb') as fh:
                data = fh.read()
            ents.append((n, b'100755' if st.st_mode & stat.S_IXUSR else b'100644', n,
                         hashlib.sha1(b'blob %d\0' % len(data) + data).digest()))
        else:
            raise OSError(f'not a file, folder or link: {n}')
    ents.sort(key=lambda e: e[0].encode())
    body = b''.join(m + b' ' + n.encode() + b'\0' + h for _, m, n, h in ents)
    return hashlib.sha1(b'tree %d\0' % len(body) + body).hexdigest()


def mh_env_pin(root, want):
    """(ok, tree, why) for mh_env's pin (P3 draft 2 section 5.3, the S72 / V-6 pattern; stage C review MUST 1): the
    git tree id of ROOT/mh_env computed from its files (git_tree_id: no git and no .git needed, so a git archive
    extract on a box passes) must be `want` (PE.MH_ENV_TREE, git's full 40-hex tree id). An edited byte, an extra
    file (untracked or not; only __pycache__ is left out), a missing file or a changed mode give another id. Anything
    else (no pin, no mh_env folder) is (False, ..., why): fail closed. The worker reads it once per process
    (_ENV_PROC)."""
    if not (isinstance(want, str) and len(want) == 40 and all(c in '0123456789abcdef' for c in want)):
        return False, None, 'mh_env pin: MH_ENV_TREE is not set (scene_server/prim/env.py)'
    try:
        tree = git_tree_id(os.path.join(root, 'mh_env'))
    except OSError as e:
        return False, None, f'mh_env pin: the mh_env folder cannot be read ({type(e).__name__})'
    if tree != want:
        return False, tree, f'mh_env pin: mh_env is the tree {tree[:12]}, not the pinned {want[:12]}'
    return True, tree, None


LIGHT_CHECK_TEXT = ('env: the scene could not be checked against the env the document sets (the light check), so '
                    'it is not used')
_ENV_PROC = {}      # P3, once per worker process: 'pin' (mh_env_pin), 'manifest' (the drawable manifest at its pin),
#                     'manifest_dir' (its folder: a later build that names another is refused), 'strict' (the
#                     subset's sha256 once env_stats' strict frozen mode is on: fix 8, Q4)


def _canon_sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), default=repr).encode()).hexdigest()


def _env_agent_text(tool, e):
    """The words a refusal of the agent's own env values may pass on (draft 2 section 4.3 item 5): mh_env's one-line
    message on the arguments, clipped; never a path, an md5 or anything of the HDRI beyond set_hdri's reply."""
    m = (e.args[0] if e.args and isinstance(e.args[0], str) else str(e)).strip().splitlines()
    line = m[0] if m else ''
    # stage C review NIT W11: a path ('/' or '\\') or 32 hex digits in a row anywhere in the line (quoted, or next to
    # any punctuation: not split on spaces) gives the fixed text; read before the clip
    if '/' in line or '\\' in line or re.search(r'[0-9a-fA-F]{32}', line):
        line = 'a value is outside what the renderer takes'
    line = line[:200]
    return f'{tool}: {line}'


def module_paths():
    """The chargen module folders mh_character puts on sys.path (sub-folders only, never ROOT)."""
    for p in (os.path.join(ROOT, 'mh_character'), os.path.join(ROOT, 'mh_look'), os.path.join(ROOT, 'mh_makeup'),
              os.path.join(ROOT, 'mh_garment'), os.path.join(ROOT, 'mh_beard'), os.path.join(ROOT, 'mh_hair2'),
              os.path.join(ROOT, 'mh_hair'), os.path.join(TRIAL, 'blender'), TRIAL, os.path.join(TRIAL, 'ue'),
              os.path.join(ROOT, 'harness'), os.path.join(ROOT, 'photoreal'), os.path.join(ROOT, 'h1'),
              os.path.join(ROOT, 'h1c'), os.path.join(ROOT, 'hair')):
        if p not in sys.path and os.path.isdir(p):
            sys.path.append(p)                   # appended: our own modules (wire, cache, digest) stay first


class Refusal(Exception):
    """A check failed; the scene is as it was before the operation. agent_text: set only by a check on the agent's
    own values (M1's light check), the words the backend may pass on; every other refusal reaches the agent as a
    fixed text (M0 review SHOULD)."""

    def __init__(self, msg, agent_text=None):
        super().__init__(msg)
        self.agent_text = agent_text


class EnvFault(RuntimeError):
    """stage C review SHOULD 3: a server fault in the env step, never the agent's: the mh_env pin, the drawable
    manifest or its folder, env_stats' strict set, an HDRI file or its md5. The reply marks it fault 'env' (any other
    unexpected exception: 'worker'); the backend records both in infra_faults, so the runner voids the episode."""


class InfraFault(Exception):
    """Not the document's fault: the renderer failed (Cycles reports GPU out-of-memory as "invalid argument", M0
    memlog). The reply marks it retryable; the backend retries, then refuses with a fixed text."""

    OOM = ('out of memory', 'invalid argument', 'cumemalloc', 'cuda_error_out_of_memory', 'failed to allocate',
           'optix error', 'cuda error', 'out of gpu memory')     # 30 Nov: Blender 5's "System is out of GPU memory"

    def __init__(self, op, e):
        txt = str(e)
        super().__init__(f'{op}: {type(e).__name__}: {txt[:1500]}')
        low = txt.lower()
        self.kind = 'gpu_oom' if any(k in low for k in self.OOM) else 'render_failed'


def to_blender(V_cm):
    """mh_clay_sheet.to_blender: [n, 3] DNA axes (x, y up, z front) in cm -> Blender (x, -z, y) in metres, float32."""
    import numpy as np
    out = np.empty_like(V_cm, dtype=np.float32)
    out[:, 0], out[:, 1], out[:, 2] = V_cm[:, 0] * 0.01, -V_cm[:, 2] * 0.01, V_cm[:, 1] * 0.01
    return out


def write_rest(meshes, rest_cm, fallback_local=None):
    """THE face write: a rest (float32 [33845, 3], DNA cm, rest_from_presets order) into the 9 LOD0
    meshes, mapped with to_blender's float32 arithmetic and taken to each object's local frame when its matrix_world
    is not the identity. Written to mesh.vertices AND the reference (Basis) shape key: on a shape-keyed mesh the
    evaluated positions come from the keys, so a vertices-only write would change nothing. rest_cm None writes
    fallback_local ({name: float32 [n, 3] local}, the template's own face). Returns the local arrays written."""
    import bpy
    import numpy as np
    V = to_blender(rest_cm) if rest_cm is not None else None
    out = {}
    for k, name in enumerate(MESH_NAMES):
        ob = meshes[name]
        P = V[OFFS[k]:OFFS[k + 1]] if V is not None else fallback_local[name]
        M = np.array(ob.matrix_world, np.float64)
        if V is not None and not np.allclose(M, np.eye(4), rtol=0, atol=1e-12):
            Mi = np.linalg.inv(M)
            P = (P.astype(np.float64) @ Mi[:3, :3].T + Mi[:3, 3]).astype(np.float32)
        flat = np.ascontiguousarray(P, np.float32).ravel()
        me = ob.data
        if len(me.vertices) * 3 != flat.size:
            raise Refusal(f'{name}: {len(me.vertices)} vertices, the rest has {flat.size // 3}')
        me.vertices.foreach_set('co', flat)
        if me.shape_keys is not None:
            me.shape_keys.reference_key.data.foreach_set('co', flat)
        me.update()
        out[name] = flat.reshape(-1, 3)
    bpy.context.view_layer.update()
    return out


def eval_local(meshes, armature=True):
    """({name: float32 [n, 3]} evaluated LOCAL positions, number of armature modifiers switched off). armature=False
    switches the ARMATURE modifiers off for the read and restores them (exit 4's byte-equal half)."""
    import bpy
    import numpy as np
    mods = []
    if not armature:
        for o in meshes.values():
            for m in o.modifiers:
                if m.type == 'ARMATURE' and (m.show_viewport or m.show_render):
                    mods.append((m, m.show_viewport, m.show_render))
                    m.show_viewport = m.show_render = False
        bpy.context.view_layer.update()
    try:
        dg = bpy.context.evaluated_depsgraph_get()
        out = {}
        for name in MESH_NAMES:
            oe = meshes[name].evaluated_get(dg)
            me = oe.to_mesh()
            try:
                co = np.empty(len(me.vertices) * 3, np.float32)
                me.vertices.foreach_get('co', co)
            finally:
                oe.to_mesh_clear()
            out[name] = co.reshape(-1, 3)
        return out, len(mods)
    finally:
        for m, v, r in mods:
            m.show_viewport, m.show_render = v, r
        if mods:
            bpy.context.view_layer.update()


def refresh_head(head):
    """The geometric half of mh_head.finish on the CURRENT geometry (C5.12 / must-fix 2): eyes, interocular check,
    facing, head.frame, the landmarks, neutral_co. The same calls as finish, so equal geometry gives equal state."""
    import bpy
    import numpy as np
    import mh_head
    import mh_import
    head.pose({})
    bpy.context.view_layer.update()
    eyes = [mh_head.eval_world_verts(head.meshes[k]).mean(0) for k in ('eyeLeft_lod0_mesh', 'eyeRight_lod0_mesh')]
    iod = float(np.linalg.norm(eyes[0] - eyes[1]))
    if not 0.045 < iod < 0.085:
        raise Refusal(f'interocular distance {iod:.4f} m after the face write: not a head in metres')
    head.info['interocular_m'] = round(iod, 5)
    em = 0.5 * (eyes[0] + eyes[1])
    skin = mh_head.eval_world_verts(head.head)
    fwd_y = float(em[1] - 0.5 * (skin[:, 1].min() + skin[:, 1].max()))
    head.info['facing'] = {'eye_mid': [round(float(x), 4) for x in em], 'forward_y': round(fwd_y, 4)}
    if fwd_y > 0:
        raise Refusal('the face does not look down -Y after the write')
    ctr, span, eyes2, L = mh_import.landmarks(head.head, list(head.meshes.values()), eyes=tuple(eyes))
    head.frame = (np.asarray(ctr, np.float64), float(span), tuple(np.asarray(e, np.float64) for e in eyes2))
    head.landmarks = L
    head.info.update(landmarks=L, face_span_m=round(float(span), 4))
    # T2 (P5): the eyes' occlusion offset (a DISPLACE modifier on the eyeshell, added by the eyes build) is switched
    # off for this read, so a live worker's neutral_co equals a fresh one's (the face is written before the eyes
    # rebuild). The generator's finish runs before any look step, so it never sees the modifier either.
    off = [m for o in head.meshes.values() for m in o.modifiers if m.name == OCC_MODIFIER and m.show_viewport]
    for m in off:
        m.show_viewport = False
    if off:
        bpy.context.view_layer.update()
    try:
        head.neutral_co = {n: mh_head.eval_world_verts(o) for n, o in head.meshes.items()}
    finally:
        for m in off:
            m.show_viewport = True
        if off:
            bpy.context.view_layer.update()
    return head


def _sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def rss():
    out = {}
    try:
        with open('/proc/self/status') as f:
            for line in f:
                if line.startswith(('VmRSS:', 'VmHWM:')):
                    out[line.split(':')[0]] = int(line.split()[1])
    except OSError:
        pass
    return {'rss_kb': out.get('VmRSS'), 'hwm_kb': out.get('VmHWM'), 'pid': os.getpid()}


# ============================================================================================ Blender side
OUTPUT_VALUE_NODES = ('ShaderNodeValue', 'ShaderNodeRGB', 'ShaderNodeNormal')   # their value lives on an OUTPUT
MAX_GROUP_DEPTH = 8
_NODE_BASE = []
_ID_PROPS = []
_FILE_SHA = {}                    # (realpath, size, mtime_ns, inode, device) -> sha256 of the file's bytes


def _node_base():
    """The identifiers of bpy.types.Node's own properties (location, name, select, ...): they never change a render,
    so they never enter a digest. 'mute' does, and stays in."""
    import bpy
    if not _NODE_BASE:
        _NODE_BASE.append(frozenset(p.identifier for p in bpy.types.Node.bl_rna.properties) - {'mute'})
        _ID_PROPS.append(frozenset(p.identifier for p in bpy.types.ID.bl_rna.properties))
    return _NODE_BASE[0]


def _plain(v):
    """An RNA value as plain JSON: arrays become lists, enum sets sorted lists."""
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, (set, frozenset)):
        return sorted(str(x) for x in v)
    try:
        return [_plain(x) for x in v]
    except TypeError:
        return str(v)


def _rna_values(obj, skip=()):
    """{identifier: value} of obj's bool, int, float, string and enum RNA properties (no pointers, no collections)."""
    out = {}
    for p in obj.bl_rna.properties:
        k = p.identifier
        if k == 'rna_type' or k in skip or p.type in ('POINTER', 'COLLECTION'):
            continue
        try:
            out[k] = _plain(getattr(obj, k))
        except Exception:                       # noqa: BLE001 - a property that cannot be read is recorded as such
            out[k] = '<unreadable>'
    return out


def file_sha256(path):
    st = os.stat(path)
    k = (os.path.realpath(path), st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)
    h = _FILE_SHA.get(k)
    if h is None:
        h = _FILE_SHA[k] = _sha_file(path)
    return h


def image_identity(im):
    """What an image gives a render, never its name or path (M0 review SHOULD: every skin set uses the same
    basenames): the CONTENT (sha256 of the file bytes, of the packed bytes, or of the float pixels when the image was
    changed in memory or generated), its colour space and its alpha mode. A missing file stays visible as one."""
    import bpy
    import numpy as np
    cs = im.colorspace_settings
    d = {'source': im.source, 'colorspace': cs.name, 'is_data': bool(cs.is_data), 'alpha_mode': im.alpha_mode}
    if im.is_dirty or im.source == 'GENERATED':
        w, h = int(im.size[0]), int(im.size[1])
        c = int(im.channels)
        px = np.empty(w * h * c, np.float32)
        if px.size:
            im.pixels.foreach_get(px)
        d['content'] = 'pixels:' + hashlib.sha256(f'{w}x{h}x{c}|'.encode() + px.tobytes()).hexdigest()
    elif im.packed_file is not None:
        d['content'] = 'packed:' + hashlib.sha256(bytes(im.packed_file.data)).hexdigest()
    elif im.source in ('FILE', 'TILED'):
        path = bpy.path.abspath(im.filepath, library=im.library)
        paths = [path.replace('<UDIM>', str(t.number)) for t in im.tiles] if im.source == 'TILED' else [path]
        d['content'] = [('sha256:' + file_sha256(p)) if os.path.isfile(p) else 'missing:' + os.path.basename(p)
                        for p in paths]
    else:                                           # SEQUENCE, MOVIE, VIEWER: not used by the scene server's parts
        d['content'] = f'{im.source}:{os.path.basename(im.filepath)}'
    return d


def _ramp(r):
    return {'ramp': _rna_values(r), 'elements': [[float(e.position), _plain(e.color)] for e in r.elements]}


def _pointer(v, rna_prop, memo, depth):
    """A node's pointer property as content: images by content, groups by their own digest, ramps and curves by
    their points; any other pointer by its type only."""
    if v is None:
        return None
    t = rna_prop.fixed_type.identifier if rna_prop.fixed_type is not None else type(v).__name__
    if t == 'Image':
        return image_identity(v)
    if t in ('NodeTree', 'ShaderNodeTree'):
        return {'group': group_digest(v, memo, depth + 1)}
    if t == 'ColorRamp':
        return _ramp(v)
    if t == 'CurveMapping':
        return {'map': _rna_values(v), 'curves': [[[_plain(p.location), p.handle_type] for p in c.points]
                                                  for c in v.curves]}
    if t == 'ColorMapping':
        return dict(_rna_values(v), color_ramp=_ramp(v.color_ramp) if v.color_ramp is not None else None)
    if t in ('TexMapping', 'ImageUser'):
        return _rna_values(v)
    if t == 'Object':
        return {'object': v.type, 'matrix_world': [round(float(x), 7) for row in v.matrix_world for x in row]}
    return {'pointer': t}


def describe_tree(nt, memo=None, depth=0):
    """{'nodes': [...], 'links': [...]} of a node tree for digest.material_digest. Per node: its type, label, input
    values, every property of its own type (RNA, so a new Blender's new options are not missed: clamp, factor_mode,
    vector_type, invert, convention, ...), mute, and the content of its pointers; Value/RGB/Normal nodes add their
    output values. Links carry 'muted'/'invalid'. Names never enter."""
    memo = {} if memo is None else memo
    base = _node_base()
    nodes = list(nt.nodes)
    idx = {n.as_pointer(): i for i, n in enumerate(nodes)}
    out = []
    for n in nodes:
        ins = {}
        for k, s in enumerate(n.inputs):
            v = getattr(s, 'default_value', None)
            try:
                v = [float(x) for x in v] if hasattr(v, '__len__') and not isinstance(v, str) else v
            except TypeError:
                v = str(v)
            if isinstance(v, (int, float, bool, str, list)) or v is None:
                ins[f'{k}:{s.identifier}'] = v
        props = {}
        for p in n.bl_rna.properties:
            a = p.identifier
            if a in base or a == 'rna_type' or p.type == 'COLLECTION':
                continue
            try:
                props[a] = _pointer(getattr(n, a), p, memo, depth) if p.type == 'POINTER' else _plain(getattr(n, a))
            except RecursionError:
                raise
            except Exception:                   # noqa: BLE001
                props[a] = '<unreadable>'
        if n.bl_idname in OUTPUT_VALUE_NODES:
            props['outputs'] = {f'{k}:{s.identifier}': _plain(getattr(s, 'default_value', None))
                                for k, s in enumerate(n.outputs)}
        out.append({'type': n.bl_idname, 'label': n.label, 'inputs': ins, 'props': props})
    links = []
    for ln in nt.links:
        row = [idx[ln.from_node.as_pointer()], ln.from_socket.identifier, idx[ln.to_node.as_pointer()],
               ln.to_socket.identifier]
        flags = '+'.join(f for f, on in (('muted', ln.is_muted), ('invalid', not ln.is_valid)) if on)
        if flags:
            row.append(flags)
        links.append(row)
    return {'nodes': out, 'links': links}


def group_digest(tree, memo, depth):
    """The digest of a node group: its nodes, links and interface (socket types, directions and defaults; names never
    enter), memoised per group within one description."""
    key = tree.as_pointer()
    if key in memo:
        return memo[key] or 'recursive group'
    if depth > MAX_GROUP_DEPTH:
        return 'group nested too deep'
    memo[key] = None
    desc = describe_tree(tree, memo, depth)
    items = []
    for it in getattr(tree.interface, 'items_tree', ()):
        items.append(_rna_values(it, skip=('name', 'description', 'select', 'active_index')))
    desc['material'] = {'interface': items}
    memo[key] = DG.material_digest(desc)
    return memo[key]


def describe_material(mat):
    """{'nodes', 'links', 'material'} of a material for digest.material_digest: the node tree (describe_tree) and the
    material's own settings that change a render (displacement method, transparent shadows, the Cycles block ...).
    Names never enter."""
    _node_base()
    if mat is None:
        return {'nodes': [{'type': 'NO_MATERIAL', 'inputs': {}, 'props': {}}], 'links': []}
    settings = _rna_values(mat, skip=_ID_PROPS[0])
    cyc = getattr(mat, 'cycles', None)
    if cyc is not None:
        settings['cycles'] = _rna_values(cyc, skip=('name',))
    nt = mat.node_tree if mat.use_nodes else None
    if nt is None:
        return {'nodes': [{'type': 'NO_NODES', 'inputs': {}, 'props': {}}], 'links': [], 'material': settings}
    desc = describe_tree(nt, {}, 0)
    desc['material'] = settings
    return desc


class Scene:
    """The Blender scene of one episode: the template head, the stage and what the cache built."""

    def __init__(self, opts):
        self.opts = opts
        self.head = self.mfst = self.ctx = self.stage = None
        self.kind = None
        self.tpl_local = None             # the template's own positions per mesh (float32, local), to restore
        self.face_rest_sha = 'template'
        self.face_rest_cm = None          # the neutral rest as written (float32 DNA cm): a pose's way back
        self.rig_info = None
        self.n_frames = 0
        self._grey = None
        self.worker_sha = _sha_file(os.path.abspath(__file__))
        self.mask_source = None           # the animated maps' mask source ('none' once the skin chain built)
        self.skinlib = None               # prim.skinlib.Library, opened at the first skin build
        self.skin_record = None           # the last skin build's record (steps, seconds, names; no map values)
        self.skin_last = None             # Q11: {key, material, attrs, record} of the last full skin build
        self.eyes_memo = {}               # P5: K_iris of the eye material's current iris (prim/eyes_build.py)
        self.eyes_caustics0 = None        # the render scene's caustics_refractive at load (the cornea check)
        self.camera_spec = None           # P4: the camera part's spec (slots, held frame, white balance; prim/camera.py)
        self.env_spec = None              # P4: the env part's spec as built (its body keys the eps seed and the light)
        self.env_dirty = False            # P4: True while a build_env_as has not finished (match: swaps)
        self._bust = self._topo = None    # P4: head_lod0's cut edge per face rest, its topology once (prim/shot.py)
        self._held_memo = None            # P4: the frame one render op resolved (all its views share it; S56)
        self.env_prims = self.env_record = self.env_calls = self.env_body = None     # P3: the last env build

    # ---- template
    def load_template(self, kind, char=None, face_rest=None, lib=None, shape_keys=True, ev=0.0):
        import bpy
        import numpy as np
        module_paths()
        if self.head is not None:
            raise Refusal('a template is loaded already (one per worker)')
        t0 = time.time()
        if kind in ('topo', 'stub'):
            if kind == 'stub' and not self.opts.get('test_stub'):
                raise Refusal('the stub template is for tests only (this worker was not started with --test-stub)')
            if face_rest is None:
                raise Refusal(f'load_template {kind} needs the template face rest (blob 0)')
            self.head = self._topo_head(lib or self.opts['lib'], face_rest, shape_keys, uvs=(kind == 'stub'))
            self.kind = kind
            self.mask_source = 'none'
        elif kind == 'mh':
            import mh_run
            if not char or not os.path.isdir(char):
                raise Refusal(f'no character folder {str(char)[:200]}')
            a = types.SimpleNamespace(char=char)
            self.char = char
            self.mfst, self.head, self.ctx, T0 = mh_run.load_head(a, None)
            self.kind = 'mh'
            self.mask_source = 'converter combined_masks.tga (mh_head.MASK_SOURCE)'
        else:
            raise Refusal(f'template kind {kind!r}: topo or mh')
        for name in MESH_NAMES:
            if name not in self.head.meshes:
                raise Refusal(f'the template has no {name}')
            n = len(self.head.meshes[name].data.vertices)
            if n != MESH_COUNTS[MESH_NAMES.index(name)]:
                raise Refusal(f'{name}: {n} vertices, not the LOD0 count')
        self.tpl_local = {}
        for name in MESH_NAMES:
            me = self.head.meshes[name].data
            co = np.empty(len(me.vertices) * 3, np.float32)
            src = me.shape_keys.reference_key.data if me.shape_keys is not None else me.vertices
            src.foreach_get('co', co)
            self.tpl_local[name] = co.reshape(-1, 3)
        self.stage = self._make_stage(ev)
        self.eyes_memo.clear()
        self.eyes_caustics0 = bool(self.stage.env.cycles.caustics_refractive)
        bpy.context.view_layer.update()
        return {'kind': self.kind, 'seconds': round(time.time() - t0, 2), 'rig': self.head.rig is not None,
                'shape_keys': {n: (self.head.meshes[n].data.shape_keys is not None) for n in MESH_NAMES},
                'modifiers': {n: [m.type for m in self.head.meshes[n].modifiers] for n in MESH_NAMES},
                'frame': self._frame_json(), 'device': self.stage.env.cycles.device,
                'identity_world': self._identity_world()}

    def _topo_head(self, lib, face_rest, shape_keys, uvs=False):
        """The topo head; uvs=True (the stub template, tests only) adds each mesh's per-corner UVs from the npz as
        'DiffuseUV' (the converter's UV map name), so the skin chain can run on it."""
        import bpy
        import numpy as np
        import mh_head
        z = np.load(os.path.join(lib, 'identities', 'topology_lod0.npz'), allow_pickle=False)
        V = to_blender(face_rest)
        meshes = {}
        coll = bpy.context.scene.collection
        for k, name in enumerate(MESH_NAMES):
            fs = np.asarray(z[f'm{k}_face_sizes'], np.int64)
            fv = np.asarray(z[f'm{k}_face_verts'], np.int64)
            P = V[OFFS[k]:OFFS[k + 1]]
            me = bpy.data.meshes.new(f'tpl_{name}')
            st = np.concatenate([[0], np.cumsum(fs)[:-1]])
            faces = [tuple(int(x) for x in fv[s:s + n]) for s, n in zip(st, fs)]
            me.from_pydata(P.astype(np.float64).tolist(), [], faces)
            if uvs:
                cuv = np.ascontiguousarray(z[f'm{k}_corner_uv'], np.float32)
                if cuv.shape != (len(me.loops), 2):
                    raise Refusal(f'{name}: the npz has {cuv.shape[0]} corner UVs for {len(me.loops)} loops')
                uvl = me.uv_layers.new(name='DiffuseUV')
                uvl.data.foreach_set('uv', cuv.ravel())
            me.update()
            me.vertices.foreach_set('co', np.ascontiguousarray(P, np.float32).ravel())
            ob = bpy.data.objects.new(f'tpl_{name}', me)
            coll.objects.link(ob)
            if shape_keys:
                ob.shape_key_add(name='Basis', from_mix=False)
            meshes[name] = ob
        head = mh_head.Head('topo', meshes, None, lambda c: {'set': 0, 'missing': list(c), 'seconds': 0.0},
                            lambda: [], backend='scene_server topo template (no rig, no maps)')
        grey = self.grey()
        for o in meshes.values():
            o.data.materials.clear()
            o.data.materials.append(grey)
        head.info['skin'] = {'maps': {}}
        self.refresh(head)
        return head

    def grey(self):
        import bpy
        if self._grey is not None:
            try:
                self._grey.name                          # X1-real D1: a purged datablock leaves a dead reference
            except ReferenceError:
                self._grey = None
        if self._grey is None:
            m = bpy.data.materials.new('__sw_clay')
            m.use_fake_user = True                       # X1-real D1: purge_orphans (skin build) keeps the P0 override
            m.use_nodes = True
            b = m.node_tree.nodes.get('Principled BSDF')
            if b is not None:
                b.inputs['Base Color'].default_value = (0.5, 0.5, 0.5, 1.0)
                b.inputs['Roughness'].default_value = 0.5
            self._grey = m
        return self._grey

    def _make_stage(self, ev):
        import mh_run
        import photostyle
        dev = self.opts['device']

        class WorkerStage(mh_run.Stage):              # no process-wide monkeypatch (REVIEW1 should-fix 5)
            pass
        a = types.SimpleNamespace(device=dev, spp=TIERS['P1']['spp'], res=TIERS['P1']['res'], threads=0)
        st = WorkerStage(self.head, a, self.opts['out'])
        st.ev = float(ev)                               # REVIEW1 should-fix 19: the EV lives in stage.ev
        photostyle._FACE_GEOM = self.head.frame
        return st

    # ---- face
    def refresh(self, head=None):
        """refresh_head on the current geometry, then the stage's centre and photostyle's face frame (C5.12)."""
        import numpy as np
        head = refresh_head(head or self.head)
        if self.stage is not None:
            import photostyle
            st = self.stage
            L = head.landmarks
            st.ctr, st.eyes = head.frame[0], head.frame[2]
            st.pts = {'face_ctr': head.frame[0], 'nose_tip': None if L.get('nose_tip') is None
                      else np.array(L['nose_tip'])}
            photostyle._FACE_GEOM = head.frame
        self.ctx = None                                  # HeadContext (V0, BVH, Field): rebuilt by the parts (M3)

    def write_face(self, rest_cm):
        """Write a rest (float32 [33845, 3] DNA cm) or None (the template's own face) into the 9 meshes."""
        write_rest(self.head.meshes, rest_cm, fallback_local=self.tpl_local)
        self.face_rest_cm = None if rest_cm is None else rest_cm.copy()
        self.refresh()

    # ---- expression (prim/expr_pose.py). The scene holds the NEUTRAL face; a render with a pose writes the
    # posed positions for its frames only and puts the neutral back, so every part is built on the neutral face.
    def apply_pose(self, posed_cm, mouth=None, wm=None):
        """posed_cm: float32 [33845, 3] DNA cm (the authority's rest + movement), or None: back to the neutral.
        mouth: a caller's prim/mouth_look values for the posed frames (None: the module's own); wm: the rig's
        animated-map weights of the pose (prim/skin_anim; None or {}: the skin as it is)."""
        from prim import expr_pose as XP
        return XP.apply(self, posed_cm, write_rest, mouth=mouth, wm=wm, masks_folder=self.masks_folder(),
                        sha_of=file_sha256)

    def masks_folder(self):
        """The mh template's exported mask files (<char>/dcc/<the one folder>/Masks), or None."""
        char = getattr(self, 'char', None)
        dcc = os.path.join(char, 'dcc') if char else None
        if not dcc or not os.path.isdir(dcc):
            return None
        got = [d for d in sorted(os.listdir(dcc)) if os.path.isdir(os.path.join(dcc, d, 'Masks'))]
        return os.path.join(dcc, got[0], 'Masks') if len(got) == 1 else None

    def _identity_world(self):
        import numpy as np
        return {n: bool(np.allclose(np.array(self.head.meshes[n].matrix_world), np.eye(4), rtol=0, atol=1e-12))
                for n in MESH_NAMES}

    def _frame_json(self):
        c, s, e = self.head.frame
        return {'ctr': [float(x) for x in c], 'span': float(s), 'eyes': [[float(x) for x in v] for v in e]}

    # ---- env (M0: the studio rig placed around the current face centre; P3: the document's env through mh_env)
    def build_env(self, spec):
        if 'rig' not in spec:                     # P3's spec (prim/env.spec_of): {'version', 'world', 'lights'}
            return self.build_env_p3(spec)
        self.env_prims = self.env_record = self.env_calls = self.env_body = None    # stage C review NIT: no P3 state
        import mh_render as R
        if spec.get('rig') != 'studio':
            raise Refusal(f"env rig {spec.get('rig')!r}: M0 builds the studio rig only")
        info = {}
        R.set_lights(self.stage.env, self.stage.ctr, ('studio', float(spec.get('az_offset_deg', 20.0))), info)
        self.rig_info = {'rig': 'studio', 'az_offset_deg': float(spec.get('az_offset_deg', 20.0)),
                         'lights': info.get('lights')}

    # ---- eyes (P5)
    def patterns_dir(self):
        return self.opts.get('patterns') or os.path.join(self.opts['lib'], 'eyes', 'patterns')

    def build_eyes(self, spec):
        from prim import eyes_build as EB
        return EB.build_eyes(self, spec, self.eyes_memo, self.patterns_dir(), file_sha256)

    # ---- hair and brows (R3b: prim/hair_build.py; their tints reach the skin chain through local_tints)
    def build_hair(self, spec):
        from prim import hair_build as HB
        self.hair_record = HB.build_hair(self, spec)
        return self.hair_record

    def build_brows(self, spec):
        from prim import hair_build as HB
        self.brows_record = HB.build_brows(self, spec)
        return self.brows_record

    # ---- env (P3: the document's env through mh_env; build_env dispatches here for a spec without 'rig')
    def _env_process(self):
        """Once per process (_ENV_PROC): the mh_env pin (a miss is a server fault), the drawable manifest at its pin,
        and env_stats' strict frozen mode on the manifest's subset: from then on the stats and maps come
        only from the subset, checked against its pin, and a miss raises; nothing is computed or cached."""
        P = _ENV_PROC
        if 'pin' not in P:
            P['pin'] = mh_env_pin(ROOT, PE.MH_ENV_TREE)
        if not P['pin'][0]:
            raise EnvFault(f'env: {P["pin"][2]}')
        folder = os.path.realpath(self.opts.get('hdri_manifest_dir') or PE.HDRI_MANIFEST_DIR)
        if P.get('manifest_dir', folder) != folder:   # stage C review NIT: one manifest folder per process
            raise EnvFault('env: this worker process holds the drawable manifest of another folder')
        try:
            if 'manifest' not in P:                   # Q24: a stale manifest or subset is refused, never rebuilt
                mfst = HMF.load(os.path.join(folder, PE.HDRI_MANIFEST_NAME), PE.HDRI_MANIFEST_SHA256)
                HMF.check_subset(mfst, folder, maps=True)
                P['manifest'], P['manifest_dir'] = mfst, folder
            if 'strict' not in P:
                p_ = os.path.join(ROOT, 'mh_env')
                if p_ not in sys.path:
                    sys.path.insert(0, p_)
                import env_stats as S
                sub_sha = P['manifest'].subset['sha256']
                S.set_strict(S.load_frozen(os.path.join(folder, HMF.SUBSET_NAME), sub_sha), sub_sha)
                P['strict'] = sub_sha
        except Exception as e:                        # noqa: BLE001 - re-raised as the server fault it is (a
            # ManifestError is a ValueError, which op_materialize would turn into a refusal of the agent's document)
            raise EnvFault(f'env: the drawable manifest, its subset or the strict set: {type(e).__name__}: '
                           f'{str(e)[:300]}') from e
        return P

    def build_env_p3(self, spec, target=None):
        """P3's env step (draft 2 section 4.3) for a spec of prim/env.spec_of (with or without 'part', 'up', 'key'):
        a fresh EnvPrims around `target` (default: the stage's face centre, C5.12) each call, never a reused one (the
        target is frozen at construction; a match render of another face rebuilds), then calls_of(spec) through
        EnvPrims.table(). An HDRI world must be this manifest's row at the spec's md5 and the spec's manifest and subset
        pins: checked before any file is touched (B-12). A refusal of the agent's own values (mh_env's ValueError on a
        light or the grey world) is a Refusal with agent text; a missing file, another md5, a miss in the strict set
        or the pin are server faults (EnvFault, a RuntimeError). Returns the build record (digests only, no pixel values)."""
        # stage C review NIT: neither the M0 rig's state nor a previous P3 build outlives this call (a failed build
        # leaves no env: a meter then refuses 'no env is built')
        self.rig_info = None
        self.env_prims = self.env_record = self.env_calls = self.env_body = None
        body = {k: v for k, v in spec.items() if k not in SPEC_META}
        if body.get('version') != PE.VERSION or set(body) != {'version', 'world', 'lights'}:
            raise Refusal('env: the spec is not prim/env.spec_of\'s form')
        P = self._env_process()
        mfst = P['manifest']
        w = body['world']
        row = None
        if w.get('kind') == 'hdri':                      # the manifest decides before any file is touched (B-12)
            # the pins first (stage C review NIT): a spec made from another manifest is a server fault, whatever row
            if w.get('manifest_sha256') != mfst.sha256 or w.get('subset_sha256') != mfst.subset['sha256']:
                raise EnvFault('env: the spec was made from another manifest than the worker\'s')
            row = mfst.row(w.get('hdri_id'))
            if row is None or row['md5'] != w.get('md5'):
                raise Refusal('env: the spec names an HDRI that is not a row of this server\'s manifest',
                              PE.unknown_hdri_text(w.get('hdri_id') if isinstance(w.get('hdri_id'), str) else ''))
        elif w.get('kind') != 'grey':
            raise Refusal('env: the spec\'s world is neither an HDRI nor grey')
        module_paths()
        p_ = os.path.join(ROOT, 'mh_env')
        if p_ not in sys.path:
            sys.path.insert(0, p_)
        import env_prims as EP
        import env_stats as S
        tgt = self.stage.ctr if target is None else target
        tgt = tuple(float(x) for x in tgt)
        prims = EP.EnvPrims(self.stage.env, target=tgt)
        table = prims.table()
        steps, calls = [], []
        t_all = time.time()
        for c in PE.calls_of(body):
            args = dict(c['args'])
            t0 = time.time()
            try:
                table[c['tool']](**args)
            except (S.StrictFrozenError, FileNotFoundError, OSError) as e:
                raise EnvFault(f'env: {c["tool"]}: {type(e).__name__} (a server fault: the subset, the file or '
                               f'its md5)') from e
            except ValueError as e:
                if c['tool'] == 'env.hdri':              # the file's md5 or Poly Haven's manifest: never the agent's
                    raise EnvFault(f'env: env.hdri: the file is not the row\'s ({type(e).__name__})') from e
                raise Refusal(f'env: {c["tool"]}: {e}'[:400], _env_agent_text(c['tool'], e)) from e
            calls.append({'tool': c['tool'], 'args': args})
            steps.append({'tool': c['tool'], 's': round(time.time() - t0, 3)})
        t0 = time.time()
        try:                                             # section 4.4: the light check, as the meter will run it
            names = prims.scene_lights_check()
        except ValueError as e:
            raise Refusal(f'env: the light check refused the built env: {e}'[:400], LIGHT_CHECK_TEXT) from e
        steps.append({'tool': 'scene_lights_check', 's': round(time.time() - t0, 3)})
        st = prims.state
        rec = {'spec_sha256': PE.env_spec_sha256(body), 'target': [round(x, 9) for x in tgt],
               'lights_check': len(names),
               'world': {'kind': w['kind'], 'digest': _canon_sha(st['world']['render_state']),
                         'md5': st['world'].get('md5'), 'subset_entry_sha256': None if row is None
                         else row['entry_sha256']},
               'lights': {L['object']: _canon_sha(L['render_state']) for L in st['lights']},
               'steps': steps, 'seconds': round(time.time() - t_all, 3), 'n_calls': len(calls)}
        self.env_prims, self.env_record, self.env_calls, self.env_body = prims, rec, calls, body
        return rec

    def env_meter(self, cam_yaw, cam_pitch, eps):
        """stage_meter's env half (draft 2 section 4.5): prim/env.meter on the EnvPrims of the last env build. The
        meter runs mh_env's light check first: a refusal or a 'cannot check' is a Refusal with LIGHT_CHECK_TEXT."""
        if getattr(self, 'env_prims', None) is None:
            raise Refusal('env: no env is built (materialize env first)')
        try:
            return PE.meter(self.env_prims, cam_yaw, cam_pitch, eps)
        except ValueError as e:
            raise Refusal(f'env: the meter refused: {e}'[:400], LIGHT_CHECK_TEXT) from e

    def env_replay(self, ev, eps, cam_yaw, cam_pitch, ev_meter, ev_clipped):
        """Replay: the recorded EV is set and never metered (camera_exposure with ev; the light check still runs); the
        recorded ev_meter and ev_clipped pass through (stage C review SHOULD 1)."""
        if getattr(self, 'env_prims', None) is None:
            raise Refusal('env: no env is built (materialize env first)')
        try:
            return PE.replay(self.env_prims, ev, eps, cam_yaw, cam_pitch, ev_meter, ev_clipped)
        except ValueError as e:
            raise Refusal(f'env: the replay refused: {e}'[:400], LIGHT_CHECK_TEXT) from e

    def env_shot_fields(self, metered):
        """The env fields of the shot record (draft 2 section 4.6; P4 writes the record) from the last env build and
        a meter (or replay) result. mh_env_commit is PE.MH_ENV_COMMIT on every host (stage C review MUST 1: the pin is
        the tree, which a build passed)."""
        if getattr(self, 'env_prims', None) is None:
            raise Refusal('env: no env is built (materialize env first)')
        P = _ENV_PROC
        return PE.shot_fields(self.env_spec_body(), self.env_prims.state, metered, P['manifest'], PE.MH_ENV_COMMIT)

    def env_spec_body(self):
        return getattr(self, 'env_body', None)

    # ---- evaluation
    def eval_local(self, armature=True):
        """{name: float32 [n, 3]} evaluated LOCAL positions (what the depsgraph gives Cycles, before matrix_world)."""
        return eval_local(self.head.meshes, armature=armature)

    # ---- render
    def build_env_as(self, spec):
        """The worker's one env build step (build_env; P3's stage C runs calls_of(spec) behind the same entry) and the
        spec it was built from. A match render builds a reference's env through this and the document's back."""
        self.env_dirty = True
        self.build_env(spec)
        self.env_spec = dict(spec)
        self.env_dirty = False

    def render(self, tier, view, path, face_key, parts, match=None):
        """One view (P4: S56 held frame, S62 floor, S65 meter, S58 white balance, S64 clip shares, the record).
        match: a reference record's shot fields (match:<ref id>): the reference's env is built from its
        env_spec (skipped when equal to this scene's), the view renders under its camera, EV and white balance (never
        metered or framed again), and the document's env is rebuilt before this returns."""
        own = self.env_spec
        swap = match is not None and match['env_spec'] != own
        if swap:
            self.build_env_as(match['env_spec'])
        try:
            return self._render(tier, view, path, face_key, parts, match)
        finally:
            if swap:
                self.build_env_as(own)

    def _render(self, tier, view, path, face_key, parts, match):
        import bpy
        import numpy as np
        from prim import camera as PC
        from prim import shot as SH
        T = TIERS[tier]
        st = self.stage
        env = st.env
        c, r = env.cycles, env.render
        cspec = self.camera_spec
        if cspec is None:
            raise Refusal('render: the camera part is not built (materialize first)')
        cs = cspec['slots']
        replay = match if match is not None else cspec.get('replay')
        d = dict(replay['view_dir']) if replay is not None else PC.view_dir(cs, view)
        held = cspec.get('held')
        resolved = held is None
        if replay is not None:
            held = replay['held']
        elif held is None:
            if self._held_memo is None:
                self._held_memo = SH.resolve_held(self, cs)
            held = self._held_memo
        spec = PC.photostyle_spec(cs, d)
        aw, ah = (int(x) for x in PC.ASPECT.split(':'))
        H = int(T['res'])
        W = int(round(H * aw / ah)) // 2 * 2
        fl = (held.get('floors') or {}).get(view)
        f_applied, floor_rec = PC.floor_record(cs['face_frac'], fl, cspec['hdri_shot'], H, cspec['policy'])
        spec['face_frac'] = f_applied
        if replay is not None:
            dist = SH.replay_camera(env, replay, T['res'])
            spec = dict(replay['camera']['spec'])
        else:
            _cam, dist = SH.place_camera(env, spec, T['res'], held)
            env.camera.data.dof.use_dof = bool(cs['dof']) and tier != 'P0'
        st.look()
        seed = PC.eps_seed(d, self.env_spec)
        ex = SH.exposure(self, d, cs, seed, replay)
        env.view_settings.exposure = float(ex['ev'])
        wb = replay['wb'] if replay is not None else cspec['wb']
        wbb = SH.white_balance(self, wb)
        c.samples = int(T['spp'])
        c.use_adaptive_sampling = bool(T['adaptive'])
        c.use_denoising = bool(T['denoise'])
        if T['denoise']:
            c.denoiser, c.denoising_input_passes, c.denoising_prefilter = 'OPENIMAGEDENOISE', 'RGB_ALBEDO_NORMAL', \
                'ACCURATE'
            if hasattr(c, 'denoising_use_gpu'):
                c.denoising_use_gpu = (c.device == 'GPU')
        ims = r.image_settings
        ims.media_type, ims.file_format, ims.color_mode, ims.color_depth = 'IMAGE', 'PNG', 'RGB', '8'
        r.filepath = path
        vl = env.view_layers[0]
        hidden = []
        if T['clay']:
            vl.material_override = self.grey()
            for n in P0_HIDDEN:
                o = self.head.meshes.get(n)
                if o is not None and not o.hide_render:
                    o.hide_render = True
                    hidden.append(o)
        try:
            t = time.time()
            try:
                bpy.ops.render.render(write_still=True, scene=env.name)
            except RuntimeError as e:                    # the renderer itself failed (GPU memory): retryable
                raise InfraFault('render', e)
            secs = time.time() - t
        finally:
            vl.material_override = None
            for o in hidden:
                o.hide_render = False
        if not os.path.isfile(path):
            raise RuntimeError(f'the render wrote no file at {path}')
        self.n_frames += 1
        n_in, n_vis = SH.edge_in_frame(self, held, spec, W, H, float(spec['face_frac']))
        shot = self.shot_record(tier, view, spec, dist, face_key, parts, path)
        cam = shot['camera']
        nose = self.head.landmarks.get('nose_tip')
        shot.update({
            'version': PC.RECORD_VERSION, 'view_dir': d, 'held': held, 'resolved': resolved and replay is None,
            'replayed': replay is not None and match is None, 'matched': match is not None,
            'camera10': SH.camera10(cam), 'slots': dict(cs),
            'face_frac_asked': float(cs['face_frac']), 'face_frac_applied': float(spec['face_frac']),
            'bust_edge': dict(floor_rec, samples_in_frame=n_in, samples_visible=n_vis, edge_in_frame=n_vis > 0,
                              mesh='current', floor_mesh='held'),
            'projection': SH.projection(env, held, None if nose is None else np.array(nose, np.float64)),
            'ev': float(ex['ev']), 'ev_meter': ex['ev_meter'], 'eps': ex['eps'], 'ev_offset': ex['ev_offset'],
            'ev_clipped': ex['ev_clipped'], 'metered': ex['metered'], 'face_box': ex['face_box'],
            'wb': dict(wb), 'kelvin_applied': wb['kelvin_applied'], 'reference_k': wb['reference_k'],
            'blender_temperature_k': wbb['blender_temperature_k'], 'blender_tint': wbb['blender_tint'],
            'numpy_blender': SH.numpy_blender()})
        shot['shot_key'] = PC.shot_key(d, cam, shot['light'], wb, shot['ev'])
        shot['render_s'] = round(secs, 3)
        return {'path': path, 'size': [int(r.resolution_x), int(r.resolution_y)], 'shot': shot}

    def _face_box(self):
        """Projected box (pixels, origin top-left) of the face landmarks in the current camera."""
        import numpy as np
        from bpy_extras.object_utils import world_to_camera_view
        from mathutils import Vector
        env = self.stage.env
        env.view_layers[0].update()                      # X1-real D2: the camera lives in the env scene (cam_info)
        L = self.head.landmarks
        pts = [v for k, v in L.items() if v is not None and k in ('eye_plus_x', 'eye_minus_x', 'nose_tip', 'chin',
                                                                  'brow_top', 'cheek_key_side', 'face_ctr')]
        W, H = env.render.resolution_x, env.render.resolution_y
        xy = []
        for p in pts:
            q = world_to_camera_view(env, env.camera, Vector([float(x) for x in p]))
            xy.append((q.x * W, (1.0 - q.y) * H))
        if not xy:
            return None
        a = np.array(xy)
        return [round(float(a[:, 0].min()), 2), round(float(a[:, 1].min()), 2), round(float(a[:, 0].max()), 2),
                round(float(a[:, 1].max()), 2)]

    def shot_record(self, tier, view, spec, dist, face_key, parts, path):
        """S39 base shot record (P4: the exact camera, the landmark box, the S64 clip shares; render() adds the rest)."""
        import bpy
        from prim import camera as PC
        from prim import shot as SH
        env = self.stage.env
        c = env.cycles
        camera = SH.camera_dict(env, spec, dist)
        box = self._face_box()
        clip = SH.clip_shares(path, box)
        eb = PC.env_body(self.env_spec)
        light = eb if 'world' in eb else {'rig': self.rig_info, 'world': 0.35}
        env_spec = json.loads(json.dumps(self.env_spec))     # the spec this frame's env was built from (match:)
        shot = {'version': PC.RECORD_VERSION, 'view': view, 'tier': tier,
                'res': [int(env.render.resolution_x), int(env.render.resolution_y)], 'spp': int(c.samples),
                'adaptive_threshold': float(c.adaptive_threshold) if c.use_adaptive_sampling else None,
                'denoiser': c.denoiser if c.use_denoising else None, 'seed': int(c.seed),
                'clay': bool(TIERS[tier]['clay']), 'face_px_box': box, 'camera': camera, 'light': light,
                'colour_model': PC.COLOUR_MODEL, **clip,
                'mask_source': self.mask_source,                     # 'none' once the skin chain built (tier 1, S40)
                'render_build': {'blender': bpy.app.version_string,
                                 'build_hash': (bpy.app.build_hash.decode() if isinstance(bpy.app.build_hash, bytes)
                                                else str(bpy.app.build_hash)),
                                 'device': c.device, 'worker': VERSION, 'worker_sha256': self.worker_sha},
                'face_key': face_key, 'parts': parts, 'template': self.kind,
                'env_spec': env_spec, 'env_spec_sha256': PC.env_spec_sha256(env_spec)}
        if getattr(self, 'env_prims', None) is not None:    # P3's rebase: the lights this frame's P3 env build made
            shot['n_lights_built'] = len(self.env_prims.state['lights'])     # (P12's light group; never on the M0 rig)
        return shot

    # ---- skin (P6: the skin chain)
    def build_skin(self, spec, records):
        """One fresh skin chain (prim/skin_build.py) for a checked skin spec and its verified tint records."""
        from prim import skin_build
        from prim import skinlib
        if self.skinlib is None:
            self.skinlib = skinlib.Library(os.path.join(self.opts['lib'], 'skins2k'), sha_fn=file_sha256)
        boxes = None
        try:
            if spec['redness']:
                boxes, h = skinlib.redness_table()
                if h != spec['regions']:
                    raise Refusal('materialize skin: the redness region table is not the spec\'s (regions sha256)')
            self.skin_record = None
            # Q11: the cheap face-dependent input first (the albedo pick, then the memoised albedo); when everything
            # the chain reads equals the last full build's, and the material and tint attributes are still exactly
            # what that build left, the built material is kept (a fresh chain would rebuild it byte for byte)
            t = time.perf_counter()
            s = self.skinlib.get(spec['index'], spec['tone'])
            if s.spec_fields() != {'set': spec['set'], 'roughness_base': spec['roughness_base']}:
                raise Refusal('materialize skin: the skin library changed between the spec and the build')
            alb = skin_build.albedo(self, spec, s.mh_skin_maps())
            key = skin_build.chain_key(spec, records, alb)
            t_in = round(time.perf_counter() - t, 4)
            last = self.skin_last
            self.skin_last = None
            if (key is not None and last is not None and last['key'] == key and self.mask_source == 'none' and
                    self.head.skin_material is not None and self.head.skin_material.name == last['name'] and
                    skin_build.tint_attr_digests(self.head.head) == last['attrs'] and
                    DG.material_digest(describe_material(self.head.skin_material)) == last['material']):
                if self.stage is not None:
                    self.stage.alb = alb
                self.skin_last = last
                self.skin_record = dict(last['record'], steps=[], reused=True,
                                        seconds={'inputs': t_in, 'total': round(time.perf_counter() - t, 4)})
                return self.skin_record
            rec = skin_build.build(self, spec, records, self.skinlib, boxes, cid=self.kind or 'stub', alb=alb)
            rec['seconds']['inputs'] = t_in
            rec['reused'] = False
            if key is not None:
                t = time.perf_counter()
                self.skin_last = {'key': key, 'name': self.head.skin_material.name, 'record': rec,
                                  'attrs': skin_build.tint_attr_digests(self.head.head),
                                  'material': DG.material_digest(describe_material(self.head.skin_material))}
                rec['seconds']['digest'] = round(time.perf_counter() - t, 4)
            self.skin_record = rec
            return self.skin_record
        except (skinlib.SkinLibError, skin_build.SkinBuildError, ValueError) as e:
            raise Refusal(f'materialize skin: {str(e)[:400]}')

    def digests(self):
        from prim import skin_build
        from prim import eyes_build as EB
        meshes, _ = self.eval_local(armature=True)
        mats = {}
        for name in MESH_NAMES:
            ob = self.head.meshes[name]
            mats[name] = [DG.material_digest(describe_material(s.material)) for s in ob.material_slots]
        return {'meshes': DG.mesh_digest(meshes), 'per_mesh': {n: DG.mesh_digest({n: v}) for n, v in meshes.items()},
                'materials': mats, 'tint_attrs': skin_build.tint_attr_digests(self.head.head),   # Q30
                'mask_source': self.mask_source, 'eyes_state': EB.eyes_state(self)[0]}            # P5


# ============================================================================================ spec checks
def _hex64(x):
    return isinstance(x, str) and len(x) == 64 and all(c in '0123456789abcdef' for c in x)


def _finite_real(x, lo, hi):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x and lo <= x <= hi


def _face_source(v):
    """None (a start face, or the template's) or the library face {library, id, sha256} (M1 item 1)."""
    return v is None or (isinstance(v, dict) and set(v) == {'library', 'id', 'sha256'} and
                         all(isinstance(v[k], str) and 0 < len(v[k]) <= 40 for k in ('library', 'id')) and
                         _hex64(v['sha256']))


def _vec(v, n):
    return isinstance(v, list) and len(v) == n and all(_finite_real(x, -1e3, 1e3) for x in v)


def _held_ok(v):
    """P4 (S56): a held frame the authority sends back: ctr, span, eyes, the five views' floors, the face rest."""
    if not (isinstance(v, dict) and set(v) == {'ctr', 'span', 'eyes', 'floors', 'face_rest_sha'}):
        return False
    fl = v['floors']
    return (_vec(v['ctr'], 3) and _finite_real(v['span'], 0.01, 1.0) and isinstance(v['eyes'], list)
            and len(v['eyes']) == 2 and all(_vec(e, 3) for e in v['eyes']) and isinstance(fl, dict)
            and sorted(fl) == sorted(VIEW_YAW)
            and all(isinstance(x, dict) and set(x) == {'floor', 'floor_cons'} and
                    all(_finite_real(x[k], 0.0, 1e6) for k in x) for x in fl.values())
            and (v['face_rest_sha'] == 'template' or _hex64(v['face_rest_sha'])))


def _wb_ok(v):
    """P4 (S58): the authority's clamp (prim/camera.wb_of)."""
    if not (isinstance(v, dict) and set(v) == {'kelvin_asked', 'kelvin_applied', 'kelvin_clamped', 'reference_k',
                                                'valid_kelvin', 'tint_offset'}):
        return False
    return ((v['kelvin_applied'] is None or _finite_real(v['kelvin_applied'], 1800.0, 50000.0))
            and _finite_real(v['reference_k'], 2000.0, 100000.0) and _finite_real(v['tint_offset'], -20.0, 20.0)
            and isinstance(v['kelvin_clamped'], bool))


def _match_view(v):
    return isinstance(v, str) and v.startswith('match:') and re.fullmatch(r'[A-Za-z0-9_]{1,40}', v[6:]) is not None


def _match_ok(v):
    """P4 (match:<ref id>): a reference record's camera, held frame, white balance, EV, direction and env spec (the
    env spec passes the env part's own field checks and its sha256 is P3's canonical form's)."""
    if not (_replay_ok(v) and {'view_dir', 'env_spec', 'env_spec_sha256'} <= set(v)):
        return False
    d, es = v['view_dir'], v['env_spec']
    if not (isinstance(d, dict) and set(d) == {'yaw', 'pitch', 'roll'} and
            all(_finite_real(d[k], -360.0, 360.0) for k in d)):
        return False
    fields = SPEC_FIELDS_ENV_P3 if (isinstance(es, dict) and 'rig' not in es and 'version' in es) else SPEC_FIELDS['env']
    if not isinstance(es, dict) or set(es) != set(fields) or not all(ok(es[k]) for k, ok in fields.items()):
        return False
    try:
        return PC.env_spec_sha256(es) == v['env_spec_sha256']
    except (TypeError, ValueError):
        return False


def _replay_ok(v):
    """P4 (shot.record replay): a record's camera, held frame, white balance and EV."""
    if not (isinstance(v, dict) and {'camera', 'held', 'wb', 'ev'} <= set(v)):
        return False
    cam = v['camera']
    return (isinstance(cam, dict) and _vec(cam.get('location'), 3) and _vec(cam.get('rotation_euler'), 3)
            and _finite_real(cam.get('lens_mm'), 1.0, 1000.0) and _held_ok(v['held']) and _wb_ok(v['wb'])
            and _finite_real(v['ev'], -20.0, 20.0))


# the fields and value checks of each part spec the worker builds (M0 review NOTE: float('nan') passed az_offset_deg)
SPEC_FIELDS = {
    'face': {'template': lambda v: isinstance(v, str) and 0 < len(v) <= 200,
             'rest_sha256': lambda v: v is None or _hex64(v), 'source': _face_source},
    'env': {'rig': lambda v: v == 'studio', 'az_offset_deg': lambda v: _finite_real(v, -360.0, 360.0)},
    'camera': {'version': lambda v: v == PC.VERSION, 'slots': lambda v: PC.check_slots(v) is None,
               'held': lambda v: v is None or _held_ok(v), 'wb': lambda v: _wb_ok(v),
               'hdri_shot': lambda v: isinstance(v, bool), 'policy': lambda v: v in PC.FLOOR_POLICIES,
               'replay': lambda v: v is None or _replay_ok(v)},
    'eyes': E.SPEC_FIELDS,                                   # P5: prim/eyes.py
    'hair': HR.SPEC_FIELDS,                                  # R3b: prim/hair.py
    'brows': HR.BROWS_SPEC_FIELDS,
    'skin': SKS.FIELDS,                                       # P6: prim/skinspec.py
}
# P3: the env spec of prim/env.spec_of (a world and the lights; build_env_as checks every value again through mh_env)
SPEC_FIELDS_ENV_P3 = {'version': lambda v: v == PE.VERSION,
                      'world': lambda v: isinstance(v, dict) and v.get('kind') in ('hdri', 'grey'),
                      'lights': lambda v: isinstance(v, list) and len(v) <= PE.MAX_LIGHTS and
                      all(isinstance(x, dict) for x in v)}
SPEC_META = ('part', 'up', 'key')
SPEC_CROSS = {'eyes': E.spec_cross_problem, 'hair': HR.spec_cross_problem}     # checks across a spec's fields


def spec_problems(order, cache):
    """None, or the first problem of a materialize's part specs: unknown or missing fields, a value of the wrong type
    or range, and upstream keys ('up') that are missing (cache.with_keys gives None for a part it was not sent) or
    differ from the upstream part this materialize leaves built. An upstream key ABSENT (a part the document does not
    have, cache.py Q9) matches only a part this worker holds none of."""
    keys = {p: s.get('key') for p, s in order}
    for p, s in order:
        fields = SPEC_FIELDS_ENV_P3 if (p == 'env' and 'rig' not in s and 'version' in s) else SPEC_FIELDS.get(p)
        if fields is None:
            return f'materialize: part {p} has no spec check on this worker'
        extra = sorted(set(s) - set(fields) - set(SPEC_META))
        if extra:
            return f'materialize: part {p}: unknown spec fields {extra[:4]}'
        for k, ok in fields.items():
            if k not in s or not ok(s[k]):
                return f'materialize: part {p}: spec field {k} is missing or not valid'
        if p == 'skin':
            bad = SKS.spec_problem(s)
            if bad:
                return f'materialize: {bad}'
        cross = SPEC_CROSS.get(p)
        if cross is not None and cross(s):
            return cross(s)
        up = s.get('up')
        if not isinstance(up, dict) or sorted(up) != sorted(C.DEPENDS[p]):
            return f'materialize: part {p}: upstream keys must name {list(C.DEPENDS[p])}'
        for u, k in sorted(up.items()):
            if k is None:
                return f'materialize: part {p} needs part {u}, which is not built (its upstream key is None)'
            if k != (keys[u] if u in keys else cache.upkey(u)):       # ABSENT: the worker holds none of u
                return f'materialize: part {p} was derived from another {u} than the one this worker holds'
    return None


# ============================================================================================ the request loop
class Worker:
    def __init__(self, opts):
        self.opts = opts
        self.cache = C.PartCache()
        self.scene = Scene(opts)
        self.episode = None
        self.served = False
        self.closing = False
        self.n_out = 0
        # R3b pool (the coordinator's ruling: one Blender per batch, the template loaded once): a worker
        # started with --pool serves one connection after another; 'close' releases it (the scene and the part cache
        # stay: materialize rebuilds exactly the parts whose key changed), and the template is loaded once.
        self.pool = bool(opts.get('pool'))
        self.released = False
        self.tpl_key = self.tpl_reply = None
        self.uses = 0
        self.ops = {'hello': self.op_hello, 'begin': self.op_begin, 'load_template': self.op_load_template,
                    'materialize': self.op_materialize, 'render': self.op_render, 'eval_mesh': self.op_eval_mesh,
                    'digests': self.op_digests, 'stats': self.op_stats, 'end': self.op_end, 'close': self.op_close,
                    'configure': self.op_configure}

    def dispatch(self, msg, blobs):
        op = msg.get('op')
        if not isinstance(op, str) or op not in self.ops:
            raise Refusal(f'unknown op {str(op)[:40]!r}')
        if op not in ('hello', 'begin', 'stats', 'close') and self.episode is None:
            raise Refusal(f'{op}: no episode (begin first)')
        args = {k: v for k, v in msg.items() if k not in ('op', 'id', 'blobs')}
        return self.ops[op](blobs, **args)

    # ---- ops
    def op_hello(self, blobs):
        import numpy as np
        try:
            import bpy
            bl = bpy.app.version_string
        except ImportError:
            bl = None
        return {'worker': VERSION, 'pid': os.getpid(), 'blender': bl, 'python': sys.version.split()[0],
                'numpy': np.__version__, 'episode': self.episode, 'raw_dir': self.opts.get('raw'),
                'env_keys': sorted(os.environ)}, []

    def op_begin(self, blobs, episode=None):
        if self.served and not self.pool:
            raise Refusal(f'this worker already serves episode {self.episode!r}: a worker serves one episode and is '
                          f'never reused (S30)')
        if not isinstance(episode, str) or not 0 < len(episode) <= 64:
            raise Refusal('begin needs an episode label (1-64 characters)')
        self.served, self.episode = True, episode
        return {'episode': episode}, []

    def op_load_template(self, blobs, kind=None, char=None, lib=None, shape_keys=True, ev=0.0, blob=None):
        import numpy as np
        if kind == 'stub' and not self.opts.get('test_stub'):          # P6 Q27: production can never select it
            raise Refusal('the stub template is for tests only (this worker was not started with --test-stub)')
        rest = None
        if blob is not None:
            if not isinstance(blob, int) or not 0 <= blob < len(blobs) or len(blobs[blob]) != NV * 12:
                raise Refusal('load_template: blob must be one float32 rest of 33,845 x 3')
            rest = np.frombuffer(blobs[blob], '<f4').reshape(-1, 3).copy()
        if lib is not None and not isinstance(lib, str):
            raise Refusal('lib is a path')
        ev = float(ev) if isinstance(ev, (int, float)) and not isinstance(ev, bool) else 0.0
        if self.pool:                                    # R3b pool: once per worker; the same template again is a no-op
            key = _canon_sha([kind, char, lib, bool(shape_keys), ev,
                              None if rest is None else hashlib.sha256(rest.tobytes()).hexdigest()])
            if self.tpl_key is not None:
                if key != self.tpl_key:
                    raise Refusal('this pooled worker holds another template')
                return json.loads(json.dumps(self.tpl_reply)), []
            out = self.scene.load_template(kind, char=char, face_rest=rest, lib=lib, shape_keys=bool(shape_keys), ev=ev)
            self.tpl_key, self.tpl_reply = key, json.loads(json.dumps(out))
            return out, []
        return self.scene.load_template(kind, char=char, face_rest=rest, lib=lib, shape_keys=bool(shape_keys),
                                        ev=ev), []

    def op_materialize(self, blobs, specs=None, blob_of=None, tints=None):
        import numpy as np
        if self.scene.head is None:
            raise Refusal('materialize: no template loaded')
        if not isinstance(specs, list) or not all(isinstance(s, dict) for s in specs):
            raise Refusal('materialize: specs is a list of part specs')
        blob_of = blob_of if isinstance(blob_of, dict) else {}
        order = [(s.get('part'), s) for s in specs]
        for p, s in order:
            if p not in C.PARTS:
                raise Refusal(f'materialize: unknown part {str(p)[:32]!r}')
            if p not in BUILT:
                raise Refusal(f'materialize: part {p} is not built by this worker ({", ".join(BUILT)})')
        if [p for p, _ in order] != sorted((p for p, _ in order), key=C.PARTS.index):
            raise Refusal('materialize: parts out of the fixed order (C4)')
        bad = spec_problems(order, self.cache)              # before any part is touched
        if bad:
            raise Refusal(bad)
        skin = dict(order).get('skin')                     # review NIT 11: no tint input without its skin spec
        tnames = {k for k in blob_of if isinstance(k, str) and k.startswith('tint:')}
        if skin is None and (tints is not None or tnames):
            raise Refusal('materialize: tint records are sent only with a skin spec')
        if skin is not None and tnames - SKS.tint_blob_names(skin.get('tints') or []):
            raise Refusal('materialize: blob_of names a tint array no skin spec entry has')
        rest = {}

        def build(part, spec):
            if part == 'face':
                want = spec.get('rest_sha256')
                if want is None:
                    self.scene.write_face(None)
                else:
                    i = blob_of.get('face')
                    if not isinstance(i, int) or not 0 <= i < len(blobs) or len(blobs[i]) != NV * 12:
                        raise Refusal('materialize face: the rest blob is missing or not 33,845 x 3 float32')
                    if hashlib.sha256(blobs[i]).hexdigest() != want:
                        raise Refusal('materialize face: the rest blob is not the spec\'s rest (sha256)')
                    self.scene.write_face(np.frombuffer(blobs[i], '<f4').reshape(-1, 3))
                self.scene.face_rest_sha = want or 'template'
                rest['face'] = want
            elif part == 'eyes':
                self.scene.build_eyes(spec)
            elif part == 'hair':
                self.scene.build_hair(spec)
            elif part == 'brows':
                self.scene.build_brows(spec)
            elif part == 'skin':
                from prim import looks as LK
                try:
                    recs = SKS.tint_unwire(spec['tints'], tints if tints is not None else [], blobs, blob_of,
                                           nv=len(self.scene.head.head.data.vertices))
                    if not recs:                      # R3b: the tints of the hair and brows this worker built
                        from prim import hair_build as HB
                        recs = HB.local_tints(self.scene, spec['up'])
                    LK.check_current(recs, {u: spec['up'].get(u) for u in ('hair', 'brows', 'beard')})   # Q31
                except LK.TintError as e:
                    raise Refusal(f'materialize skin: {str(e)[:300]}')
                self.scene.build_skin(spec, recs)
            elif part == 'env':
                self.scene.build_env_as({k: v for k, v in spec.items() if k not in SPEC_META})
            elif part == 'camera':                    # P4: kept; the render resolves it (S56)
                self.scene.camera_spec = {k: v for k, v in spec.items() if k not in SPEC_META}
        t = time.time()
        try:
            built = self.cache.materialize(order, build)
        except Refusal:
            raise
        except ValueError as e:
            raise Refusal(f'materialize: {e}')
        out = {'built': built, 'seconds': round(time.time() - t, 3), 'parts': self.cache.report()}
        if 'skin' in built:
            out['skin'] = self.scene.skin_record
        if 'hair' in built:
            out['hair'] = getattr(self.scene, 'hair_record', None)
        if 'brows' in built:
            out['brows'] = getattr(self.scene, 'brows_record', None)
        return out, []

    def op_render(self, blobs, tier=None, views=None, out_dir=None, match=None, pose=None):
        if tier not in TIERS:
            raise Refusal(f'render: tier {str(tier)[:8]!r}')
        match = {} if match is None else match
        if not isinstance(match, dict) or not all(_match_view(k) and _match_ok(m) for k, m in match.items()):
            raise Refusal('render: match maps match:<ref id> views to a reference record\'s shot fields')
        if not isinstance(views, list) or not 1 <= len(views) <= 8 or \
                any(not isinstance(v, str) or (v not in VIEW_YAW and v not in match) for v in views):
            raise Refusal(f'render: views is a list of 1-8 of {", ".join(VIEW_YAW)} and match:<ref id> (with match)')
        raw = self.opts.get('raw')                        # M0 review SHOULD: renders go to the worker's own directory
        if not isinstance(raw, str) or not wire.private_dir_ok(raw):
            raise Refusal('render: this worker has no render directory of its own')
        if out_dir is not None and (not isinstance(out_dir, str) or
                                    os.path.realpath(out_dir) != os.path.realpath(raw)):
            raise Refusal('render: out_dir must be the worker\'s own render directory (hello names it)')
        out_dir = raw
        # P5 Q6 (20:50): a failed (UNKNOWN) build is never rendered, on any part; P6's held-part check refuses it
        for p in C.PARTS:                                 # review S4: every held part is OK (skin included)
            st = self.cache.status(p)
            if st != C.OK and (p in C.M0_PARTS or st != C.EMPTY):
                raise Refusal(f'render: part {p} is {st} (materialize first)')
        if self.n_out + len(views) > 4096:
            raise Refusal('render: this worker rendered its maximum')
        parts = {p: self.cache.key(p) for p in C.PARTS if self.cache.key(p)}
        self.scene._held_memo = None                     # P4: one resolution per render op (S56)
        posed = None
        if pose is not None:                              # expression: {'key', 'sha256', 'blob', 'pose'} + the blob
            i = pose.get('blob') if isinstance(pose, dict) else None
            if not isinstance(i, int) or not 0 <= i < len(blobs) or len(blobs[i]) != NV * 12 or \
                    not isinstance(pose.get('key'), str) or not isinstance(pose.get('pose'), dict):
                raise Refusal('render: the pose blob is missing or not 33,845 x 3 float32')
            if hashlib.sha256(blobs[i]).hexdigest() != pose.get('sha256'):
                raise Refusal('render: the pose blob is not the pose\'s (sha256)')
            if self.scene.face_rest_cm is None:
                raise Refusal('render: a pose needs a face written from a rest (not the template\'s own face)')
            import numpy as np
            posed = np.frombuffer(blobs[i], '<f4').reshape(-1, 3)
        try:
            if posed is not None:
                mouth = pose.get('mouth')
                if mouth is not None and not isinstance(mouth, dict):
                    raise Refusal('render: the pose\'s mouth values are not a table')
                try:
                    self.pose_record = dict(self.scene.apply_pose(posed, mouth, pose.get('wm')), key=pose['key'],
                                            pose=pose['pose'])
                except ValueError as e:
                    raise Refusal(f'render: {str(e)[:120]}') from None
            return self._render_views(tier, views, out_dir, match, parts, posed is not None)
        finally:
            if posed is not None:
                self.scene.apply_pose(None)

    def _render_views(self, tier, views, out_dir, match, parts, posed):
        files = []
        for v in views:
            self.n_out += 1
            path = os.path.join(out_dir, f'w{self.n_out:04d}_{tier}_{re.sub(r"[^A-Za-z0-9_]", "_", v)}.png')
            try:
                f = self.scene.render(tier, v, path, self.cache.key('face'), parts, match=match.get(v))
                if posed:                         # a neutral frame's record is unchanged (no key)
                    f['shot']['expression'] = dict(self.pose_record)
                files.append(f)
            except BaseException:
                if getattr(self.scene, 'env_dirty', False):   # a match left another env built: rebuild it next time
                    self.cache.fail('env')
                raise
        return {'files': files}, []

    def op_eval_mesh(self, blobs, armature=True):
        import numpy as np
        if self.scene.head is None:
            raise Refusal('eval_mesh: no template loaded')
        meshes, n_off = self.scene.eval_local(armature=bool(armature))
        flat = np.concatenate([meshes[n] for n in MESH_NAMES], 0)
        info = self.scene.head.info
        return {'meshes': MESH_NAMES, 'armature_modifiers_off': n_off, 'identity_world': self.scene._identity_world(),
                'frame': self.scene._frame_json(), 'landmarks': self.scene.head.landmarks,
                'head_checks': {'interocular_m': info.get('interocular_m'), 'facing': info.get('facing')}}, \
            [flat.tobytes()]

    def op_digests(self, blobs):
        if self.scene.head is None:
            raise Refusal('digests: no template loaded')
        d = self.scene.digests()
        d['parts'] = self.cache.report()
        return d, []

    def op_stats(self, blobs):
        return dict(rss(), frames=self.scene.n_frames, parts=self.cache.report()), []

    def op_configure(self, blobs, persistent_data=None):
        """Render settings that are not part of the document (the memory log's persistent-data switch)."""
        st = self.scene.stage
        if st is None:
            raise Refusal('configure: no template loaded')
        if persistent_data is not None:
            st.env.render.use_persistent_data = bool(persistent_data)
        return {'persistent_data': bool(st.env.render.use_persistent_data)}, []

    def op_end(self, blobs):
        self.episode = self.episode or 'ended'
        return {'episode': self.episode, 'frames': self.scene.n_frames}, []

    def op_close(self, blobs, shutdown=False):
        if self.pool and not shutdown:                   # R3b pool: the connection ends, the worker stays
            self.released = True
            return {'bye': True, 'released': True}, []
        self.closing = True
        return {'bye': True}, []

    def release(self):
        """R3b pool: between two connections. The episode label goes, the renders of the last connection go; the
        scene, the template and the part cache stay."""
        self.served, self.episode, self.released = False, None, False
        raw = self.opts.get('raw')
        if raw and os.path.isdir(raw):
            for n in os.listdir(raw):
                try:
                    os.unlink(os.path.join(raw, n))
                except OSError:
                    pass


def serve(sock_dir, opts, accept_timeout=600.0):
    lsock, path = wire.listen_unix(sock_dir)
    print('@@WORKER_LISTEN@@', path, flush=True)
    pool = bool(opts.get('pool'))
    lsock.settimeout(float(opts.get('pool_idle') or 3600.0) if pool else accept_timeout)
    w = None
    n_err = 0
    try:
        while True:
            try:
                s, _ = lsock.accept()
            except OSError:
                if pool:                                  # idle for pool_idle seconds: the pooled worker goes
                    break
                raise
            if not pool:
                lsock.close()
                try:
                    os.unlink(path)                       # no second connection, ever
                except OSError:
                    pass
            s.settimeout(None)
            uid = wire.peer_uid(s)
            if uid is None or uid != os.getuid():      # P22: a peer uid that cannot be read is refused (fail closed)
                s.close()
                raise SystemExit(f'peer uid {uid} is not ours')
            conn = wire.Conn(s)
            if w is None:
                w = Worker(opts)
            w.release()
            w.uses += 1
            n_err += serve_conn(w, conn)
            conn.close()
            if not pool or w.closing or w.uses >= int(opts.get('pool_uses') or 10 ** 9):
                break
    finally:
        try:
            lsock.close()
            os.unlink(path)
        except OSError:
            pass
    print('@@WORKER_EXIT@@', json.dumps({'errors': n_err, 'frames': w.scene.n_frames if w is not None else 0,
                                         'uses': w.uses if w is not None else 0}), flush=True)


def serve_conn(w, conn):
    """One connection's requests, until 'close', a pooled release, or the peer is gone. Returns the error count."""
    n_err = 0
    while not w.closing and not w.released:
        try:
            msg, blobs = conn.recv()
        except EOFError:
            break
        except wire.WireError as e:
            n_err += 1
            try:
                conn.send({'id': None, 'error': f'bad frame: {str(e)[:200]}', 'wire': True,
                           'framing': bool(e.framing)})
            except wire.WireError:
                break
            if e.framing:
                break
            continue
        mid = msg.get('id') if isinstance(msg.get('id'), int) and not isinstance(msg.get('id'), bool) else None
        rblobs = []
        try:
            out, rblobs = w.dispatch(msg, blobs)
            reply = {'id': mid, 'ok': out}
        except Refusal as e:
            reply = {'id': mid, 'error': str(e)[:2000], 'refused': True}
            if isinstance(e.agent_text, str) and e.agent_text:
                reply['agent_text'] = e.agent_text[:300]
        except InfraFault as e:                            # retryable; the backend keeps the detail, not the agent
            n_err += 1
            reply = {'id': mid, 'error': f'infrastructure fault ({e.kind})', 'infra': e.kind, 'retryable': True,
                     'detail': str(e)[:1500]}
        except Exception as e:                             # a failed build: the cache marked the part UNKNOWN
            n_err += 1
            reply = {'id': mid, 'error': f'{type(e).__name__}: {str(e)[:1500]}',
                     'trace': traceback.format_exc()[-3000:],
                     'fault': 'env' if isinstance(e, EnvFault) else 'worker'}     # stage C review SHOULD 3
        try:
            conn.send(reply, rblobs)
        except wire.WireError as e:                        # e.g. a reply that is not plain JSON: say so, go on
            try:
                conn.send({'id': mid, 'error': f'the reply could not be sent ({str(e)[:200]})'})
            except wire.WireError:
                break
    return n_err


def main(argv):
    args = argv[argv.index('--') + 1:] if '--' in argv else []

    def opt(name, default=None):
        return args[args.index(name) + 1] if name in args and args.index(name) + 1 < len(args) else default
    sock = opt('--sock')
    if not sock:
        raise SystemExit('--sock <0700 dir> is required')
    opts = {'device': opt('--device', 'CPU'), 'lib': opt('--lib', '/data/chargen_data/metahuman/lib_2026-11-10/mh_lib'),
            'out': os.path.join(sock, 'stage_out'), 'raw': os.path.join(sock, 'raw'), 'patterns': opt('--patterns'),
            'test_stub': '--test-stub' in args,          # P6 Q27: only a test passes it (backend never does)
            'pool': '--pool' in args, 'pool_idle': opt('--pool-idle'), 'pool_uses': opt('--pool-uses')}   # R3b pool
    os.makedirs(opts['out'], mode=0o700, exist_ok=True)
    make_raw_dir(opts['raw'])
    serve(sock, opts)


def make_raw_dir(path):
    """The worker's render directory (M0 review SHOULD: op_render writes nowhere else): a fresh directory at mode
    0700 inside the worker's own 0700 session directory."""
    os.mkdir(path, 0o700)
    os.chmod(path, 0o700)
    if not wire.private_dir_ok(path) or not wire.private_dir_ok(os.path.dirname(path)):
        raise SystemExit(f'the render directory {path} is not ours at mode 0700')
    return path


if __name__ == '__main__':
    main(sys.argv)
