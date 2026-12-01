"""MediaPipe's canonical face (Apache-2.0): the 468 vertices of the metric face in the frozen
face_landmarker.task bundle's geometry_pipeline_metadata_landmarks.binarypb (MediaPipe face_geometry's
GeometryPipelineMetadata: field 1 canonical_mesh = Mesh3d {1 vertex_type = VERTEX_PT, 2 primitive_type = TRIANGLE,
3 vertex_buffer: x, y, z, u, v per vertex, 4 index_buffer}). Not MetaHuman data.

Units cm; x towards the subject's left (image right in a front view), y up, z towards the camera. The bundle's bytes
are read once and checked against its pinned sha256 before parsing (no protobuf import: a minimal wire reader).
canonical_triangles(): the mesh's 898 triangles (field 4, the index buffer), wound counter-clockwise seen from the
front (each triangle's normal points out of the face). Users: pose.py (camera_pose's PnP, D4), light.py (the shading
fit's normals, D3) and the tests' synthetic point layouts.
"""
import hashlib
import io
import struct
import zipfile

import numpy as np

from . import FROZEN, FrozenDataError, frozen

MEMBER = 'geometry_pipeline_metadata_landmarks.binarypb'
N_VERTS = 468
N_TRIS = 898
_C = {}


def _varint(b, i):
    x = s = 0
    while True:
        if i >= len(b) or s > 63:
            raise FrozenDataError('canonical mesh: a truncated varint')
        c = b[i]
        i += 1
        x |= (c & 0x7f) << s
        s += 7
        if c < 0x80:
            return x, i


def _fields(b):
    """(field, wire type, value) of one protobuf message: varint -> int, length-delimited -> bytes, fixed32 / fixed64
    -> bytes."""
    i, out = 0, []
    while i < len(b):
        k, i = _varint(b, i)
        f, w = k >> 3, k & 7
        if w == 0:
            v, i = _varint(b, i)
        elif w == 2:
            n, i = _varint(b, i)
            v, i = b[i:i + n], i + n
        elif w == 5:
            v, i = b[i:i + 4], i + 4
        elif w == 1:
            v, i = b[i:i + 8], i + 8
        else:
            raise FrozenDataError(f'canonical mesh: wire type {w}')
        if i > len(b):
            raise FrozenDataError('canonical mesh: a truncated field')
        out.append((f, w, v))
    return out


def _parse(blob):
    meshes = [v for f, w, v in _fields(blob) if f == 1 and w == 2]
    if len(meshes) != 1:
        raise FrozenDataError(f'canonical mesh: {len(meshes)} meshes')
    sub = _fields(meshes[0])
    vtype = [v for f, w, v in sub if f == 1 and w == 0]
    floats = []
    for f, w, v in sub:
        if f == 3 and w == 5:
            floats.append(struct.unpack('<f', v)[0])
        elif f == 3 and w == 2:                                  # packed form
            floats.extend(struct.unpack(f'<{len(v) // 4}f', v))
    if vtype not in ([], [0]) or len(floats) != N_VERTS * 5:
        raise FrozenDataError(f'canonical mesh: vertex type {vtype}, {len(floats)} floats')
    V = np.asarray(floats, np.float64).reshape(N_VERTS, 5)[:, :3]
    if not np.isfinite(V).all():
        raise FrozenDataError('canonical mesh: non-finite vertices')
    idx = []
    for f, w, v in sub:
        if f == 4 and w == 0:
            idx.append(v)
        elif f == 4 and w == 2:                                  # packed form
            j = 0
            while j < len(v):
                x, j = _varint(v, j)
                idx.append(x)
    if len(idx) != N_TRIS * 3 or min(idx) < 0 or max(idx) >= N_VERTS:
        raise FrozenDataError(f'canonical mesh: {len(idx)} indices')
    return V, np.asarray(idx, np.int64).reshape(N_TRIS, 3)


def _load():
    if 'mesh' not in _C:
        path = frozen('face_landmarker')
        with open(path, 'rb') as f:
            data = f.read()
        if hashlib.sha256(data).hexdigest() != FROZEN['face_landmarker'][1]:
            raise FrozenDataError('face_landmarker: the bytes read are not the pinned bundle')
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            _C['mesh'], _C['tris'] = _parse(z.read(MEMBER))
    return _C['mesh'], _C['tris']


def canonical_mesh():
    """(468, 3) float64, cm (a copy)."""
    return _load()[0].copy()


def canonical_triangles():
    """(898, 3) int64 vertex indices (a copy)."""
    return _load()[1].copy()
