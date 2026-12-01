"""Points on a fixed topology (PREREG P16 D2-D4). chargen P16, hairlib core: numpy only.

A root is (triangle, barycentric) on the head's topology (D3). Which triangle and which barycentric is decided from the
spec, the seed and the REFERENCE head (areas_ref), never from the target rest (D2); the target rest enters only through
evaluate() and interp_normals(), which are continuous: a root moves by at most the largest vertex move.

Every array is float64 inside; callers cast to float32 once, where they write (D7). Sums run in a fixed order (D6: no
builtin sum over floats). Nearest queries use float64 distances and break ties by (distance, index) (D4).
"""
import numpy as np


def _f64(a, cols=3):
    a = np.asarray(a, np.float64)
    if a.ndim != 2 or a.shape[1] != cols:
        raise ValueError(f'array of shape {a.shape} is not (n, {cols})')
    return a


def _tris(T):
    T = np.asarray(T)
    if T.ndim != 2 or T.shape[1] != 3 or not np.issubdtype(T.dtype, np.integer):
        raise ValueError(f'triangles of shape {T.shape} / {T.dtype} are not (n, 3) integers')
    return T.astype(np.int64)


def tri_areas(V, T):
    """Area of every triangle (float64)."""
    V, T = _f64(V), _tris(T)
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def vertex_normals(V, T):
    """Area-weighted vertex normals (unit; a vertex in no triangle gets 0). np.add.at adds in index order."""
    V, T = _f64(V), _tris(T)
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    fn = np.cross(b - a, c - a)
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, T[:, k], fn)
    L = np.linalg.norm(N, axis=1, keepdims=True)
    return np.divide(N, L, out=np.zeros_like(N), where=L > 0)


def sample_tri_bary(areas_ref, u_tri, u_bary):
    """Area-weighted (triangle, barycentric) from uniform draws: u_tri (n,) picks a triangle by the inverse CDF of the
    REFERENCE areas (a fixed array, so the choice never reads the target rest); u_bary (n, 2) gives a uniform point in
    it (b = (1 - s, s (1 - u2), s u2), s = sqrt(u1)). Returns (tri int64 (n,), bary float64 (n, 3))."""
    a = np.asarray(areas_ref, np.float64)
    if a.ndim != 1 or len(a) == 0 or not np.all(np.isfinite(a)) or (a < 0).any() or not a.sum() > 0:
        raise ValueError('areas_ref must be a non-empty 1-D array of finite areas >= 0 with a positive total')
    u = np.asarray(u_tri, np.float64)
    ub = _f64(u_bary, 2)
    if u.ndim != 1 or len(u) != len(ub):
        raise ValueError('u_tri (n,) and u_bary (n, 2) must have the same n')
    cdf = np.cumsum(a)
    tri = np.minimum(np.searchsorted(cdf, u * cdf[-1], side='right'), len(a) - 1).astype(np.int64)
    s = np.sqrt(ub[:, 0])
    bary = np.stack([1.0 - s, s * (1.0 - ub[:, 1]), s * ub[:, 1]], 1)
    return tri, bary


def evaluate(V, T, tri, bary):
    """The points b0 V[t0] + b1 V[t1] + b2 V[t2] (float64, summed in this order)."""
    V, T = _f64(V), _tris(T)
    tri = np.asarray(tri, np.int64)
    b = _f64(bary, 3)
    P = V[T[tri]]
    return b[:, 0, None] * P[:, 0] + b[:, 1, None] * P[:, 1] + b[:, 2, None] * P[:, 2]


def interp_normals(Nv, T, tri, bary):
    """Unit normals interpolated from vertex normals at (tri, bary): continuous across triangle edges (D3; a face
    normal jumps there, which moved the legacy brow roots by a few um)."""
    n = evaluate(Nv, T, tri, bary)
    L = np.linalg.norm(n, axis=1, keepdims=True)
    return np.divide(n, L, out=np.zeros_like(n), where=L > 0)


def knn(X, Y, k=1, chunk=256):
    """The k nearest points of Y for every point of X, by float64 distance with ties broken by Y's index (a stable
    sort of the squared distances, each summed as dx*dx + dy*dy + dz*dz). Brute force in chunks of X: O(len(X) *
    len(Y)) time, chunk * len(Y) * 24 bytes of memory. Returns (idx int64 (n, k), dist float64 (n, k))."""
    X, Y = _f64(X), _f64(Y)
    k = int(k)
    if not 1 <= k <= len(Y):
        raise ValueError(f'k = {k} is not in 1..{len(Y)}')
    idx = np.empty((len(X), k), np.int64)
    dist = np.empty((len(X), k), np.float64)
    for s in range(0, len(X), int(chunk)):
        D = X[s:s + int(chunk), None, :] - Y[None, :, :]
        d2 = D[..., 0] * D[..., 0] + D[..., 1] * D[..., 1] + D[..., 2] * D[..., 2]
        o = np.argsort(d2, axis=1, kind='stable')[:, :k]
        idx[s:s + len(o)] = o
        dist[s:s + len(o)] = np.sqrt(np.take_along_axis(d2, o, 1))
    return idx, dist


def nearest_distance(X, Y, chunk=256):
    """Distance from every point of X to its nearest point of Y (float64)."""
    return knn(X, Y, 1, chunk)[1][:, 0]
