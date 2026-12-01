"""Camera geometry for the saved records (pure numpy; used inside Blender and in the checks).

Convention for every saved pixel coordinate and for K:
  continuous pixel coordinates, origin at the top-left corner of the image, x right, y down; pixel (i, j) covers
  [i, i+1) x [j, j+1), so its centre is (i + 0.5, j + 0.5). Subtract 0.5 for OpenCV's integer-centre convention.
Extrinsics follow OpenCV: x_cam = R @ x_world + t, camera x right, y down, z forward (the scene is metres, Z up).

intrinsics() mirrors Blender's BKE_camera_params_compute_viewplane: the sensor size is sensor_width unless the fit is
VERTICAL; the fitted axis is HORIZONTAL or VERTICAL as set, AUTO picks the larger image side; lens shift is in units
of the fitted side's pixel count.
"""
import numpy as np

BL2CV = np.diag([1.0, -1.0, -1.0])          # Blender camera axes (x right, y up, looking down -z) -> OpenCV


def intrinsics(res_x, res_y, lens_mm, sensor_w_mm, sensor_h_mm, sensor_fit, shift_x, shift_y):
    fit = sensor_fit
    if fit == 'AUTO':
        fit = 'HORIZONTAL' if res_x >= res_y else 'VERTICAL'
    sensor = sensor_h_mm if sensor_fit == 'VERTICAL' else sensor_w_mm
    viewfac = float(res_x if fit == 'HORIZONTAL' else res_y)
    f = float(lens_mm) / float(sensor) * viewfac
    cx = res_x / 2.0 - float(shift_x) * viewfac
    cy = res_y / 2.0 + float(shift_y) * viewfac
    return np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])


def extrinsics(cam_to_world):
    """Blender camera-to-world 4x4 (no scale) -> OpenCV (R, t)."""
    M = np.asarray(cam_to_world, np.float64)
    Rc = M[:3, :3]
    Rc = Rc / np.linalg.norm(Rc, axis=0, keepdims=True)      # strip any scale, as matrix_world.normalized()
    R = BL2CV @ Rc.T
    t = -R @ M[:3, 3]
    return R, t


def project(K, R, t, X):
    """World points (n, 3) -> pixel coordinates (n, 2) and camera depth z (n,) (positive in front)."""
    X = np.asarray(X, np.float64)
    Xc = X @ R.T + t
    z = Xc[:, 2]
    uv = (Xc[:, :2] / z[:, None]) @ K[:2, :2].T + K[:2, 2]
    return uv, z


def psnr16(a, b):
    """PSNR in dB of two uint16 images (inf when identical)."""
    d = a.astype(np.float64) - b.astype(np.float64)
    mse = float((d * d).mean())
    return float('inf') if mse == 0 else 10.0 * np.log10(65535.0 ** 2 / mse)


def blender_frame_projection(cam_to_world, res_x, res_y, lens_mm, sensor_w_mm, sensor_h_mm, sensor_fit, shift_x,
                             shift_y, X):
    """Independent re-implementation of bpy_extras.object_utils.world_to_camera_view() with
    Camera.view_frame() (BKE_camera_view_frame_ex), for the unit test. Returns pixel coordinates (n, 2)."""
    M = np.asarray(cam_to_world, np.float64)
    Mi = np.linalg.inv(M)
    Xl = (np.c_[np.asarray(X, np.float64), np.ones(len(X))] @ Mi.T)[:, :3]
    z = -Xl[:, 2]
    fit = sensor_fit
    if fit == 'AUTO':
        fit = 'HORIZONTAL' if res_x >= res_y else 'VERTICAL'
    asp = (1.0, res_y / res_x) if fit == 'HORIZONTAL' else (res_x / res_y, 1.0)
    half_sensor = 0.5 * (sensor_h_mm if sensor_fit == 'VERTICAL' else sensor_w_mm)
    drawsize = 0.5
    depth = drawsize * lens_mm / (-half_sensor)
    facx, facy = drawsize * asp[0], drawsize * asp[1]
    sx, sy = shift_x * drawsize * 2, shift_y * drawsize * 2
    # frame corners scaled to the point's depth: x in [sx - facx, sx + facx] * (z / -depth)
    s = z / (-depth)
    min_x, max_x = (sx - facx) * s, (sx + facx) * s
    min_y, max_y = (sy - facy) * s, (sy + facy) * s
    x = (Xl[:, 0] - min_x) / (max_x - min_x)
    y = (Xl[:, 1] - min_y) / (max_y - min_y)
    return np.c_[x * res_x, (1 - y) * res_y]
