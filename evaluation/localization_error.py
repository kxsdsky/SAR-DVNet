"""Offline waterline geometry in a local east, north, up frame. Eqs. (14)–(17)."""
import numpy as np


def skew(v):
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def waterline(uv, intrinsic, camera_to_enu, origin, sea_z, visible_m=0.18,
              velocity=(0., 0., 0.), angular_velocity=(0., 0., 0.)):
    """Return waterline ENU position and 2 x 10 horizontal Jacobian.

    Inputs use undistorted pixels and exposure-time pose. Perturbation order:
    u, v, attitude (rad), camera origin (m), effective height (m), time (s).
    """
    transform = np.asarray(camera_to_enu) @ np.linalg.inv(intrinsic)
    ray = transform @ np.r_[uv, 1.]
    origin = np.asarray(origin)
    up = np.array([0., 0., 1.])
    if ray[2] >= 0 or -ray[2] / np.linalg.norm(ray) < np.sin(np.deg2rad(10)):
        raise ValueError("Ray outside the sea-directed grazing-angle range")
    depth = (sea_z + visible_m - origin[2]) / ray[2]
    if depth <= 0:
        raise ValueError("Intersection behind camera")
    point = origin + depth * ray - visible_m * up
    project = (np.eye(3) - np.outer(ray, up) / ray[2])[:2]
    juv = depth * project @ transform[:, :2]
    jtheta = -depth * project @ skew(ray)
    jtime = project @ velocity + jtheta @ angular_velocity
    return point, np.column_stack((juv, jtheta, project, ray[:2] / ray[2], jtime))


def propagate(jacobian, joint_cov):
    """Use a joint covariance with all pose cross terms retained."""
    j, c = np.asarray(jacobian), np.asarray(joint_cov)
    if j.shape != (2, 10) or c.shape != (10, 10):
        raise ValueError("Expected a (2,10) Jacobian and (10,10) covariance")
    return j @ c @ j.T


def rmse(errors):
    x = np.asarray(errors)
    if x.ndim != 2 or x.shape[1] != 2 or not len(x):
        raise ValueError("Supply horizontal residuals in an N by 2 array")
    return float(np.sqrt(np.mean(np.sum(x ** 2, axis=1))))
