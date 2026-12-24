"""Locate the table with a calibrated rig, using every camera that sees it."""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares

from .geometry import apply, to_params, transform


@dataclass
class Fit:
    T_world_table: np.ndarray
    camera_rms_px: dict
    target_rms_px: dict


def table_points(rig, detections):
    """{serial: (points in the table frame, pixels, target name per point)}."""
    out = {}
    for serial, found in detections.items():
        names = [n for n in sorted(found) if n in rig.targets]
        if serial in rig.cameras and names:
            out[serial] = (np.vstack([apply(rig.targets[n], found[n][0]) for n in names]),
                           np.vstack([found[n][1] for n in names]),
                           np.concatenate([[n] * len(found[n][1]) for n in names]))
    return out


def _errors(T_camera_table, points, pixels, intr):
    projected = cv2.projectPoints(apply(T_camera_table, points), np.zeros(3), np.zeros(3),
                                  intr.matrix, intr.distortion)[0].reshape(-1, 2)
    return projected - pixels


def _initial(rig, data, intrinsics):
    serial = max(data, key=lambda s: len(data[s][1]))
    points, pixels, _ = data[serial]
    intr = intrinsics[serial]
    ok, rvec, tvec = cv2.solvePnP(points, pixels, intr.matrix, intr.distortion,
                                  flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        raise ValueError(f"{serial}: could not estimate the table pose")
    return np.linalg.inv(rig.cameras[serial]) @ transform(rvec, tvec)


def fit_table(rig, data, intrinsics) -> Fit:
    """One table pose that best explains all the given cameras' pixels."""
    if not data:
        raise ValueError("No camera sees any table target")

    def residuals(p):
        T = transform(p[:3], p[3:])
        return np.concatenate([_errors(rig.cameras[s] @ T, pts, px, intrinsics[s]).ravel()
                               for s, (pts, px, _) in data.items()])

    result = least_squares(residuals, to_params(_initial(rig, data, intrinsics)),
                           loss="soft_l1", x_scale="jac")
    T = transform(result.x[:3], result.x[3:])
    camera, target = {}, {}
    for s, (pts, px, names) in data.items():
        e = np.sum(_errors(rig.cameras[s] @ T, pts, px, intrinsics[s]) ** 2, axis=1)
        camera[s] = float(np.sqrt(e.mean()))
        for n in np.unique(names):
            target.setdefault(str(n), []).extend(e[names == n])
    return Fit(T, camera, {n: float(np.sqrt(np.mean(v))) for n, v in target.items()})
