"""Solve all cameras into one shared frame with bundle adjustment.

The world frame is the origin target's frame during capture 0. Solved for: every
camera pose, every other target's pose on the table, and the table pose in each
additional capture. Hand-measured target positions are not needed for the solve.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from .geometry import apply, to_params, transform


class CalibrationError(RuntimeError):
    pass


@dataclass
class CameraReport:
    rms_px: float
    max_px: float
    rms_mm: float          # pixel error scaled to the distance of each point
    targets_seen: list
    points: int


@dataclass
class Rig:
    cameras: dict          # serial -> T_camera_world
    targets: dict          # name -> T_table_target
    captures: list         # T_world_table, one per capture
    reports: dict          # serial -> CameraReport


def _initial_pose(points, pixels, intr):
    """Target pose in the camera, and how clearly it beats the mirrored solution."""
    n, rvecs, tvecs, errors = cv2.solvePnPGeneric(
        points, pixels, intr.matrix, intr.distortion, flags=cv2.SOLVEPNP_IPPE)
    errors = np.ravel(errors)
    clarity = errors[1] / max(errors[0], 1e-9) if n > 1 else 1e9
    return transform(rvecs[0], tvecs[0]), clarity


def _check_links(observations, serials, min_targets):
    seen = {s: set() for s in serials}
    for serial, name, _ in observations:
        seen[serial].add(name)
    short = [f"{s} sees {len(v)}" for s, v in seen.items() if len(v) < min_targets]
    if short:
        raise CalibrationError(f"Each camera needs {min_targets} targets: {', '.join(short)}")
    linked, names = {serials[0]}, set(seen[serials[0]])
    while True:
        new = {s for s in serials if s not in linked and seen[s] & names}
        if not new:
            break
        linked |= new
        names = names.union(*(seen[s] for s in new))
    if len(linked) != len(serials):
        raise CalibrationError(
            f"Cameras not linked through shared targets: {sorted(set(serials) - linked)}")
    return seen


def solve(captures, intrinsics, origin, min_targets=3) -> Rig:
    """captures: list of {serial: Detector.detect(frame)}; the table may move between them."""
    serials = sorted(intrinsics)
    obs = {}
    for k, capture in enumerate(captures):
        for serial, found in capture.items():
            for name, data in found.items():
                obs[(serial, name, k)] = data
    seen = _check_links(list(obs), serials, min_targets)
    if not any(name == origin and k == 0 for _, name, k in obs):
        raise CalibrationError(f"Origin target '{origin}' is not visible in the first capture")

    # Initial values: chain observations outward from the origin, clearest first.
    init = {key: _initial_pose(*obs[key], intrinsics[key[0]]) for key in obs}
    queue = sorted(obs, key=lambda key: -init[key][1])
    cams, tgts, tables = {}, {origin: np.eye(4)}, {0: np.eye(4)}
    progressed = True
    while progressed:
        progressed = False
        for serial, name, k in queue:
            known = (serial in cams, name in tgts, k in tables)
            if sum(known) != 2:
                continue
            T_ct = init[(serial, name, k)][0]  # = T_camera_world @ T_world_table @ T_table_target
            if not known[0]:
                cams[serial] = T_ct @ np.linalg.inv(tables[k] @ tgts[name])
            elif not known[1]:
                tgts[name] = np.linalg.inv(cams[serial] @ tables[k]) @ T_ct
            else:
                tables[k] = np.linalg.inv(cams[serial]) @ T_ct @ np.linalg.inv(tgts[name])
            progressed = True
            break  # restart so the clearest usable observation always goes next
    names = sorted({n for _, n, _ in obs})
    if len(cams) < len(serials) or len(tgts) < len(names) or len(tables) < len(captures):
        raise CalibrationError("Some cameras, targets or captures cannot be connected to the origin")

    # Bundle adjustment.
    keys = ([("cam", s) for s in serials] + [("tgt", n) for n in names if n != origin]
            + [("tab", k) for k in range(1, len(captures))])
    slot = {key: slice(6 * i, 6 * i + 6) for i, key in enumerate(keys)}
    source = {"cam": cams, "tgt": tgts, "tab": tables}
    x0 = np.concatenate([to_params(source[kind][i]) for kind, i in keys])
    order = list(obs)

    def pose(x, kind, i):
        if (kind, i) not in slot:
            return np.eye(4)
        p = x[slot[(kind, i)]]
        return transform(p[:3], p[3:])

    def residuals(x):
        out = []
        for serial, name, k in order:
            points, pixels = obs[(serial, name, k)]
            T = pose(x, "cam", serial) @ pose(x, "tab", k) @ pose(x, "tgt", name)
            intr = intrinsics[serial]
            projected = cv2.projectPoints(apply(T, points), np.zeros(3), np.zeros(3),
                                          intr.matrix, intr.distortion)[0].reshape(-1, 2)
            out.append((projected - pixels).ravel())
        return np.concatenate(out)

    sparsity = lil_matrix((sum(obs[key][1].size for key in order), len(x0)), dtype=int)
    row = 0
    for serial, name, k in order:
        size = obs[(serial, name, k)][1].size
        for key in (("cam", serial), ("tgt", name), ("tab", k)):
            if key in slot:
                sparsity[row:row + size, slot[key]] = 1
        row += size
    fit = least_squares(residuals, x0, jac_sparsity=sparsity, loss="soft_l1", f_scale=1.0,
                        x_scale="jac")
    if not fit.success:
        raise CalibrationError(f"Bundle adjustment did not converge: {fit.message}")

    x = fit.x
    cams = {s: pose(x, "cam", s) for s in serials}
    tgts = {n: pose(x, "tgt", n) for n in names}
    tables = [pose(x, "tab", k) for k in range(len(captures))]

    error = residuals(x).reshape(-1, 2)
    per_point = {s: ([], []) for s in serials}
    row = 0
    for serial, name, k in order:
        points, pixels = obs[(serial, name, k)]
        e = np.linalg.norm(error[row:row + len(pixels)], axis=1)
        row += len(pixels)
        depth = apply(cams[serial] @ tables[k] @ tgts[name], points)[:, 2]
        per_point[serial][0].extend(e)
        per_point[serial][1].extend(e * depth / intrinsics[serial].matrix[0, 0])
    reports = {s: CameraReport(float(np.sqrt(np.mean(np.square(px)))), float(np.max(px)),
                               float(np.sqrt(np.mean(np.square(mm)))), sorted(seen[s]), len(px))
               for s, (px, mm) in per_point.items()}
    return Rig(cams, tgts, tables, reports)
