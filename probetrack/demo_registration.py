"""Simulated registration: python -m probetrack.demo_registration

Uses the calibration saved by `python -m probetrack.demo` if present, so that its
errors carry through; otherwise it uses the true camera values (optimistic).
"""
from pathlib import Path

import numpy as np

from . import mri, store
from .demo import make_cameras
from .dots import detect_dots, triangulate
from .geometry import apply, transform
from .intrinsics import Intrinsics
from .registration import register
from .simulate_head import (SPHERE_BELOW_FACE_MM, marker_layout, mri_volume, render)

# Head on the table: turned, tipped, and raised. MRI -> world, ground truth.
T_WORLD_HEAD = transform([0.08, -0.05, 0.4], [10, -15, 60])
TARGET_MRI = np.array([12.0, -3.0, -5.0])   # a deep target


def calibration(cameras, directory="demo_output"):
    out = Path(directory)
    if (out / "rig.json").exists():
        rig = {k: np.array(v) for k, v in store.load(out / "rig.json")["cameras"].items()}
        lens = {c.serial: Intrinsics.from_record(store.load(out / f"intrinsics_{c.serial}.json"))
                for c in cameras}
        return rig, lens, "saved simulated calibration"
    return ({c.serial: c.pose for c in cameras},
            {c.serial: Intrinsics(c.serial, c.size, c.matrix, c.distortion) for c in cameras},
            "TRUE camera values (run probetrack.demo first for realistic errors)")


def run(seed=0, log=print):
    cameras = make_cameras()
    rig, lens, source = calibration(cameras)
    faces, normals = marker_layout()

    volume, affine = mri_volume(faces, normals, seed=seed)
    spheres = mri.find_spheres(volume, affine, threshold=550)
    outward = mri.surface_normals(volume, affine, spheres, skin_level=150)
    mri_points = spheres + SPHERE_BELOW_FACE_MM * outward

    for c in cameras:
        c.rng = np.random.default_rng(1000 * seed + int(c.serial[3:]))
    dots = {c.serial: detect_dots(render(c, faces, normals, T_WORLD_HEAD)) for c in cameras}
    camera_points = triangulate(rig, lens, dots)

    R = T_WORLD_HEAD[:3, :3]
    result = register(mri_points, camera_points, TARGET_MRI,
                      anterior_world=R @ [0, 1, 0], superior_world=[0, 0, 1])
    actual = float(np.linalg.norm(apply(result.T_world_mri, TARGET_MRI[None])
                                  - apply(T_WORLD_HEAD, TARGET_MRI[None])))
    log(f"Calibration: {source}")
    log(f"Markers: {len(faces)} placed, {len(spheres)} found in MRI, "
        f"{len(camera_points)} triangulated, {len(result.matches)} matched")
    log(f"Fiducial registration error {result.fre_mm:.3f} mm")
    log(f"Expected target error {result.tre_mm:.3f} mm; actual in simulation {actual:.3f} mm")
    log(f"Motion allowed: {result.motion_allowed} (awaiting surgeon confirmation)")
    return result, actual


if __name__ == "__main__":
    run()
