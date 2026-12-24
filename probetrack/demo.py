"""End-to-end calibration on a simulated six-camera halo: python -m probetrack.demo"""
import sys
from pathlib import Path

import numpy as np

from . import extrinsics, intrinsics, store
from .cameras import discover_cameras, grab_all, register_driver
from .geometry import apply, rotation_deg, transform
from .simulate import SimCamera, look_at, table_pose
from .targets import Detector, Target

# Basler a2A4504-18umBAS (Sony IMX541, mono global shutter) with a 25 mm C-mount lens.
SIZE = (4504, 4504)
PIXEL_MM = 0.00274
LENS_MM = 25.0
FOCAL_PX = LENS_MM / PIXEL_MM
HEIGHT_MM, RADIUS_MM = 1067.0, 600.0  # 78 in halo above a 36 in table

TARGETS = [Target(f"T{i}", first_id=4 * i) for i in range(7)]
# Where the targets really are on the table. The solver is not told this.
LAYOUT = {"T0": table_pose()} | {
    f"T{i + 1}": table_pose(130 * np.cos(a), 130 * np.sin(a), 0, 17 * i)
    for i, a in enumerate(np.linspace(0, 2 * np.pi, 6, endpoint=False))}
# Table placements: the second and third add height and position variety.
CAPTURES = [table_pose(), table_pose(25, -20, 60, 8), table_pose(-30, 15, 120, -11)]
INTRINSIC_TARGET = Target("board", first_id=100, columns=9, rows=8)


def make_cameras(count=6):
    rng = np.random.default_rng(1)
    cameras = []
    for i in range(count):
        a = 2 * np.pi * i / count + 0.2
        matrix = np.array([[FOCAL_PX * (1 + rng.uniform(-.01, .01)), 0, SIZE[0] / 2 + rng.uniform(-40, 40)],
                           [0, 0, SIZE[1] / 2 + rng.uniform(-40, 40)], [0, 0, 1]])
        matrix[1, 1] = matrix[0, 0]
        distortion = [rng.uniform(-.08, -.04), rng.uniform(0, .05), 0.0005, -0.0003, 0]
        pose = look_at([RADIUS_MM * np.cos(a), RADIUS_MM * np.sin(a), HEIGHT_MM], [0, 0, 60])
        cameras.append(SimCamera(f"SIM{i:03d}", matrix, distortion, SIZE, pose, seed=i))
    return cameras


def intrinsic_views(camera, detector, count=18):
    """Show one board at varied tilts and positions across the image."""
    rng = np.random.default_rng(int(camera.serial[3:]) + 100)
    views = []
    for i in range(count):
        col, row = i % 3 - 1, (i // 3) % 3 - 1
        depth = rng.uniform(1100, 1350)  # near the focus distance
        step = 0.3 * SIZE[0] / FOCAL_PX * depth
        position = [col * step, row * step, depth]
        tilt = rng.uniform(-0.6, 0.6, 2)
        T_camera_board = transform([np.pi, 0, 0], [0, 0, 0])
        T_camera_board = transform([tilt[0], tilt[1], rng.uniform(-.5, .5)], position) @ T_camera_board
        camera.scene = [(INTRINSIC_TARGET, np.linalg.inv(camera.pose) @ T_camera_board)]
        found = detector.detect(camera.grab())
        if "board" in found:
            views.append(found["board"])
    return views


def run(out_dir="demo_output", log=print):
    out = Path(out_dir)
    sims = make_cameras()
    register_driver(lambda: sims)
    cameras = discover_cameras()
    log(f"Found {len(cameras)} cameras")

    board_detector = Detector([INTRINSIC_TARGET])
    for camera in cameras:
        result = intrinsics.calibrate(camera.serial, camera.size,
                                      intrinsic_views(camera, board_detector))
        store.save(out / f"intrinsics_{camera.serial}.json", result.record())
        log(f"  {camera.serial} lens calibration: rms {result.rms_px:.3f} px")
    loaded = {c.serial: intrinsics.Intrinsics.from_record(
        store.load(out / f"intrinsics_{c.serial}.json")) for c in cameras}

    detector = Detector(TARGETS)
    captures = []
    for table in CAPTURES:
        for camera in cameras:
            camera.scene = [(t, table @ LAYOUT[t.name]) for t in TARGETS]
        captures.append({s: detector.detect(f) for s, f in grab_all(cameras).items()})
    rig = extrinsics.solve(captures, loaded, origin="T0")

    log("\ncamera   rms px  max px  rms mm  targets | true position error mm, rotation deg")
    truth_error = {}
    for camera in cameras:
        r, T = rig.reports[camera.serial], rig.cameras[camera.serial]
        position = float(np.linalg.norm(np.linalg.inv(T)[:3, 3] - np.linalg.inv(camera.pose)[:3, 3]))
        angle = rotation_deg(T, camera.pose)
        truth_error[camera.serial] = (position, angle)
        log(f"{camera.serial}  {r.rms_px:6.3f}  {r.max_px:6.3f}  {r.rms_mm:6.3f}  "
            f"{len(r.targets_seen):7d} | {position:.3f}, {angle:.4f}")

    point_error = triangulation_error(cameras, loaded, rig)
    log(f"\nIndependent 3D points in the work volume: mean {point_error.mean():.3f} mm, "
        f"max {point_error.max():.3f} mm")
    store.save(out / "rig.json", {"cameras": rig.cameras, "targets": rig.targets,
                                  "reports": {s: vars(r) for s, r in rig.reports.items()}})
    return rig, truth_error, point_error


def triangulation_error(cameras, loaded, rig, count=200, noise_px=0.1):
    """Project known points through the TRUE cameras, triangulate with the SOLVED ones."""
    import cv2
    rng = np.random.default_rng(5)
    points = rng.uniform([-100, -100, 0], [100, 100, 150], (count, 3))
    rows = [[] for _ in points]
    for camera in cameras:
        px = cv2.projectPoints(apply(camera.pose, points), np.zeros(3), np.zeros(3),
                               camera.matrix, camera.distortion)[0].reshape(-1, 2)
        px += rng.normal(0, noise_px, px.shape)
        intr = loaded[camera.serial]
        normalized = cv2.undistortPoints(px.reshape(-1, 1, 2), intr.matrix,
                                         intr.distortion).reshape(-1, 2)
        P = rig.cameras[camera.serial][:3]
        for row, (x, y) in zip(rows, normalized):
            row += [x * P[2] - P[0], y * P[2] - P[1]]
    solved = []
    for row in rows:
        h = np.linalg.svd(np.array(row))[2][-1]
        solved.append(h[:3] / h[3])
    return np.linalg.norm(np.array(solved) - points, axis=1)


if __name__ == "__main__":
    run(*sys.argv[1:])
