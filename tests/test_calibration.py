import cv2
import numpy as np
import pytest

from probetrack import extrinsics
from probetrack.demo import CAPTURES, LAYOUT, TARGETS, make_cameras
from probetrack.geometry import apply, rotation_deg
from probetrack.intrinsics import Intrinsics
from probetrack.simulate import SimCamera
from probetrack.targets import Detector, Target


def projected(cameras, noise=0.0, captures=CAPTURES):
    """Detections made by projecting corners directly (fast, no rendering)."""
    rng = np.random.default_rng(0)
    out = []
    for table in captures:
        frame = {}
        for c in cameras:
            frame[c.serial] = {}
            for t in TARGETS:
                points = np.vstack(list(t.marker_corners().values()))
                px = cv2.projectPoints(apply(c.pose @ table @ LAYOUT[t.name], points), np.zeros(3),
                                       np.zeros(3), c.matrix, c.distortion)[0].reshape(-1, 2)
                frame[c.serial][t.name] = (points, px + rng.normal(0, noise, px.shape))
        out.append(frame)
    return out


@pytest.fixture(scope="module")
def cameras():
    return make_cameras()


@pytest.fixture(scope="module")
def lenses(cameras):
    return {c.serial: Intrinsics(c.serial, c.size, c.matrix, c.distortion) for c in cameras}


@pytest.mark.parametrize("count", [2, 6, 8])
def test_exact_data_recovers_true_poses(count):
    cams = make_cameras(count)
    lens = {c.serial: Intrinsics(c.serial, c.size, c.matrix, c.distortion) for c in cams}
    rig = extrinsics.solve(projected(cams), lens, "T0")
    for c in cams:
        assert np.allclose(rig.cameras[c.serial], c.pose, atol=1e-3)
        assert rotation_deg(rig.cameras[c.serial], c.pose) < 1e-3
    for i, table in enumerate(CAPTURES):
        assert np.allclose(rig.captures[i], table, atol=1e-3)


def test_reports_noise_level(cameras, lenses):
    rig = extrinsics.solve(projected(cameras, noise=0.2), lenses, "T0")
    for report in rig.reports.values():
        assert 0.2 < report.rms_px < 0.35  # 0.2 px per axis is about 0.28 px radial


def test_refuses_camera_with_too_few_targets(cameras, lenses):
    data = projected(cameras)
    for frame in data:
        frame["SIM002"] = {"T0": frame["SIM002"]["T0"]}
    with pytest.raises(extrinsics.CalibrationError, match="SIM002 sees 1"):
        extrinsics.solve(data, lenses, "T0")


def test_refuses_unlinked_cameras(cameras, lenses):
    data = projected(cameras)
    for frame in data:
        for serial, found in frame.items():
            keep = ["T0", "T1", "T2"] if serial < "SIM003" else ["T3", "T4", "T5"]
            frame[serial] = {n: found[n] for n in keep}
    with pytest.raises(extrinsics.CalibrationError, match="not linked"):
        extrinsics.solve(data, lenses, "T0")


def test_rendered_target_is_detected_accurately(cameras):
    c = cameras[0]
    sim = SimCamera(c.serial, c.matrix, c.distortion, c.size, c.pose)
    sim.scene = [(TARGETS[0], LAYOUT["T0"])]
    points, pixels = Detector(TARGETS).detect(sim.grab())["T0"]
    truth = cv2.projectPoints(apply(c.pose, points), np.zeros(3), np.zeros(3), c.matrix,
                              c.distortion)[0].reshape(-1, 2)
    assert len(points) == 16
    assert np.sqrt(np.mean(np.sum((pixels - truth) ** 2, axis=1))) < 0.4


def test_duplicate_marker_ids_rejected():
    with pytest.raises(ValueError):
        Detector([Target("a", 0), Target("b", 3)])
