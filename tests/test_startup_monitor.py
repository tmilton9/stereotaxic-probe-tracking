import json

import numpy as np
import pytest

from probetrack import extrinsics
from probetrack.demo import CAPTURES, LAYOUT, TARGETS, make_cameras
from probetrack.geometry import transform
from probetrack.intrinsics import Intrinsics
from probetrack.monitor import State, TableMonitor
from probetrack.simulate import table_pose
from probetrack.startup import startup_check

from test_calibration import projected

NOISE = 0.17  # px per axis, about what the rendered simulation gives after calibration


@pytest.fixture(scope="module")
def setup():
    cams = make_cameras()
    lens = {c.serial: Intrinsics(c.serial, c.size, c.matrix, c.distortion) for c in cams}
    return cams, lens, extrinsics.solve(projected(cams), lens, "T0")


def look(cams, table=CAPTURES[0], noise=NOISE):
    return projected(cams, noise, [table])[0]


def test_startup_finds_table_anywhere(setup):
    cams, lens, rig = setup
    table = table_pose(40, -30, 25, 20)
    result = startup_check(rig, lens, look(cams, table))
    assert result.ok, result.problems
    assert np.allclose(result.T_world_table[:3, 3], table[:3, 3], atol=0.2)


@pytest.mark.parametrize("bump", [transform([0.001, 0, 0], [0, 0, 0]),   # 0.06 degrees
                                  transform([0, 0, 0], [2.0, 0, 0])])    # 2 mm
def test_startup_names_bumped_camera(setup, bump):
    cams, lens, rig = setup
    moved = make_cameras()
    moved[3].pose = bump @ moved[3].pose
    result = startup_check(rig, lens, look(moved))
    assert not result.ok and result.T_world_table is None
    assert any("SIM003 disagrees" in p for p in result.problems), result.problems
    assert not any("SIM000" in p for p in result.problems)


def test_startup_names_moved_target(setup):
    cams, lens, rig = setup
    original = LAYOUT["T2"]
    LAYOUT["T2"] = table_pose(1.5, 0, 0) @ original
    try:
        detections = look(cams)
    finally:
        LAYOUT["T2"] = original
    result = startup_check(rig, lens, detections)
    assert result.problems == ["Target T2 does not match its calibrated position on the table"]


def test_startup_reports_missing_and_blind_cameras(setup):
    cams, lens, rig = setup
    detections = look(cams)
    del detections["SIM001"]
    detections["SIM002"] = {"T0": detections["SIM002"]["T0"]}
    result = startup_check(rig, lens, detections)
    assert not result.ok
    assert "Camera SIM001 is missing" in result.problems
    assert "Camera SIM002 sees 1 targets, needs 3" in result.problems


@pytest.fixture
def monitor(setup, tmp_path):
    cams, lens, rig = setup
    start = startup_check(rig, lens, look(cams))
    return TableMonitor(rig, lens, start.T_world_table, tmp_path / "events.jsonl",
                        drift_every=1)


def events(monitor):
    return [json.loads(line)["event"] for line in monitor.log_path.read_text().splitlines()]


def test_noise_does_not_freeze(setup, monitor):
    cams = setup[0]
    for _ in range(20):
        assert monitor.update(look(cams)) is State.WATCHING
    assert monitor.motion_permitted


def test_shift_freezes_and_stays_frozen_until_surgeon_accepts(setup, monitor):
    cams = setup[0]
    moved = table_pose(0.5, 0, 0)
    assert monitor.update(look(cams, moved)) is State.FROZEN
    assert monitor.shift_mm == pytest.approx(0.5, abs=0.08)
    assert monitor.update(look(cams)) is State.FROZEN  # moving back does not resume
    monitor.update(look(cams, moved))
    monitor.accept("test surgeon")
    assert monitor.update(look(cams, moved)) is State.WATCHING
    assert events(monitor) == ["freeze", "accepted"]


def test_blocked_view_freezes_and_cannot_be_accepted(monitor):
    assert monitor.update({}) is State.FROZEN
    with pytest.raises(RuntimeError):
        monitor.accept("test surgeon")
    monitor.abort("test surgeon")
    assert monitor.state is State.NEEDS_STARTUP and not monitor.motion_permitted


def test_slow_creep_warns_before_freezing(setup, monitor):
    cams = setup[0]
    for i in range(60):
        monitor.update(look(cams, table_pose(0.07 * i / 59, 0, 0), noise=0.05))
    assert monitor.drift_warning and monitor.motion_permitted
    assert events(monitor) == ["drift_warning"]
