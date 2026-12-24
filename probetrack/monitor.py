"""Watch for table movement after startup.

This only decides whether motion is permitted. It is software, not a safety
interlock: the dead man's switch and emergency stop must be independent hardware.
"""
import json
from collections import deque
from datetime import datetime, timezone
from enum import Enum

import numpy as np

from .geometry import apply
from .table import fit_table, table_points


class State(Enum):
    WATCHING = "watching"
    FROZEN = "frozen"              # waiting for the surgeon
    NEEDS_STARTUP = "needs_startup"


class TableMonitor:
    def __init__(self, rig, intrinsics, T_world_table, log_path, threshold_mm=0.1,
                 max_rms_px=0.6, min_cameras=2, drift_window=60, drift_every=20):
        self.rig, self.intrinsics, self.reference = rig, intrinsics, T_world_table
        self.log_path, self.threshold, self.max_rms_px = log_path, threshold_mm, max_rms_px
        self.min_cameras = min_cameras
        self.drift_every, self._count = drift_every, 0  # sample slowly to catch slow creep
        self.state = State.WATCHING
        self.latest = None          # last trustworthy measured pose
        self.shift_mm = None
        self.drift_warning = False
        self._history = deque(maxlen=drift_window)
        self._points = np.vstack([apply(rig.targets[n], np.zeros((1, 3))) for n in sorted(rig.targets)])

    @property
    def motion_permitted(self):
        return self.state is State.WATCHING

    def _log(self, event, **details):
        entry = {"time_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                 "event": event, "shift_mm": self.shift_mm, **details}
        with open(self.log_path, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def _freeze(self, reason):
        if self.state is State.WATCHING:
            self.state = State.FROZEN
            self._log("freeze", reason=reason)

    def update(self, detections) -> State:
        """Call with each new set of detections. Anything unmeasurable freezes motion."""
        self.latest, self.shift_mm = None, None
        data = table_points(self.rig, detections)
        if len(data) < self.min_cameras:
            self._freeze("too few cameras see the table")
            return self.state
        try:
            fit = fit_table(self.rig, data, self.intrinsics)
        except (ValueError, np.linalg.LinAlgError) as error:
            self._freeze(f"table pose failed: {error}")
            return self.state
        if max(fit.camera_rms_px.values()) > self.max_rms_px:
            self._freeze("cameras disagree about the table")
            return self.state
        self.latest = fit.T_world_table
        moved = apply(fit.T_world_table, self._points) - apply(self.reference, self._points)
        self.shift_mm = float(np.linalg.norm(moved, axis=1).max())
        if self.shift_mm > self.threshold:
            self._freeze("table moved")
        elif self.state is State.WATCHING:
            self._check_drift(moved.mean(axis=0))
        return self.state

    def _check_drift(self, offset):
        """Warn when small shifts keep growing in one direction."""
        self._count += 1
        if self._count % self.drift_every:
            return
        self._history.append(offset)
        if len(self._history) < self._history.maxlen or self.drift_warning:
            return
        first, middle, last = (part.mean(axis=0) for part in
                               np.array_split(np.array(self._history), 3))
        total = last - first
        if (np.linalg.norm(total) > self.threshold / 3 and (middle - first) @ total > 0
                and (last - middle) @ total > 0):
            self.drift_warning = True
            self._log("drift_warning", drift_mm=total.tolist())

    def accept(self, surgeon):
        """Surgeon accepts the newly measured table position."""
        if self.state is not State.FROZEN:
            raise RuntimeError("Nothing to accept")
        if self.latest is None:
            raise RuntimeError("No trustworthy table measurement; abort and recheck")
        self.reference = self.latest
        self.state = State.WATCHING
        self.drift_warning = False
        self._history.clear()
        self._log("accepted", surgeon=surgeon)

    def abort(self, surgeon):
        """Surgeon rejects; only a new startup check (and a new monitor) can resume."""
        self.state = State.NEEDS_STARTUP
        self._log("aborted", surgeon=surgeon)
