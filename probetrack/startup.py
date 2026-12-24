"""Mandatory startup check. Tracking must not start unless `ok` is true."""
from dataclasses import dataclass, field

import numpy as np

from .table import fit_table, table_points


@dataclass
class StartupResult:
    ok: bool
    problems: list = field(default_factory=list)
    T_world_table: np.ndarray | None = None   # set only when ok
    camera_rms_px: dict = field(default_factory=dict)


def startup_check(rig, intrinsics, detections, min_targets=3, max_rms_px=0.6) -> StartupResult:
    problems = [f"Camera {s} is missing" for s in sorted(rig.cameras) if s not in detections]
    problems += [f"Camera {s} is not in the stored rig" for s in sorted(detections)
                 if s not in rig.cameras]
    data = table_points(rig, detections)
    for s in sorted(set(rig.cameras) & set(detections)):
        count = len(set(data[s][2])) if s in data else 0
        if count < min_targets:
            problems.append(f"Camera {s} sees {count} targets, needs {min_targets}")
    if len(data) < 2:
        return StartupResult(False, problems + ["Fewer than two cameras see the table"])

    fit = fit_table(rig, data, intrinsics)
    rms = fit.camera_rms_px
    if max(rms.values()) > max_rms_px:
        problems += _diagnose(rig, intrinsics, data, fit, max_rms_px)
    if problems:
        return StartupResult(False, problems, camera_rms_px=rms)
    return StartupResult(True, [], fit.T_world_table, rms)


def _diagnose(rig, intrinsics, data, fit, limit):
    """Say whether one target or particular cameras explain the disagreement."""
    # Does dropping a single target make everything agree? Then the target moved.
    names = sorted(fit.target_rms_px)
    for name in names:
        rest = {s: tuple(a[n != name] for a in (p, x, n)) for s, (p, x, n) in data.items()}
        rest = {s: v for s, v in rest.items() if len(v[1])}
        if len(names) > 2 and max(fit_table(rig, rest, intrinsics).camera_rms_px.values()) <= limit:
            return [f"Target {name} does not match its calibrated position on the table"]
    # Otherwise remove the worst cameras one at a time until the rest agree.
    kept, removed = dict(data), []
    while len(kept) > 2:
        trials = {s: fit_table(rig, {k: v for k, v in kept.items() if k != s}, intrinsics)
                  for s in kept}
        worst = min(trials, key=lambda s: max(trials[s].camera_rms_px.values()))
        removed.append(worst)
        del kept[worst]
        if max(trials[worst].camera_rms_px.values()) <= limit:
            if len(kept) > len(removed):
                return [f"Camera {s} disagrees with the rest of the rig (moved or bumped?)"
                        for s in sorted(removed)]
            break
    return ["Cameras disagree and the faulty one cannot be identified; recalibrate the rig"]
