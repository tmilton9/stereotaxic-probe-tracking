"""Per-camera lens calibration from several views of one flat target."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Intrinsics:
    serial: str
    image_size: tuple[int, int]  # width, height
    matrix: np.ndarray
    distortion: np.ndarray
    rms_px: float = 0.0

    def record(self):
        return vars(self).copy()

    @classmethod
    def from_record(cls, r):
        return cls(r["serial"], tuple(r["image_size"]), np.array(r["matrix"]),
                   np.array(r["distortion"]), r["rms_px"])


def calibrate(serial, image_size, views, min_views=10) -> Intrinsics:
    """views: list of (Nx3 flat target points, Nx2 pixels), at varied tilts and positions."""
    views = [v for v in views if len(v[0]) >= 8]
    if len(views) < min_views:
        raise ValueError(f"{serial}: only {len(views)} usable views, need {min_views}")
    rms, matrix, distortion, *_ = cv2.calibrateCamera(
        [v[0].astype(np.float32) for v in views], [v[1].astype(np.float32) for v in views],
        image_size, None, None)
    return Intrinsics(serial, tuple(image_size), matrix, distortion.ravel(), float(rms))
