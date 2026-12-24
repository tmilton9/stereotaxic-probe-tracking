"""Calibration targets (rigid groups of ArUco markers) and their detection."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

DICTIONARY_FILE = (Path(__file__).resolve().parents[1] / "markers"
                   / "aruco_256_marker_set" / "aruco_256_custom_dictionary.yml")


def load_dictionary(path=DICTIONARY_FILE):
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise FileNotFoundError(path)
    dictionary = cv2.aruco.Dictionary()
    if not dictionary.readDictionary(fs.root()):
        raise ValueError(f"Not an ArUco dictionary: {path}")
    return dictionary


@dataclass(frozen=True)
class Target:
    """A flat grid of markers. Units are millimeters; z points out of the face."""
    name: str
    first_id: int
    columns: int = 2
    rows: int = 2
    marker_mm: float = 20.0   # use the MEASURED printed size
    gap_mm: float = 8.0

    def marker_corners(self) -> dict[int, np.ndarray]:
        """Corners of each marker, in ArUco order (clockwise from top left)."""
        pitch = self.marker_mm + self.gap_mm
        width = self.columns * pitch - self.gap_mm
        height = self.rows * pitch - self.gap_mm
        s = self.marker_mm
        out = {}
        for r in range(self.rows):
            for c in range(self.columns):
                x, y = c * pitch - width / 2, height / 2 - r * pitch
                out[self.first_id + r * self.columns + c] = np.array(
                    [[x, y, 0], [x + s, y, 0], [x + s, y - s, 0], [x, y - s, 0]], float)
        return out


class Detector:
    def __init__(self, targets: list[Target], dictionary=None):
        self.targets = {t.name: t for t in targets}
        self.owner = {}
        for t in targets:
            for marker_id, corners in t.marker_corners().items():
                if marker_id in self.owner:
                    raise ValueError(f"Marker ID {marker_id} is used by two targets")
                self.owner[marker_id] = (t.name, corners)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 4
        self.detector = cv2.aruco.ArucoDetector(dictionary or load_dictionary(), params)

    def detect(self, image) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """{target name: (Nx3 target-frame points, Nx2 pixels)}."""
        corners, ids, _ = self.detector.detectMarkers(image)
        found: dict[str, list] = {}
        if ids is not None:
            for quad, marker_id in zip(corners, ids.ravel()):
                if int(marker_id) in self.owner:
                    name, points = self.owner[int(marker_id)]
                    found.setdefault(name, []).append((points, quad.reshape(4, 2)))
        return {name: (np.vstack([p for p, _ in v]), np.vstack([q for _, q in v]).astype(float))
                for name, v in found.items()}
