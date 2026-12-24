"""Thin camera layer: the rest of the system asks only for frames and camera IDs.

A new camera type needs one class with `serial` and `grab()`, plus a discovery
function registered with `register_driver`.
"""
from typing import Callable, Protocol

import numpy as np


class Camera(Protocol):
    serial: str

    def grab(self) -> np.ndarray:
        """Return one grayscale frame."""


_drivers: list[Callable[[], list[Camera]]] = []


def register_driver(discover: Callable[[], list[Camera]]) -> None:
    _drivers.append(discover)


def discover_cameras() -> list[Camera]:
    found = [camera for discover in _drivers for camera in discover()]
    serials = [c.serial for c in found]
    if len(set(serials)) != len(serials):
        raise RuntimeError(f"Duplicate camera serial numbers: {serials}")
    return sorted(found, key=lambda c: c.serial)


def grab_all(cameras: list[Camera]) -> dict[str, np.ndarray]:
    """One frame per camera. Real drivers must use a shared hardware trigger."""
    return {c.serial: c.grab() for c in cameras}
