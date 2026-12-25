"""Skull markers in camera images: a white dot inside a black disc, with no ID."""
import cv2
import numpy as np


def detect_dots(image, min_diameter_px=10, max_diameter_px=40):
    binary = cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 101, 20)
    contours, tree = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = []
    for contour, info in zip(contours, tree[0] if tree is not None else []):
        if info[3] < 0 or len(contour) < 12:     # only holes inside a dark region
            continue
        (x, y), axes, _ = cv2.fitEllipse(contour)
        if not (min_diameter_px * 0.4 <= min(axes) and max(axes) <= max_diameter_px):
            continue
        fill = cv2.contourArea(contour) / (np.pi / 4 * axes[0] * axes[1])
        if not 0.8 < fill < 1.15:
            continue
        # Refine with the brightness-weighted centroid.
        r = int(np.ceil(max(axes) / 2)) + 2
        x0, y0 = int(round(x)) - r, int(round(y)) - r
        if x0 < 0 or y0 < 0 or x0 + 2 * r >= image.shape[1] or y0 + 2 * r >= image.shape[0]:
            continue
        patch = image[y0:y0 + 2 * r + 1, x0:x0 + 2 * r + 1].astype(float)
        weight = np.clip(patch - (patch.max() + patch.min()) / 2, 0, None)
        yy, xx = np.mgrid[:2 * r + 1, :2 * r + 1]
        near = (xx + x0 - x) ** 2 + (yy + y0 - y) ** 2 <= (max(axes) / 2 + 1.5) ** 2
        weight *= near
        if weight.sum() > 0:
            out.append([x0 + (weight * xx).sum() / weight.sum(),
                        y0 + (weight * yy).sum() / weight.sum()])
    return np.array(out).reshape(-1, 2)


def _solve(rows):
    h = np.linalg.svd(np.array(rows))[2][-1]
    return h[:3] / h[3]


def triangulate(rig_cameras, intrinsics, dots, max_error_px=1.5, min_cameras=3):
    """dots: {serial: Nx2 pixels}. Returns world points confirmed by several cameras."""
    serials = sorted(s for s in dots if len(dots[s]))
    rays = {s: cv2.undistortPoints(dots[s].reshape(-1, 1, 2), intrinsics[s].matrix,
                                   intrinsics[s].distortion).reshape(-1, 2) for s in serials}

    def rows(s, i):
        P, (x, y) = rig_cameras[s][:3], rays[s][i]
        return [x * P[2] - P[0], y * P[2] - P[1]]

    def nearest(s, point):
        p = rig_cameras[s][:3, :3] @ point + rig_cameras[s][:3, 3]
        if p[2] <= 0:
            return None, np.inf
        d = np.linalg.norm(rays[s] - p[:2] / p[2], axis=1) * intrinsics[s].matrix[0, 0]
        return int(d.argmin()), float(d.min())

    candidates = []
    for a, first in enumerate(serials):
        for second in serials[a + 1:]:
            for i in range(len(rays[first])):
                for j in range(len(rays[second])):
                    point = _solve(rows(first, i) + rows(second, j))
                    support = {s: nearest(s, point) for s in serials}
                    used = {s: k for s, (k, e) in support.items() if e <= max_error_px}
                    if len(used) >= min_cameras:
                        error = np.mean([support[s][1] for s in used])
                        candidates.append((-len(used), error, used))
    points, taken = [], set()
    for _, _, used in sorted(candidates, key=lambda c: c[:2]):
        keys = set(used.items())
        if not keys & taken:
            taken |= keys
            points.append(_solve([r for s, i in used.items() for r in rows(s, i)]))
    return np.array(points).reshape(-1, 3)
