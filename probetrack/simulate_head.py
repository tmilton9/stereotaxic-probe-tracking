"""Phantom head with skull markers: an MRI volume and camera images. Testing only."""
import cv2
import numpy as np
from scipy import ndimage

from .geometry import apply

RADII = np.array([75.0, 95.0, 85.0])   # ellipsoid head, RAS mm
SPHERE_BELOW_FACE_MM = 2.0             # disc face to MRI sphere center


def _direction(azimuth_deg, elevation_deg):
    a, e = np.radians([azimuth_deg, elevation_deg])  # azimuth 0 = anterior, + = right
    return np.array([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)])


def marker_layout():
    """Disc face centers and normals, deliberately uneven."""
    angles = [(0, 15), (0, 48), (0, 79), (180, 57), (180, 25), (90, 44), (-90, 61), (90, 12),
              (-90, 17), (37, 22), (-52, 33), (128, 20), (-139, 41), (14, 63)]
    faces, normals = [], []
    for az, el in angles:
        d = _direction(az, el)
        skin = d / np.linalg.norm(d / RADII)
        n = skin / RADII ** 2
        n /= np.linalg.norm(n)
        faces.append(skin + n * 2 * SPHERE_BELOW_FACE_MM)
        normals.append(n)
    return np.array(faces), np.array(normals)


def mri_volume(faces, normals, noise=8.0, seed=0, voxel=1.0):
    low = np.array([-95.0, -115, -105])
    shape = (np.ceil(-2 * low / voxel)).astype(int)
    affine = np.diag([voxel, voxel, voxel, 1.0])
    affine[:3, 3] = low
    axes = [low[i] + voxel * np.arange(shape[i]) for i in range(3)]
    x, y, z = np.meshgrid(*axes, indexing="ij", sparse=True)
    r = np.sqrt((x / RADII[0]) ** 2 + (y / RADII[1]) ** 2 + (z / RADII[2]) ** 2)
    volume = (300 * np.clip((1 - r) * RADII.min() / voxel + 0.5, 0, 1)).astype(np.float32)
    for center in faces - normals * SPHERE_BELOW_FACE_MM:
        i0 = np.floor((center - low) / voxel).astype(int) - 3
        sub = (np.arange(8 * 4) + 0.5) / 4 - 0.5   # 4x finer sampling for partial volume
        g = np.stack(np.meshgrid(*[low[k] + voxel * (i0[k] + sub) for k in range(3)],
                                 indexing="ij"), -1)
        inside = (np.linalg.norm(g - center, axis=-1) <= 1.5).reshape(8, 4, 8, 4, 8, 4)
        fill = inside.mean((1, 3, 5))
        region = volume[tuple(slice(i, i + 8) for i in i0)]
        region[:] = region * (1 - fill) + 1000 * fill
    volume = ndimage.gaussian_filter(volume, 0.5)
    volume += np.random.default_rng(seed).normal(0, noise, volume.shape).astype(np.float32)
    return volume, affine


def render(camera, faces, normals, T_world_head):
    """Image from a SimCamera of the discs that face it (3 mm dot on a 5 mm disc)."""
    w, h = camera.size
    image = np.full((h, w), 120, np.uint8)
    angle = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    for face, normal in zip(faces, normals):
        center = apply(T_world_head, face)
        n = T_world_head[:3, :3] @ normal
        eye = -camera.pose[:3, :3].T @ camera.pose[:3, 3]
        if n @ (eye - center) / np.linalg.norm(eye - center) < 0.3:
            continue
        u = np.cross(n, [0.3, 0.5, 0.8])
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        for radius, shade in ((2.5, 20), (1.5, 235)):
            circle = center + radius * (np.cos(angle)[:, None] * u + np.sin(angle)[:, None] * v)
            px = cv2.projectPoints(apply(camera.pose, circle), np.zeros(3), np.zeros(3),
                                   camera.matrix, camera.distortion)[0].reshape(-1, 2)
            if px.min() < 0 or px[:, 0].max() >= w or px[:, 1].max() >= h:
                break
            cv2.fillPoly(image, [np.round(px * 256).astype(np.int32)], shade, cv2.LINE_AA, 8)
    image = cv2.GaussianBlur(image, (0, 0), 0.8).astype(np.float32)
    image += camera.rng.normal(0, camera.noise, image.shape).astype(np.float32)
    return np.clip(image, 0, 255).astype(np.uint8)
