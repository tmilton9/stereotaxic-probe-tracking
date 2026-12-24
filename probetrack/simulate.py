"""Rendered camera images of targets, with known ground truth. For testing only."""
import cv2
import numpy as np

from .geometry import apply, transform
from .targets import load_dictionary

TEXTURE_PX_PER_MM = 16


def look_at(position, point):
    """T_camera_world for a camera at `position` aimed at `point` (world z is up)."""
    z = np.subtract(point, position, dtype=float)
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0]) if abs(z[2]) < 0.999 else np.array([1.0, 0, 0])
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, np.cross(z, x), z])
    T[:3, 3] = -T[:3, :3] @ position
    return T


def texture(target, dictionary, margin_mm=6.0):
    corners = target.marker_corners()
    every = np.vstack(list(corners.values()))[:, :2]
    low, high = every.min(0) - margin_mm, every.max(0) + margin_mm
    s = TEXTURE_PX_PER_MM
    width, height = np.round((high - low) * s).astype(int)
    image = np.full((height, width), 235, np.uint8)
    side = int(round(target.marker_mm * s))
    for marker_id, c in corners.items():
        u, v = int(round((c[0, 0] - low[0]) * s)), int(round((high[1] - c[0, 1]) * s))
        marker = dictionary.generateImageMarker(marker_id, side, 1)
        image[v:v + side, u:u + side] = np.where(marker > 127, 235, 20)
    return image, low, high


class SimCamera:
    def __init__(self, serial, matrix, distortion, size, T_camera_world, noise=1.5, seed=0):
        self.serial, self.matrix, self.distortion = serial, matrix, np.asarray(distortion, float)
        self.size, self.pose, self.noise = size, T_camera_world, noise
        self.rng = np.random.default_rng(seed)
        self.scene = []  # list of (Target, T_world_target)
        self._dictionary = load_dictionary()

    def grab(self):
        w, h = self.size
        image = np.full((h, w), 110, np.float32)
        for target, T_world_target in self.scene:
            self._draw(image, target, self.pose @ T_world_target)
        image = cv2.GaussianBlur(image, (0, 0), 0.6)
        image += self.rng.normal(0, self.noise, image.shape).astype(np.float32)
        return np.clip(image, 0, 255).astype(np.uint8)

    def _draw(self, image, target, T):
        """Ray cast each pixel near the target onto its plane (2x2 supersampled)."""
        tex, low, high = texture(target, self._dictionary)
        outline = np.array([[low[0], low[1], 0], [high[0], low[1], 0],
                            [high[0], high[1], 0], [low[0], high[1], 0]])
        in_camera = apply(T, outline)
        normal = T[:3, 2]
        if in_camera[:, 2].min() <= 0 or normal @ T[:3, 3] >= 0:
            return  # behind the camera, or facing away
        px = cv2.projectPoints(in_camera, np.zeros(3), np.zeros(3), self.matrix,
                               self.distortion)[0].reshape(-1, 2)
        w, h = self.size
        u0, v0 = np.clip(np.floor(px.min(0)) - 3, 0, [w, h]).astype(int)
        u1, v1 = np.clip(np.ceil(px.max(0)) + 4, 0, [w, h]).astype(int)
        if u1 - u0 < 2 or v1 - v0 < 2:
            return
        n = 2
        u = u0 + (np.arange((u1 - u0) * n) + 0.5) / n - 0.5
        v = v0 + (np.arange((v1 - v0) * n) + 0.5) / n - 0.5
        grid = np.stack(np.meshgrid(u, v), -1).reshape(-1, 1, 2)
        rays = cv2.undistortPoints(grid, self.matrix, self.distortion).reshape(-1, 2)
        rays = np.column_stack([rays, np.ones(len(rays))])
        distance = (normal @ T[:3, 3]) / (rays @ normal)
        local = (rays * distance[:, None] - T[:3, 3]) @ T[:3, :3]
        shape = (len(v), len(u))
        map_x = ((local[:, 0] - low[0]) * TEXTURE_PX_PER_MM - 0.5).reshape(shape).astype(np.float32)
        map_y = ((high[1] - local[:, 1]) * TEXTURE_PX_PER_MM - 0.5).reshape(shape).astype(np.float32)
        color = cv2.remap(tex, map_x, map_y, cv2.INTER_LINEAR, borderValue=0).astype(np.float32)
        inside = ((map_x >= -0.5) & (map_x <= tex.shape[1] - 0.5)
                  & (map_y >= -0.5) & (map_y <= tex.shape[0] - 0.5)).astype(np.float32)
        size = (u1 - u0, v1 - v0)
        color = cv2.resize(color * inside, size, interpolation=cv2.INTER_AREA)
        cover = cv2.resize(inside, size, interpolation=cv2.INTER_AREA)
        region = image[v0:v1, u0:u1]
        region[:] = region * (1 - cover) + color


def table_pose(x=0.0, y=0.0, z=0.0, yaw_deg=0.0):
    return transform([0, 0, np.radians(yaw_deg)], [x, y, z])
