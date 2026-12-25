"""Find marker spheres in an MRI volume. Coordinates are RAS millimeters:
+x patient right, +y anterior, +z superior."""
import numpy as np
from scipy import ndimage


def to_mm(affine, voxels):
    return voxels @ affine[:3, :3].T + affine[:3, 3]


def find_spheres(volume, affine, threshold, diameter_mm=3.0):
    """Intensity-weighted centers of bright blobs of about the expected size."""
    labels, count = ndimage.label(volume > threshold)
    expected = np.pi / 6 * diameter_mm ** 3 / abs(np.linalg.det(affine[:3, :3]))
    centers = []
    for index, box in enumerate(ndimage.find_objects(labels), start=1):
        size = int((labels[box] == index).sum())
        if not 0.4 * expected <= size <= 2.0 * expected:
            continue
        # Include the partial-volume rim around the blob.
        box = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in box)
        near = ndimage.binary_dilation(labels[box] == index)
        data = volume[box]
        background = np.median(data[~near]) if (~near).any() else 0
        weight = np.where(near, np.clip(data - background, 0, None), 0)
        voxel = np.array(ndimage.center_of_mass(weight)) + [s.start for s in box]
        centers.append(to_mm(affine, voxel))
    return np.array(centers).reshape(-1, 3)


def surface_normals(volume, affine, points, skin_level, sigma_mm=4.0):
    """Outward head-surface direction next to each point.

    Needed because the MRI sphere sits below the camera-visible disc face.
    """
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    smooth = ndimage.gaussian_filter((volume > skin_level).astype(np.float32), sigma_mm / spacing)
    gradient = np.gradient(smooth)
    inverse = np.linalg.inv(affine)
    voxels = (points @ inverse[:3, :3].T + inverse[:3, 3]).T
    g = np.stack([ndimage.map_coordinates(a, voxels, order=1) for a in gradient], axis=1)
    normals = -g @ np.linalg.inv(affine[:3, :3])  # voxel gradient -> mm
    return normals / np.linalg.norm(normals, axis=1, keepdims=True)
