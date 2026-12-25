import numpy as np
import pytest

from probetrack import mri
from probetrack.geometry import apply, transform
from probetrack.registration import RegistrationError, register
from probetrack.simulate_head import SPHERE_BELOW_FACE_MM, marker_layout, mri_volume

FACES, NORMALS = marker_layout()
T = transform([0.1, -0.2, 2.2], [30, -40, 90])
TARGET = np.array([10.0, 0, 0])
UP = [0, 0, 1]
ANTERIOR = T[:3, :3] @ [0, 1, 0]


def seen(points=FACES, noise=0.15, seed=0):
    rng = np.random.default_rng(seed)
    return rng.permutation(apply(T, points) + rng.normal(0, noise, points.shape))


def run(camera, markers=FACES, **kw):
    return register(markers, camera, TARGET, ANTERIOR, UP, **kw)


@pytest.mark.parametrize("seed", range(5))
def test_recovers_pose_without_ids_and_waits_for_surgeon(seed):
    result = run(seen(seed=seed))
    assert len(result.matches) == len(FACES)
    assert np.linalg.norm(apply(result.T_world_mri, TARGET[None]) - apply(T, TARGET[None])) < 0.3
    assert not result.motion_allowed
    result.confirm("test surgeon")
    assert result.motion_allowed


def test_drops_a_moved_sticker_and_a_false_point():
    moved = FACES.copy()
    moved[4] += [5, 0, 0]
    camera = np.vstack([seen(moved), [[0, 0, 0]]])
    result = run(camera)
    assert result.dropped_mri == [4]


def test_tolerates_hidden_markers():
    assert len(run(seen()[:9]).matches) == 9


def test_refuses_too_few_markers():
    with pytest.raises(RegistrationError, match="Need 6"):
        run(seen()[:5])


def test_refuses_mirrored_scan():
    with pytest.raises(RegistrationError, match="mirrored"):
        run(seen(), markers=FACES * [-1, 1, 1])


def test_refuses_wrong_orientation():
    with pytest.raises(RegistrationError, match="front/back"):
        register(FACES, seen(), TARGET, -ANTERIOR, UP)


def test_refuses_evenly_spaced_ring():
    a = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    ring = np.column_stack([80 * np.cos(a), 80 * np.sin(a), np.zeros(8)])
    with pytest.raises(RegistrationError, match="Ambiguous|mirrored"):
        run(seen(ring), markers=ring)


def test_finds_spheres_in_mri_and_corrects_disc_offset():
    volume, affine = mri_volume(FACES, NORMALS)
    spheres = mri.find_spheres(volume, affine, 550)
    assert len(spheres) == len(FACES)
    faces = spheres + SPHERE_BELOW_FACE_MM * mri.surface_normals(volume, affine, spheres, 150)
    error = np.linalg.norm(faces[:, None] - FACES[None], axis=2).min(1)
    assert error.max() < 0.4
