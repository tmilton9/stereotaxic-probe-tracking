"""Rigid MRI-to-camera registration from unlabeled marker positions.

No motion may follow until a surgeon has seen the errors and confirmed.
"""
from dataclasses import dataclass, field
from itertools import combinations, permutations

import numpy as np

from .geometry import apply


class RegistrationError(RuntimeError):
    pass


def fit_rigid(source, target):
    """Least-squares rotation and shift (never a reflection): target = T @ source."""
    cs, ct = source.mean(0), target.mean(0)
    U, _, Vt = np.linalg.svd((source - cs).T @ (target - ct))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    T = np.eye(4)
    T[:3, :3] = Vt.T @ D @ U.T
    T[:3, 3] = ct - T[:3, :3] @ cs
    return T


def _pairs(T, mri, camera, tolerance):
    """One-to-one nearest matches within tolerance, closest first."""
    d = np.linalg.norm(apply(T, mri)[:, None] - camera[None], axis=2)
    out, used_m, used_c = [], set(), set()
    for flat in np.argsort(d, axis=None):
        i, j = np.unravel_index(flat, d.shape)
        if d[i, j] > tolerance:
            break
        if i not in used_m and j not in used_c:
            out.append((int(i), int(j)))
            used_m.add(i)
            used_c.add(j)
    return out


def _search(mri, camera, tolerance):
    """All distinct pairings found from triangles with matching side lengths."""
    dm = np.linalg.norm(mri[:, None] - mri[None], axis=2)
    triples = np.array(list(permutations(range(len(mri)), 3)))
    sides = np.stack([dm[triples[:, a], triples[:, b]] for a, b in ((0, 1), (1, 2), (2, 0))], 1)
    found = {}
    for c in combinations(range(len(camera)), 3):
        pts = camera[list(c)]
        want = np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1)
        if want.min() < 25:
            continue  # tiny triangles give poor orientation
        for m in triples[np.all(np.abs(sides - want) < 2 * tolerance, axis=1)]:
            pairs = _pairs(fit_rigid(mri[m], pts), mri, camera, 2 * tolerance)
            if len(pairs) < 3:
                continue
            for _ in range(2):  # refit on everything matched
                i, j = map(list, zip(*pairs))
                T = fit_rigid(mri[i], camera[j])
                pairs = _pairs(T, mri, camera, tolerance)
                if len(pairs) < 3:
                    break
            else:
                i, j = map(list, zip(*pairs))
                T = fit_rigid(mri[i], camera[j])
                rms = np.sqrt(np.mean(np.sum((apply(T, mri[i]) - camera[j]) ** 2, axis=1)))
                found[frozenset(pairs)] = (len(pairs), float(rms), T, sorted(pairs))
    return sorted(found.values(), key=lambda f: (-f[0], f[1]))


def expected_tre(fiducials, targets, fle_mm):
    """Expected RMS target error (Fitzpatrick et al. 1998) for marker error fle_mm."""
    center = fiducials.mean(0)
    centered = fiducials - center
    axes = np.linalg.svd(centered, full_matrices=False)[2]
    def off_axis(p, axis):
        return np.sum(p ** 2, axis=-1) - (p @ axis) ** 2
    f2 = np.array([off_axis(centered, a).mean() for a in axes])
    d2 = np.stack([off_axis(np.atleast_2d(targets) - center, a) for a in axes], axis=1)
    return np.sqrt(fle_mm ** 2 / len(fiducials) * (1 + (d2 / f2).sum(1) / 3))


@dataclass
class Registration:
    T_world_mri: np.ndarray
    matches: list            # (MRI index, camera index)
    dropped_mri: list        # MRI markers with no trustworthy camera match
    fre_mm: float
    fle_mm: float            # marker error assumed for the target estimate
    tre_mm: float            # expected error at the planned target
    confirmed_by: str | None = field(default=None)

    @property
    def motion_allowed(self):
        return self.confirmed_by is not None

    def confirm(self, surgeon):
        if not surgeon:
            raise ValueError("A named surgeon must confirm")
        self.confirmed_by = surgeon


def register(mri, camera, target_mri, anterior_world, superior_world, tolerance_mm=1.5,
             min_matches=6, fle_floor_mm=0.3, max_tre_mm=1.0) -> Registration:
    """anterior_world / superior_world: which way the patient faces, stated independently
    of the images (from the head-frame setup)."""
    if min(len(mri), len(camera)) < min_matches:
        raise RegistrationError(f"Need {min_matches} markers; MRI has {len(mri)}, "
                                f"cameras see {len(camera)}")
    found = _search(mri, camera, tolerance_mm)
    mirrored = _search(mri * [-1, 1, 1], camera, tolerance_mm)
    if mirrored and mirrored[0][0] >= min_matches and (
            not found or (mirrored[0][0], -mirrored[0][1]) > (found[0][0], -found[0][1])):
        raise RegistrationError("A mirrored MRI fits better: check left/right in the scan")
    if not found or found[0][0] < min_matches:
        raise RegistrationError("No pairing matches enough markers")
    count, rms, T, pairs = found[0]
    if len(found) > 1:
        next_count, next_rms = found[1][:2]
        clear = count - next_count >= 2 or next_rms > max(2 * rms, rms + 0.5)
        if not clear:
            raise RegistrationError("Ambiguous: a second pairing fits almost as well")
    for axis, expected, name in (([0, 1, 0], anterior_world, "front/back"),
                                 ([0, 0, 1], superior_world, "up/down")):
        expected = np.asarray(expected, float) / np.linalg.norm(expected)
        if (T[:3, :3] @ axis) @ expected < np.cos(np.radians(45)):
            raise RegistrationError(f"Orientation check failed ({name})")
    i = [p[0] for p in pairs]
    fle = max(fle_floor_mm, rms * np.sqrt(count / (count - 2)))
    tre = float(expected_tre(mri[i], target_mri, fle)[0])
    if tre > max_tre_mm:
        raise RegistrationError(f"Expected target error {tre:.2f} mm exceeds {max_tre_mm} mm")
    return Registration(T, pairs, sorted(set(range(len(mri))) - set(i)), rms, float(fle), tre)
