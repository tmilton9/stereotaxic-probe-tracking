"""Rigid transforms. T_a_b is a 4x4 matrix taking points in frame b to frame a."""
import cv2
import numpy as np


def transform(rvec, tvec):
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, float))[0]
    T[:3, 3] = np.ravel(tvec)
    return T


def to_params(T):
    return np.concatenate([cv2.Rodrigues(T[:3, :3])[0].ravel(), T[:3, 3]])


def apply(T, points):
    return points @ T[:3, :3].T + T[:3, 3]


def rotation_deg(T_a, T_b):
    return float(np.degrees(np.linalg.norm(cv2.Rodrigues(T_a[:3, :3].T @ T_b[:3, :3])[0])))
