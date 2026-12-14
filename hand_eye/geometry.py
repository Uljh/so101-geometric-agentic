"""3D geometry utilities: Kabsch rigid fit, ray-plane intersection, and camera projection."""
from __future__ import annotations

import json
from pathlib import Path
import cv2
import numpy as np


def invert_T(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=float)
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4, dtype=float)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv


def kabsch_rigid_transform(P_src: np.ndarray, P_dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find rigid transform T (4x4) minimizing sum || (R @ p_src + t) - p_dst ||^2.

    Args:
        P_src: (N, 3) points in source frame (e.g., board frame)
        P_dst: (N, 3) points in destination frame (e.g., base frame)

    Returns:
        T_dst_src (4x4), per-point Euclidean residuals (N,) in meters
    """
    src = np.asarray(P_src, dtype=float)
    dst = np.asarray(P_dst, dtype=float)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3 or len(src) < 3:
        raise ValueError(f"Expected (N>=3, 3) point pairs, got {src.shape} and {dst.shape}")
    c_src = src.mean(axis=0)
    c_dst = dst.mean(axis=0)
    X = src - c_src
    Y = dst - c_dst
    H = X.T @ Y
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = c_dst - R @ c_src
    T = np.eye(4, dtype=float)
    T[:3, :3] = R
    T[:3, 3] = t
    pred = (src @ R.T) + t
    residuals = np.linalg.norm(pred - dst, axis=1)
    return T, residuals


def fit_plane_from_points(points: np.ndarray, up_hint: np.ndarray = np.array([0.0, 0.0, 1.0])) -> tuple[np.ndarray, float]:
    """Fit plane n^T x + d = 0 to (N, 3) points with ||n|| = 1 and n · up_hint >= 0."""
    pts = np.asarray(points, dtype=float)
    centroid = pts.mean(axis=0)
    _, _, Vt = np.linalg.svd(pts - centroid)
    n = Vt[-1]
    n = n / np.linalg.norm(n)
    if float(np.dot(n, up_hint)) < 0:
        n = -n
    d = -float(np.dot(n, centroid))
    return n, d


def project_point_base_to_pixel(
    p_base: np.ndarray,
    T_base_cam: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
) -> tuple[np.ndarray | None, float]:
    """Project a 3D point in base_link frame into image pixel (u, v). Returns (uv, z_cam)."""
    T_cam_base = invert_T(T_base_cam)
    p_cam = T_cam_base[:3, :3] @ np.asarray(p_base, dtype=float).reshape(3) + T_cam_base[:3, 3]
    if p_cam[2] <= 1e-4:
        return None, float(p_cam[2])
    rvec = np.zeros((3, 1), dtype=float)
    tvec = np.zeros((3, 1), dtype=float)
    img_pts, _ = cv2.projectPoints(p_cam.reshape(1, 1, 3), rvec, tvec, K, D)
    return img_pts.reshape(2), float(p_cam[2])


def pixel_to_ray_base(
    u: float,
    v: float,
    T_base_cam: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert pixel (u, v) to (ray_origin_base, unit_ray_dir_base)."""
    pt = np.array([[[float(u), float(v)]]], dtype=np.float64)
    undist = cv2.undistortPoints(pt, K, D).reshape(2)
    dir_cam = np.array([undist[0], undist[1], 1.0], dtype=float)
    dir_cam /= np.linalg.norm(dir_cam)
    origin_base = T_base_cam[:3, 3].copy()
    dir_base = T_base_cam[:3, :3] @ dir_cam
    dir_base /= np.linalg.norm(dir_base)
    return origin_base, dir_base


def pixel_to_plane_base(
    u: float,
    v: float,
    T_base_cam: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
    plane_n: np.ndarray,
    plane_d: float,
    height_offset_m: float = 0.0,
) -> np.ndarray | None:
    """Intersect camera ray from pixel (u, v) with plane shifted by height_offset_m along plane_n."""
    origin, direction = pixel_to_ray_base(u, v, T_base_cam, K, D)
    n = np.asarray(plane_n, dtype=float).reshape(3)
    n = n / np.linalg.norm(n)
    denom = float(np.dot(n, direction))
    if abs(denom) < 1e-6:
        return None
    # Shifted plane: n · P + d = height_offset_m
    s = (float(height_offset_m) - float(plane_d) - float(np.dot(n, origin))) / denom
    if s <= 0:
        return None
    return origin + s * direction


def load_intrinsics(path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    meta = json.loads(Path(path).read_text(encoding="utf-8"))
    K = np.asarray(meta["camera_matrix"], dtype=float)
    D = np.asarray(meta["dist_coeffs"], dtype=float).reshape(-1)
    return K, D, meta


def load_hand_eye(path: Path) -> dict:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    raw["T_base_top"] = np.asarray(raw["T_base_top"], dtype=float)
    raw["T_base_board"] = np.asarray(raw["T_base_board"], dtype=float)
    raw["T_top_board"] = np.asarray(raw["T_top_board"], dtype=float)
    raw["table_plane_n"] = np.asarray(raw["table_plane_n"], dtype=float)
    raw["table_plane_d"] = float(raw["table_plane_d"])
    raw["joint_offsets_rad"] = np.asarray(raw.get("joint_offsets_rad", [0.0] * 5), dtype=float)
    return raw
