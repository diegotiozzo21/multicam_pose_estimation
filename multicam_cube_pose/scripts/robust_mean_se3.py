#!/usr/bin/env python3
"""Robust weighted Riemannian mean on SE(3) using manif only."""

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import manifpy as manif  # type: ignore


def _pose_inv(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv


def _rotmat_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Convert a rotation matrix to quaternion in manif order [x, y, z, w]."""
    tr = float(np.trace(R))
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s

    q = np.array([x, y, z, w], dtype=float)
    n = np.linalg.norm(q)
    if n < 1e-15:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    return q / n


def _se3_log(T: np.ndarray) -> np.ndarray:
    t = np.asarray(T[:3, 3], dtype=float).reshape(3)
    q_xyzw = _rotmat_to_quat_xyzw(np.asarray(T[:3, :3], dtype=float))
    pose = manif.SE3(t, q_xyzw)  # type: ignore[attr-defined]
    return np.asarray(pose.log().coeffs(), dtype=float).reshape(6)


def _se3_exp(xi: np.ndarray) -> np.ndarray:
    pose = manif.SE3Tangent(np.asarray(xi, dtype=float))  # type: ignore[attr-defined]
    mat = pose.exp().transform()  # type: ignore[operator]
    return np.asarray(mat, dtype=float).reshape(4, 4)


def _robust_weight(r: float, kernel: str, c: float) -> float:
    if kernel == "cauchy":
        return 1.0 / (1.0 + (r / c) ** 2)
    if kernel == "huber":
        return 1.0 if r <= c else c / max(r, 1e-15)
    if kernel == "tukey":
        if r >= c:
            return 0.0
        z = 1.0 - (r / c) ** 2
        return z * z
    raise ValueError(f"Unknown kernel: {kernel}")


def _poses_list_from_iterable(poses: Iterable[np.ndarray]) -> List[np.ndarray]:
    poses_list = [np.asarray(T, dtype=float) for T in poses]
    if not poses_list:
        raise ValueError("poses must contain at least one transform")
    for T in poses_list:
        if T.shape != (4, 4):
            raise ValueError("Each pose must be shape (4,4)")
        if not np.allclose(T[3], np.array([0.0, 0.0, 0.0, 1.0]), atol=1e-9):
            raise ValueError("Each pose must be a homogeneous SE(3) matrix")
    return poses_list


def _base_weights_array(
    n: int, base_weights: Optional[Sequence[float]]
) -> np.ndarray:
    if base_weights is None:
        return np.ones(n, dtype=float)
    base_w = np.asarray(base_weights, dtype=float).reshape(-1)
    if base_w.shape[0] != n:
        raise ValueError(f"base_weights must have length {n}")
    if np.any(base_w < 0.0):
        raise ValueError("base_weights must be non-negative")
    return base_w


def tangents_and_effective_weights(
    T_mean: np.ndarray,
    poses_list: Sequence[np.ndarray],
    base_w: np.ndarray,
    *,
    kernel: str,
    c: float,
    sigma_t: float,
    sigma_r: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Log-coordinates of each pose relative to ``T_mean`` and robust effective weights.

    For each pose ``T_i``, ``xi_i = log(T_mean^{-1} T_i)`` (6-vector, manif convention).
    The robust weight matches one Gauss–Newton-style iteration of
    :func:`robust_riemannian_mean_se3`.
    """
    T_mean = np.asarray(T_mean, dtype=float)
    T_inv = _pose_inv(T_mean)
    n = len(poses_list)
    xis = np.zeros((n, 6), dtype=float)
    w_eff = np.zeros(n, dtype=float)
    for i, T_i in enumerate(poses_list):
        xi_i = _se3_log(T_inv @ T_i)
        rho = xi_i[:3]
        phi = xi_i[3:]
        r = np.sqrt((np.linalg.norm(rho) / sigma_t) ** 2 + (np.linalg.norm(phi) / sigma_r) ** 2)
        w_r = _robust_weight(float(r), kernel=kernel, c=c)
        xis[i] = xi_i
        w_eff[i] = float(base_w[i]) * w_r
    return xis, w_eff


def compute_tangent_covariance_at_mean(
    poses: Iterable[np.ndarray],
    T_mean: np.ndarray,
    base_weights: Optional[Sequence[float]] = None,
    *,
    kernel: str = "cauchy",
    c: float = 2.5,
    sigma_t: float = 1.0,
    sigma_r: float = 1.0,
    eigenvalue_floor: float = 1e-12,
) -> np.ndarray:
    """Weighted covariance of tangent residuals at a fixed mean pose (6×6, row-major order).

    Uses the same per-sample robust weights as :func:`robust_riemannian_mean_se3` at
    ``T_mean``. Let ``xi_i`` be ``log(T_mean^{-1} T_i)``, ``w_i`` the effective weights,
    ``w = sum_i w_i``, ``bar_xi = (1/w) sum_i w_i xi_i``. Returns

        ``(1/w) sum_i w_i (xi_i - bar_xi)(xi_i - bar_xi)^T``,

    symmetrized, then projected to positive semidefinite with ``eigenvalue_floor`` on
    eigenvalues (safe for RViz ``PoseWithCovariance``).
    """
    poses_list = _poses_list_from_iterable(poses)
    n = len(poses_list)
    base_w = _base_weights_array(n, base_weights)
    xis, w_eff = tangents_and_effective_weights(
        T_mean,
        poses_list,
        base_w,
        kernel=kernel,
        c=c,
        sigma_t=sigma_t,
        sigma_r=sigma_r,
    )
    w_sum = float(np.sum(w_eff))
    eps = 1e-15
    if w_sum < eps:
        raise RuntimeError("All effective weights are zero. Relax robust settings.")
    xi_bar = np.sum(w_eff[:, None] * xis, axis=0) / w_sum
    centered = xis - xi_bar
    cov = np.zeros((6, 6), dtype=float)
    for i in range(n):
        d = centered[i]
        cov += float(w_eff[i]) * np.outer(d, d)
    cov /= w_sum
    cov = 0.5 * (cov + cov.T)
    evals, evecs = np.linalg.eigh(cov)
    evals = np.maximum(evals, float(eigenvalue_floor))
    cov = (evecs * evals) @ evecs.T
    return cov


@dataclass
class MeanInfo:
    converged: bool
    iterations: int
    final_step_norm: float
    step_norm_history: Sequence[float]
    used_manif: bool = True


def robust_riemannian_mean_se3(
    poses: Iterable[np.ndarray],
    base_weights: Optional[Sequence[float]] = None,
    kernel: str = "cauchy",
    c: float = 0.5,
    sigma_t: float = 1.0,
    sigma_r: float = 1.0,
    max_iters: int = 100,
    tol: float = 1e-9,
    init_pose: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, MeanInfo]:
    """Compute robust weighted Riemannian mean on SE(3) with log-exp iterations.

    Args:
        poses: Iterable of homogeneous (4,4) SE(3) matrices.
        base_weights: Optional per-pose static weights.
        kernel: One of {"cauchy", "huber", "tukey"}.
        c: Robust kernel parameter (normalized residual scale).
        sigma_t: Translation normalization scale.
        sigma_r: Rotation normalization scale in radians.
        max_iters: Maximum number of optimization iterations.
        tol: Convergence threshold on ||delta||_2 in tangent space.
        init_pose: Optional starting guess.
    """
    poses_list = _poses_list_from_iterable(poses)
    n = len(poses_list)
    base_w = _base_weights_array(n, base_weights)

    T_mean = poses_list[0].copy() if init_pose is None else np.asarray(init_pose, dtype=float).copy()
    history = []
    eps = 1e-15

    for it in range(max_iters):
        xis_arr, w_arr = tangents_and_effective_weights(
            T_mean,
            poses_list,
            base_w,
            kernel=kernel,
            c=c,
            sigma_t=sigma_t,
            sigma_r=sigma_r,
        )
        denom = float(np.sum(w_arr))
        if denom < eps:
            raise RuntimeError("All effective weights are zero. Relax robust settings.")
        delta = np.sum(w_arr[:, None] * xis_arr, axis=0) / denom
        step_norm = float(np.linalg.norm(delta))
        history.append(step_norm)
        T_mean = T_mean @ _se3_exp(delta)
        if step_norm < tol:
            return T_mean, MeanInfo(
                converged=True,
                iterations=it + 1,
                final_step_norm=step_norm,
                step_norm_history=tuple(history),
                used_manif=True,
            )

    return T_mean, MeanInfo(
        converged=False,
        iterations=max_iters,
        final_step_norm=history[-1],
        step_norm_history=tuple(history),
        used_manif=True,
    )
