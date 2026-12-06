"""Simple Stage S0 spherical viewport baselines (zero learned weights).

All baselines operate on 3D unit-sphere history `hist` of shape `(M + 1, 3)` or
batched `(B, M + 1, 3)` ending at `p_t = hist[..., -1, :]`, and return unit-sphere
forecasts of shape `(horizon, 3)` or `(B, horizon, 3)`.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from vpf.protocol import DEFAULT_PROTOCOL, normalize_xyz


def _as_batch(hist: np.ndarray) -> tuple[np.ndarray, bool]:
    arr = normalize_xyz(np.asarray(hist, dtype=np.float64))
    if arr.ndim == 2:
        return arr[None, :, :], True
    if arr.ndim == 3:
        return arr, False
    raise ValueError(f"Expected 2D or 3D history array, got shape {arr.shape}")


def predict_static(
    hist: np.ndarray,
    horizon: int = DEFAULT_PROTOCOL.HORIZON_STEPS,
    dt: float = DEFAULT_PROTOCOL.SAMPLING_RATE_SEC,  # noqa: ARG001 - signature parity
) -> np.ndarray:
    """No-motion baseline: repeat current unit viewing direction `p_t` for all horizons."""
    batch, was_2d = _as_batch(hist)
    p_t = batch[:, -1, :]
    preds = np.repeat(p_t[:, None, :], horizon, axis=1)
    return preds[0] if was_2d else preds


def predict_linear_ls(
    hist: np.ndarray,
    horizon: int = DEFAULT_PROTOCOL.HORIZON_STEPS,
    dt: float = DEFAULT_PROTOCOL.SAMPLING_RATE_SEC,
    k: int = DEFAULT_PROTOCOL.M_HISTORY_DEFAULT,
) -> np.ndarray:
    """Geodesic constant-angular-velocity extrapolation via tangent-plane OLS over last `k` intervals."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}")
    batch, was_2d = _as_batch(hist)
    if batch.shape[1] < k + 1:
        raise ValueError(f"Need at least k + 1 = {k + 1} history points, got {batch.shape[1]}")

    p_t = batch[:, -1, :]  # (B, 3)
    v_num = np.zeros_like(p_t)
    denom = 0.0

    for j in range(1, k + 1):
        p_prev = batch[:, -1 - j, :]
        c_j = np.clip(np.sum(p_t * p_prev, axis=-1), -1.0, 1.0)
        w_j = p_prev - c_j[:, None] * p_t
        w_norm = np.linalg.norm(w_j, axis=-1)
        alpha_j = np.arctan2(w_norm, c_j)

        valid = (w_norm >= 1e-8) & (alpha_j >= 1e-8) & (alpha_j <= np.pi - 1e-6)
        u_j = np.zeros_like(p_t)
        if np.any(valid):
            u_j[valid] = alpha_j[valid, None] * (w_j[valid] / w_norm[valid, None])

        tj = -float(j) * dt
        v_num += tj * u_j
        denom += tj * tj

    v_t = v_num / denom
    # Keep velocity strictly tangent to p_t against floating-point drift.
    v_t = v_t - np.sum(v_t * p_t, axis=-1, keepdims=True) * p_t
    omega = np.linalg.norm(v_t, axis=-1)  # (B,)

    dir_t = np.zeros_like(v_t)
    moving = omega >= 1e-8
    if np.any(moving):
        dir_t[moving] = v_t[moving] / omega[moving, None]

    h_dt = np.arange(1, horizon + 1, dtype=np.float64)[None, :] * dt  # (1, H)
    theta_h = omega[:, None] * h_dt  # (B, H)
    preds = np.cos(theta_h)[:, :, None] * p_t[:, None, :] + np.sin(theta_h)[:, :, None] * dir_t[:, None, :]
    if np.any(~moving):
        preds[~moving] = p_t[~moving, None, :]
    preds = normalize_xyz(preds)
    return preds[0] if was_2d else preds


def predict_linear_1step(
    hist: np.ndarray,
    horizon: int = DEFAULT_PROTOCOL.HORIZON_STEPS,
    dt: float = DEFAULT_PROTOCOL.SAMPLING_RATE_SEC,
) -> np.ndarray:
    """Diagnostic 1-step geodesic extrapolation (k=1 special case of `predict_linear_ls`)."""
    return predict_linear_ls(hist, horizon=horizon, dt=dt, k=1)


BASELINES: dict[str, Callable[[np.ndarray, int, float], np.ndarray]] = {
    "static": predict_static,
    "linear_ls5": lambda hist, horizon=DEFAULT_PROTOCOL.HORIZON_STEPS, dt=DEFAULT_PROTOCOL.SAMPLING_RATE_SEC: predict_linear_ls(
        hist, horizon=horizon, dt=dt, k=DEFAULT_PROTOCOL.M_HISTORY_DEFAULT
    ),
    "linear_1step": predict_linear_1step,
}
