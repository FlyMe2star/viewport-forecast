"""Coordinate serialization and uncertainty spread helpers for Stage S1 forecasting.

Supports two spherical coordinate representations:
- `xyz_renorm`: 3-channel Cartesian `(x, y, z)` with unit-sphere renormalization on decode
- `yaw_pitch_unwrap`: 2-channel `(lon_unwrapped, lat)` with modulo-2pi wrap & clamping on decode
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from vpf.protocol import cartesian_to_lon_lat, lon_lat_to_cartesian, normalize_xyz

COORD_MODES: tuple[str, ...] = ("xyz_renorm", "yaw_pitch_unwrap")
QUANTILE_LEVELS: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9)

_COORD_CHANNELS: dict[str, tuple[str, ...]] = {
    "xyz_renorm": ("x", "y", "z"),
    "yaw_pitch_unwrap": ("lon_unwrap", "lat"),
}


def validate_coord_mode(mode: str) -> str:
    if mode not in _COORD_CHANNELS:
        raise ValueError(f"Unknown coord mode {mode!r}; expected one of {COORD_MODES}")
    return mode


def coord_num_channels(mode: str) -> int:
    return len(_COORD_CHANNELS[validate_coord_mode(mode)])


def coord_channel_names(mode: str) -> tuple[str, ...]:
    return _COORD_CHANNELS[validate_coord_mode(mode)]


def unwrap_angles(angles: np.ndarray, axis: int = -1) -> np.ndarray:
    """Unwrap radian angle sequence along `axis` to eliminate 0 / 2*pi seam jumps."""
    return np.unwrap(np.asarray(angles, dtype=np.float64), axis=axis)


def wrap_angles_2pi(angles: np.ndarray) -> np.ndarray:
    """Wrap radian angles into [0, 2*pi)."""
    return np.remainder(np.asarray(angles, dtype=np.float64), 2.0 * np.pi)


def unit_renorm(
    xyz: np.ndarray,
    fallback_xyz: np.ndarray | None = None,
    eps: float = 1e-8,
) -> tuple[np.ndarray, int]:
    """Renormalize `(..., 3)` Cartesian predictions onto S^2 with degenerate-norm fallback.

    Any vector with non-finite entries or Euclidean norm `< eps` falls back to `fallback_xyz`
    (unit-normalized) if provided, else `[1.0, 0.0, 0.0]`, and increments the fallback count.
    """
    arr = np.asarray(xyz, dtype=np.float64)
    if arr.shape[-1] != 3:
        raise ValueError(f"Expected last dimension 3, got shape {arr.shape}")

    finite_mask = np.all(np.isfinite(arr), axis=-1)
    safe_arr = np.where(finite_mask[..., None], arr, 0.0)
    norms = np.linalg.norm(safe_arr, axis=-1)
    bad_mask = (~finite_mask) | (norms < eps)
    n_fallbacks = int(np.sum(bad_mask))

    unit = safe_arr / np.maximum(norms[..., None], 1e-12)
    if n_fallbacks > 0:
        if fallback_xyz is None:
            fb = np.zeros(arr.shape, dtype=np.float64)
            fb[..., 0] = 1.0
        else:
            fb_unit = normalize_xyz(np.asarray(fallback_xyz, dtype=np.float64))
            fb = np.broadcast_to(fb_unit, arr.shape)
        unit = np.where(bad_mask[..., None], fb, unit)

    return normalize_xyz(unit), n_fallbacks


def serialize_history(hist_xyz: np.ndarray, mode: str) -> np.ndarray:
    """Encode `(..., T, 3)` unit-sphere trajectories into serialized channel arrays `(..., T, C)`."""
    validate_coord_mode(mode)
    xyz = np.asarray(hist_xyz, dtype=np.float64)
    if xyz.ndim < 2 or xyz.shape[-1] != 3:
        raise ValueError(f"Expected shape (..., T, 3), got {xyz.shape}")

    xyz_unit = normalize_xyz(xyz)
    if mode == "xyz_renorm":
        return xyz_unit

    lon, lat = cartesian_to_lon_lat(xyz_unit)
    lon_unwrapped = unwrap_angles(lon, axis=-1)
    return np.stack((lon_unwrapped, lat), axis=-1)


def deserialize_forecast(
    pred_ch: np.ndarray,
    hist_xyz: np.ndarray,
    mode: str,
    return_fallbacks: bool = False,
) -> np.ndarray | tuple[np.ndarray, int]:
    """Decode `(..., H, C)` serialized forecasts back onto S^2 `(..., H, 3)`.

    Uses the last point of `hist_xyz` (`p_t`) as fallback if any predicted step has degenerate
    norm (`< 1e-8` in `xyz_renorm`) or non-finite coordinates.
    """
    validate_coord_mode(mode)
    pred = np.asarray(pred_ch, dtype=np.float64)
    hist = np.asarray(hist_xyz, dtype=np.float64)
    expected_c = coord_num_channels(mode)
    if pred.ndim < 2 or pred.shape[-1] != expected_c:
        raise ValueError(f"Expected shape (..., H, {expected_c}) for {mode!r}, got {pred.shape}")
    if hist.shape[-1] != 3:
        raise ValueError(f"Expected hist_xyz last dim 3, got {hist.shape}")

    if hist.ndim == pred.ndim:
        p_t = normalize_xyz(hist[..., -1:, :])
    elif hist.ndim == pred.ndim - 1:
        p_t = normalize_xyz(hist[..., None, :])
    else:
        raise ValueError(f"Incompatible hist_xyz shape {hist.shape} for pred_ch shape {pred.shape}")

    out_shape = (*pred.shape[:-1], 3)
    p_t_bcast = np.broadcast_to(p_t, out_shape)

    if mode == "xyz_renorm":
        pred_xyz, n_fallbacks = unit_renorm(pred, fallback_xyz=p_t_bcast, eps=1e-8)
    else:
        lon_raw = pred[..., 0]
        lat_raw = pred[..., 1]
        bad_mask = (~np.isfinite(lon_raw)) | (~np.isfinite(lat_raw))
        n_fallbacks = int(np.sum(bad_mask))

        lon_wrapped = wrap_angles_2pi(np.where(bad_mask, 0.0, lon_raw))
        lat_clamped = np.clip(np.where(bad_mask, 0.0, lat_raw), -0.5 * np.pi, 0.5 * np.pi)
        pred_xyz = normalize_xyz(lon_lat_to_cartesian(lon_wrapped, lat_clamped))
        if n_fallbacks > 0:
            pred_xyz = normalize_xyz(np.where(bad_mask[..., None], p_t_bcast, pred_xyz))

    return (pred_xyz, n_fallbacks) if return_fallbacks else pred_xyz


def _find_quantile_idx(quantile_levels: Sequence[float], target_q: float) -> int:
    for idx, q in enumerate(quantile_levels):
        if abs(float(q) - target_q) < 1e-6:
            return idx
    raise ValueError(f"Quantile {target_q} not found in quantile_levels={tuple(quantile_levels)}")


def compute_spread_rad(
    pred_quantiles_ch: np.ndarray,
    mode: str,
    quantile_levels: Sequence[float] = QUANTILE_LEVELS,
    q_low: float = 0.1,
    q_mid: float = 0.5,
    q_high: float = 0.9,
) -> np.ndarray:
    """Compute angular inter-quantile spread `pred_spread_rad` in [0, pi] from `(..., H, C, Q)` quantiles."""
    validate_coord_mode(mode)
    arr = np.asarray(pred_quantiles_ch, dtype=np.float64)
    expected_c = coord_num_channels(mode)
    if arr.ndim < 3 or arr.shape[-2] != expected_c or arr.shape[-1] != len(quantile_levels):
        raise ValueError(
            f"Expected shape (..., H, {expected_c}, {len(quantile_levels)}) for {mode!r}, got {arr.shape}"
        )

    idx_lo = _find_quantile_idx(quantile_levels, q_low)
    idx_mid = _find_quantile_idx(quantile_levels, q_mid)
    idx_hi = _find_quantile_idx(quantile_levels, q_high)

    if mode == "xyz_renorm":
        y_lo = arr[..., :, idx_lo]
        y_mid = arr[..., :, idx_mid]
        y_hi = arr[..., :, idx_hi]
        chord = np.linalg.norm(y_hi - y_lo, axis=-1)
        r_mid = np.maximum(np.linalg.norm(y_mid, axis=-1), 1e-6)
        spread = 2.0 * np.arcsin(np.clip(chord / (2.0 * r_mid), 0.0, 1.0))
    else:
        dlon = arr[..., 0, idx_hi] - arr[..., 0, idx_lo]
        dlat = arr[..., 1, idx_hi] - arr[..., 1, idx_lo]
        lat_mid = np.clip(arr[..., 1, idx_mid], -0.5 * np.pi, 0.5 * np.pi)
        spread = np.sqrt((dlon * np.cos(lat_mid)) ** 2 + dlat ** 2)

    spread = np.where(np.isfinite(spread), spread, 0.0)
    return np.clip(spread, 0.0, np.pi)
