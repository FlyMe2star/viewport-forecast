"""Locked Stage S0 evaluation protocol constants and spherical coordinate helpers.

Aligns with the prior TPAMI TRACK protocol on 5 Hz unit-sphere traces while locking
shared FoV, tile-grid, and history-window parameters for downstream stages.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ProtocolConfig:
    """Immutable protocol constants shared across dataset prep and experiments."""

    SAMPLING_RATE_SEC: float = 0.2
    COORD_SPACE: str = "unit_sphere_xyz"
    EULER_CONVENTION: str = "theta_0_2pi_phi_0_pi_north_z"
    RESAMPLING_METHOD: str = "slerp"
    HORIZON_STEPS: int = 25
    SUMMARY_HORIZONS_SEC: tuple[float, ...] = (1.0, 2.0, 3.0, 5.0)
    T_START_SEC: float = 6.0
    INIT_WINDOW: int = 30
    END_WINDOW: int = 25
    M_HISTORY_DEFAULT: int = 5
    M_HISTORY_LONG_S1: int = 30
    M_HISTORY_GRID_S1: tuple[int, ...] = (5, 15, 30)
    FOV_HORIZONTAL_DEG: float = 110.0
    FOV_VERTICAL_DEG: float = 90.0
    FOV_QUADRATURE_POINTS: int = 2048
    TILE_ROWS: int = 4
    TILE_COLS: int = 8
    TRACK_SPLIT_SEED: int = 19680801
    RANDOM_SEED: int = 42

    def __post_init__(self) -> None:
        if self.END_WINDOW < self.HORIZON_STEPS:
            raise ValueError("END_WINDOW must be >= HORIZON_STEPS")
        if self.INIT_WINDOW < self.M_HISTORY_DEFAULT:
            raise ValueError("INIT_WINDOW must be >= M_HISTORY_DEFAULT")

    @property
    def horizons_sec(self) -> np.ndarray:
        """Horizon timestamps in seconds: [0.2, 0.4, ..., 5.0]."""
        return np.arange(1, self.HORIZON_STEPS + 1, dtype=np.float64) * self.SAMPLING_RATE_SEC

    @property
    def summary_horizon_indices(self) -> tuple[int, ...]:
        """0-based horizon indices corresponding to SUMMARY_HORIZONS_SEC."""
        return tuple(round(sec / self.SAMPLING_RATE_SEC) - 1 for sec in self.SUMMARY_HORIZONS_SEC)


DEFAULT_PROTOCOL = ProtocolConfig()


def normalize_xyz(xyz: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalize 3D vectors along the last axis to unit length in float64."""
    arr = np.asarray(xyz, dtype=np.float64)
    if arr.shape[-1] != 3:
        raise ValueError(f"Expected last dimension 3, got shape {arr.shape}")
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, eps)


def cartesian_to_eulerian(xyz: np.ndarray, eps: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """Convert 3D unit-sphere vectors to (theta, phi) in radians.

    theta (longitude) in [0, 2*pi), phi (colatitude) in [0, pi] with phi=0 at north pole (0, 0, 1).
    """
    arr = np.asarray(xyz, dtype=np.float64)
    if arr.shape[-1] != 3:
        raise ValueError(f"Expected last dimension 3, got shape {arr.shape}")
    r = np.maximum(np.linalg.norm(arr, axis=-1), eps)
    x = arr[..., 0]
    y = arr[..., 1]
    z = arr[..., 2]
    theta = np.remainder(np.arctan2(y, x), 2.0 * np.pi)
    phi = np.arccos(np.clip(z / r, -1.0, 1.0))
    return theta, phi


def eulerian_to_cartesian(theta: np.ndarray | float, phi: np.ndarray | float) -> np.ndarray:
    """Convert (theta, phi) in radians to 3D unit-sphere Cartesian coordinates (..., 3)."""
    th = np.asarray(theta, dtype=np.float64)
    ph = np.asarray(phi, dtype=np.float64)
    sin_ph = np.sin(ph)
    x = np.cos(th) * sin_ph
    y = np.sin(th) * sin_ph
    z = np.cos(ph)
    return np.stack((x, y, z), axis=-1)


def cartesian_to_lon_lat(xyz: np.ndarray, eps: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """Convert 3D unit-sphere vectors to (longitude in [0, 2*pi), latitude in [-pi/2, pi/2])."""
    theta, phi = cartesian_to_eulerian(xyz, eps=eps)
    lat = (0.5 * np.pi) - phi
    return theta, lat


def lon_lat_to_cartesian(lon: np.ndarray | float, lat: np.ndarray | float) -> np.ndarray:
    """Convert (longitude, latitude) in radians to 3D unit-sphere Cartesian coordinates."""
    phi = (0.5 * np.pi) - np.asarray(lat, dtype=np.float64)
    return eulerian_to_cartesian(lon, phi)


def valid_origins(n_steps: int, cfg: ProtocolConfig = DEFAULT_PROTOCOL) -> range:
    """Return valid 0-based forecast origin indices i with full history and future horizon."""
    start = cfg.INIT_WINDOW
    stop = n_steps - cfg.END_WINDOW
    if stop <= start:
        return range(0, 0)
    return range(start, stop)
