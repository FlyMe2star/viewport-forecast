"""Unit tests for Stage S0 locked protocol constants and spherical coordinate helpers."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from vpf.protocol import (
    DEFAULT_PROTOCOL,
    ProtocolConfig,
    cartesian_to_eulerian,
    cartesian_to_lon_lat,
    eulerian_to_cartesian,
    lon_lat_to_cartesian,
    normalize_xyz,
    valid_origins,
)


def test_protocol_constants_and_immutability():
    cfg = DEFAULT_PROTOCOL
    assert cfg == ProtocolConfig()
    assert cfg.SAMPLING_RATE_SEC == 0.2
    assert cfg.HORIZON_STEPS == 25
    assert cfg.SUMMARY_HORIZONS_SEC == (1.0, 2.0, 3.0, 5.0)
    assert cfg.summary_horizon_indices == (4, 9, 14, 24)
    assert cfg.INIT_WINDOW == 30
    assert cfg.END_WINDOW == 25
    assert cfg.M_HISTORY_DEFAULT == 5
    assert cfg.M_HISTORY_LONG_S1 == 30
    assert cfg.FOV_HORIZONTAL_DEG == 110.0
    assert cfg.FOV_VERTICAL_DEG == 90.0
    assert cfg.FOV_QUADRATURE_POINTS == 2048
    assert (cfg.TILE_ROWS, cfg.TILE_COLS) == (4, 8)
    assert cfg.TRACK_SPLIT_SEED == 19680801
    assert cfg.RANDOM_SEED == 42

    with pytest.raises(FrozenInstanceError):
        cfg.HORIZON_STEPS = 10  # type: ignore[misc]


def test_eulerian_cartesian_roundtrip():
    rng = np.random.default_rng(123)
    raw = rng.normal(size=(64, 3))
    pts = normalize_xyz(raw)
    theta, phi = cartesian_to_eulerian(pts)
    assert np.all((theta >= 0.0) & (theta < 2.0 * np.pi))
    assert np.all((phi >= 0.0) & (phi <= np.pi))
    reconstructed = eulerian_to_cartesian(theta, phi)
    assert np.allclose(reconstructed, pts, atol=1e-12)


def test_cardinal_directions_and_lon_lat():
    assert np.allclose(eulerian_to_cartesian(0.0, 0.0), [0.0, 0.0, 1.0], atol=1e-12)
    assert np.allclose(eulerian_to_cartesian(0.0, np.pi), [0.0, 0.0, -1.0], atol=1e-12)
    assert np.allclose(eulerian_to_cartesian(0.0, 0.5 * np.pi), [1.0, 0.0, 0.0], atol=1e-12)
    assert np.allclose(eulerian_to_cartesian(0.5 * np.pi, 0.5 * np.pi), [0.0, 1.0, 0.0], atol=1e-12)

    pts = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
    lon, lat = cartesian_to_lon_lat(pts)
    assert np.allclose(lon_lat_to_cartesian(lon, lat), pts, atol=1e-12)


def test_valid_origins():
    assert list(valid_origins(100)) == list(range(30, 75))
    assert len(valid_origins(100)) == 45
    assert list(valid_origins(301)) == list(range(30, 276))
    assert len(valid_origins(301)) == 246
    assert len(valid_origins(55)) == 0
