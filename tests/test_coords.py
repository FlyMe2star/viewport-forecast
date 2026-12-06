"""Unit tests for Stage S1 coordinate serialization, fallbacks, and quantile spread."""

import numpy as np
import pytest

from vpf.coords import (
    QUANTILE_LEVELS,
    compute_spread_rad,
    coord_num_channels,
    deserialize_forecast,
    serialize_history,
    unit_renorm,
    unwrap_angles,
    wrap_angles_2pi,
)
from vpf.protocol import lon_lat_to_cartesian, normalize_xyz


def test_xyz_renorm_roundtrip_and_zero_norm_fallback():
    rng = np.random.default_rng(10)
    hist = normalize_xyz(rng.normal(size=(4, 6, 3)))
    ser = serialize_history(hist, "xyz_renorm")
    assert ser.shape == (4, 6, 3)
    assert np.allclose(ser, hist, atol=1e-12)

    # Scale predicted vectors and inject degenerate zero-norm and NaN entries.
    pred = hist[:, :5, :].copy() * 2.5
    pred[1, 2] = 0.0
    pred[3, 0] = np.array([np.nan, 0.0, 1.0])
    dec, n_fb = deserialize_forecast(pred, hist, "xyz_renorm", return_fallbacks=True)
    assert dec.shape == (4, 5, 3)
    assert n_fb == 2
    assert np.all(np.isfinite(dec))
    assert np.allclose(np.linalg.norm(dec, axis=-1), 1.0, atol=1e-12)
    assert np.allclose(dec[1, 2], hist[1, -1], atol=1e-12)
    assert np.allclose(dec[3, 0], hist[3, -1], atol=1e-12)

    u_only, fb = unit_renorm(np.array([[0.0, 0.0, 0.0], [0.0, 3.0, 4.0]]))
    assert fb == 1
    assert np.allclose(u_only[0], [1.0, 0.0, 0.0])
    assert np.allclose(u_only[1], [0.0, 0.6, 0.8])


def test_yaw_pitch_unwrap_seam_and_pole_clamping():
    # Smooth trajectory crossing theta = 0 / 2*pi seam continuously.
    lons = np.linspace(2.0 * np.pi - 0.3, 2.0 * np.pi + 0.3, 12)
    lats = np.linspace(-0.2, 0.4, 12)
    xyz = lon_lat_to_cartesian(wrap_angles_2pi(lons), lats)

    ser = serialize_history(xyz, "yaw_pitch_unwrap")
    assert ser.shape == (12, 2)
    assert np.max(np.abs(np.diff(ser[:, 0]))) < 0.2  # zero 2*pi seam jump

    dec = deserialize_forecast(ser[6:], xyz[:6], "yaw_pitch_unwrap")
    assert np.allclose(dec, xyz[6:], atol=1e-12)

    # Latitude exceeding +/- pi/2 clamps cleanly onto poles, and NaN falls back to p_t.
    extreme = np.array([[7.5, 2.0], [-0.5, -2.1], [np.nan, 0.0]])
    dec_ext, fb = deserialize_forecast(extreme, xyz[:6], "yaw_pitch_unwrap", return_fallbacks=True)
    assert fb == 1
    assert np.allclose(dec_ext[0], [0.0, 0.0, 1.0], atol=1e-12)
    assert np.allclose(dec_ext[1], [0.0, 0.0, -1.0], atol=1e-12)
    assert np.allclose(dec_ext[2], xyz[5], atol=1e-12)
    assert np.allclose(unwrap_angles([0.1, 6.2]), [0.1, 6.2 - 2.0 * np.pi], atol=1e-12)


def test_compute_spread_rad_bounds_and_geometry():
    assert coord_num_channels("xyz_renorm") == 3
    assert coord_num_channels("yaw_pitch_unwrap") == 2

    # xyz_renorm: zero spread when quantiles identical; >0 when widened.
    q_xyz = np.zeros((2, 5, 3, len(QUANTILE_LEVELS)), dtype=np.float64)
    q_xyz[..., 0, :] = 1.0
    assert np.allclose(compute_spread_rad(q_xyz, "xyz_renorm"), 0.0, atol=1e-12)
    q_xyz[0, 0, 1, 0] = -0.2
    q_xyz[0, 0, 1, -1] = 0.2
    s_xyz = compute_spread_rad(q_xyz, "xyz_renorm")
    assert 0.35 < s_xyz[0, 0] < 0.45
    assert np.all((s_xyz >= 0.0) & (s_xyz <= np.pi))

    # yaw_pitch_unwrap: cos(lat) shrinks longitude uncertainty near poles.
    q_ang = np.zeros((2, 4, 2, len(QUANTILE_LEVELS)), dtype=np.float64)
    q_ang[:, :, 0, 0] = -0.5
    q_ang[:, :, 0, -1] = 0.5
    q_ang[0, :, 1, :] = 0.0  # equator
    q_ang[1, :, 1, :] = 1.2  # high latitude
    s_ang = compute_spread_rad(q_ang, "yaw_pitch_unwrap")
    assert np.allclose(s_ang[0], 1.0, atol=1e-12)
    assert np.allclose(s_ang[1], np.cos(1.2), atol=1e-12)

    with pytest.raises(ValueError):
        serialize_history(np.zeros((5, 3)), "invalid_mode")
